"""Tests for Stage 2 tools: DB explorer, web_search, and MCPClientManager."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.actor import ActorContext
from agent.approvals import ApprovalStore
from agent.db import Database
from agent.mcp_client import (
    MCPClientManager,
    load_mcp_server_configs,
    mcp_tool_to_schema,
)
from agent.tool_registry import ToolRegistry
from agent.tools import (
    ToolContext,
    describe_db_table,
    dispatch_tool,
    list_db_tables,
    query_readonly_sql,
    web_search,
)
from config import Settings


class _FakeCursor:
    def __init__(self, rows, calls):
        self._rows = rows
        self._calls = calls

    def execute(self, sql, params=None):
        self._calls.append((sql, params))

    def fetchall(self):
        return list(self._rows)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeConn:
    def __init__(self, rows, calls):
        self._rows = rows
        self._calls = calls

    def cursor(self):
        return _FakeCursor(self._rows, self._calls)

    def close(self):
        pass


def _make_fake_db(rows, *, db_type="mysql", redacted=None):
    calls = []
    dsn = "mysql://user:pw@localhost/rhs" if db_type == "mysql" else "postgresql://user:pw@localhost/rhs"
    db = Database(
        dsn,
        db_type=db_type,
        redacted_columns=redacted or ["customer_email"],
        connect=lambda *a, **kw: _FakeConn(rows, calls),
    )
    return db, calls


def test_db_explorer_tools_list_describe_and_query(tmp_path):
    settings = Settings(approvals_db_path=str(tmp_path / "a.db"))

    # list_db_tables
    db_tables, calls = _make_fake_db([{"table_name": "orders"}, {"table_name": "outlets"}])
    res = list_db_tables(settings, db=db_tables, limit=20)
    assert res["configured"] is True
    assert res["tables"] == ["orders", "outlets"]
    assert "information_schema.tables" in calls[0][0]

    # describe_db_table rejects SQL injection in table name
    with pytest.raises(ValueError):
        describe_db_table("orders; DROP TABLE users", settings, db=db_tables)

    db_cols, col_calls = _make_fake_db(
        [{"column_name": "id", "data_type": "bigint", "is_nullable": "NO"}]
    )
    col_res = describe_db_table("orders", settings, db=db_cols)
    assert col_res["table"] == "orders"
    assert col_res["columns"][0]["column_name"] == "id"
    assert col_calls[0][1] == {"table": "orders"}

    # query_readonly_sql enforces SELECT-only and redacts PII
    db_rows, _ = _make_fake_db(
        [{"id": 1, "customer_email": "alice@example.com", "total": 50000}]
    )
    q_res = query_readonly_sql("SELECT id, customer_email, total FROM orders LIMIT 5", settings, db=db_rows)
    assert q_res["row_count"] == 1
    assert q_res["rows"][0]["customer_email"] == "[redacted]"

    # Writes are rejected by Database.query -> returned as error
    bad_res = query_readonly_sql("DELETE FROM orders", settings, db=db_rows)
    assert "error" in bad_res
    assert bad_res["row_count"] == 0


def test_web_search_tavily_and_unconfigured(monkeypatch, tmp_path):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    settings_empty = Settings(gemini_api_key="", tavily_api_key="", approvals_db_path=str(tmp_path / "a.db"))
    res_none = web_search("apa itu oauth", settings_empty)
    assert res_none["found"] is False
    assert res_none["provider"] == "none"

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
    res_ok = web_search(
        "oauth2 client credentials",
        settings_empty,
        http_post=lambda url, payload: {
            "answer": "OAuth2 client credentials flow is for machine-to-machine auth.",
            "results": [{"title": "RFC 6749", "url": "https://example.com/rfc", "content": "Details..."}],
        },
    )
    assert res_ok["found"] is True
    assert res_ok["provider"] == "tavily"
    assert len(res_ok["sources"]) == 1


def test_dispatch_tool_routes_stage2_tools(tmp_path):
    settings = Settings(approvals_db_path=str(tmp_path / "a.db"))
    store = ApprovalStore(settings.approvals_db_path)
    db, _ = _make_fake_db([{"table_name": "orders"}])
    ctx = ToolContext(settings, store, db=db)

    res = dispatch_tool("list_db_tables", {"limit": 10}, ctx, "u1", "C1")
    assert res["tables"] == ["orders"]


def test_mcp_client_config_and_registry_integration(tmp_path):
    cfg_file = tmp_path / "mcp_servers.yaml"
    cfg_file.write_text(
        """
servers:
  notion:
    enabled: true
    transport: stdio
    command: npx
    args: ["-y", "notion-mcp"]
    core: false
    allowed_roles: ["admin_ho", "admin_devops"]
  disabled_srv:
    enabled: false
    transport: stdio
    command: echo
""",
        encoding="utf-8",
    )
    configs = load_mcp_server_configs(str(cfg_file))
    assert list(configs.keys()) == ["notion"]

    fake_tool = SimpleNamespace(
        name="search-pages",
        description="Search Notion pages",
        inputSchema={"properties": {"query": {"type": "string", "description": "Search query"}}},
    )
    schema = mcp_tool_to_schema("notion", fake_tool)
    assert schema["name"] == "mcp_notion_search_pages"
    assert "[MCP:notion]" in schema["description"]

    class _FakeMCPManager(MCPClientManager):
        def list_server_tools(self, server_name, cfg):
            return [fake_tool]

        def call_server_tool(self, server_name, cfg, raw_tool_name, arguments):
            return {"pages": [f"hit:{arguments.get('query')}"]}

    registry = ToolRegistry()
    mgr = _FakeMCPManager(configs)
    registered = mgr.register_into_registry(registry)
    assert registered == ["mcp_notion_search_pages"]

    devops = ActorContext(user_id="d1", role="admin_devops")
    customer = ActorContext(user_id="c1", role="customer", tenant_id="cust-1")

    # Lazy discovery works for admin_devops
    disc = registry.discover_tools("notion", actor=devops)
    assert disc["found"] is True
    assert disc["tools"][0]["name"] == "mcp_notion_search_pages"

    # Execution works for admin_devops, blocked for customer
    out = registry.execute_external_tool("mcp_notion_search_pages", {"query": "sop"}, actor=devops)
    assert out == {"pages": ["hit:sop"]}
    with pytest.raises(PermissionError):
        registry.execute_external_tool("mcp_notion_search_pages", {"query": "sop"}, actor=customer)
