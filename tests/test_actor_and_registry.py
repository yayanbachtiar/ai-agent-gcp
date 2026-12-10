"""Tests for ActorContext, role-based tool policies, lazy ToolRegistry, and unified agent loop."""

from __future__ import annotations

import json
import pytest

import app as app_mod
from agent.actor import (
    ActorContext,
    enforce_actor_scope,
    filter_tools_for_actor,
    is_tool_allowed_for_actor,
)
from agent.approvals import ApprovalStore
from agent.memory import ThreadMemory
from agent.tool_registry import ToolRegistry, clip_tool_result
from agent.tools import TOOL_SCHEMAS
from config import Settings


class _FakeUnifiedLLM:
    """Fake LLM that simulates multi-round tool discovery + external tool execution."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.last_usage = None

    def generate(self, prompt: str, system_instruction: str | None = None) -> str:
        self.calls.append({"mode": "generate", "prompt": prompt, "system": system_instruction})
        return "fallback"

    def generate_with_tools(self, contents, tools, system_instruction=None):
        tool_names = [t["name"] for t in tools]
        self.calls.append({"mode": "tools", "tool_names": tool_names, "system": system_instruction})
        step = self.script.pop(0)
        return step


def test_actor_context_validation_and_namespace():
    with pytest.raises(ValueError):
        ActorContext(user_id="u1", role="superuser")

    outlet = ActorContext(user_id="u2", role="OUTLET", tenant_id="outlet-42")
    assert outlet.role == "outlet"
    assert outlet.is_tenant_scoped() is True
    assert outlet.memory_namespace("th-1") == "outlet:outlet-42:th-1"
    assert "outlet-42" in outlet.prompt_summary()

    devops = ActorContext(user_id="u3", role="admin_devops")
    assert devops.is_tenant_scoped() is False
    assert devops.memory_namespace("th-1") == "th-1"


def test_role_tool_policies_and_tenant_scope_enforcement():
    customer = ActorContext(user_id="c1", role="customer", tenant_id="cust-9")
    outlet = ActorContext(user_id="o1", role="outlet", tenant_id="out-7")
    devops = ActorContext(user_id="d1", role="admin_devops")

    assert is_tool_allowed_for_actor("lookup_order", customer) is True
    assert is_tool_allowed_for_actor("propose_restart", customer) is False
    assert is_tool_allowed_for_actor("read_logs", outlet) is False
    assert is_tool_allowed_for_actor("propose_restart", devops) is True

    cust_schemas = filter_tools_for_actor(TOOL_SCHEMAS, customer)
    assert {s["name"] for s in cust_schemas} <= {"answer_from_docs", "lookup_order", "discover_tools"}

    # Outlet cannot spoof another outlet_id on check_firebase_sync
    scoped = enforce_actor_scope("check_firebase_sync", {"outlet_id": "other-outlet"}, outlet)
    assert scoped["outlet_id"] == "out-7"

    # Outlet without tenant_id is rejected
    unscoped_outlet = ActorContext(user_id="o2", role="outlet", tenant_id=None)
    with pytest.raises(PermissionError):
        enforce_actor_scope("check_firebase_sync", {}, unscoped_outlet)

    # Customer cannot invoke check_firebase_sync
    with pytest.raises(PermissionError):
        enforce_actor_scope("check_firebase_sync", {}, customer)


def test_tool_registry_lazy_discovery_and_external_tools():
    registry = ToolRegistry()
    registry.register_external_tool(
        {
            "name": "mcp_notion_search",
            "description": "Search Notion workspace pages and SOP documents.",
            "args": {"query": "search query"},
        },
        handler=lambda args: {"hits": [f"page:{args.get('query')}"]},
        allowed_roles={"admin_ho", "admin_devops"},
    )

    devops = ActorContext(user_id="d1", role="admin_devops")
    customer = ActorContext(user_id="c1", role="customer", tenant_id="cust-1")

    initial = registry.get_initial_schemas(devops, TOOL_SCHEMAS)
    initial_names = {s["name"] for s in initial}
    assert "discover_tools" in initial_names
    assert "mcp_notion_search" not in initial_names
    assert len(initial) < len(TOOL_SCHEMAS)

    # DevOps discovers external MCP tool
    found = registry.discover_tools("notion", actor=devops, base_schemas=TOOL_SCHEMAS)
    assert found["found"] is True
    assert any(t["name"] == "mcp_notion_search" for t in found["tools"])

    # Customer cannot discover admin-only MCP tool
    cust_found = registry.discover_tools("notion", actor=customer, base_schemas=TOOL_SCHEMAS)
    assert all(t["name"] != "mcp_notion_search" for t in cust_found["tools"])

    # Active schemas include discovered tool
    active = registry.get_active_schemas({"mcp_notion_search"}, devops, TOOL_SCHEMAS)
    assert "mcp_notion_search" in {s["name"] for s in active}


def test_clip_tool_result_compacts_large_payloads():
    huge_list = [{"id": i, "payload": "x" * 300} for i in range(40)]
    clipped = clip_tool_result(huge_list, max_chars=900)
    serialized = json.dumps(clipped)
    assert len(serialized) <= 950
    assert any(isinstance(item, dict) and "_truncated" in item for item in clipped)

    huge_dict = {"status": "ok", "logs": "A" * 5000}
    clipped_dict = clip_tool_result(huge_dict, max_chars=600)
    assert len(json.dumps(clipped_dict)) <= 650


def test_unified_agent_turn_discovers_and_executes_external_tool(tmp_path):
    settings = Settings(
        unified_agent_mode=True,
        tool_output_max_chars=1000,
        audit_log_path=str(tmp_path / "audit.log"),
        approvals_db_path=str(tmp_path / "approvals.db"),
    )
    store = ApprovalStore(settings.approvals_db_path)
    memory = ThreadMemory()
    registry = ToolRegistry()
    registry.register_external_tool(
        {
            "name": "mcp_search_web",
            "description": "Search external documentation on the web.",
            "args": {"query": "search query"},
        },
        handler=lambda args: {"summary": f"web result for {args.get('query')}", "blob": "Z" * 3000},
        allowed_roles={"admin_devops"},
    )
    actor = ActorContext(user_id="u-dev", role="admin_devops")

    llm = _FakeUnifiedLLM([
        {"tool_calls": [{"name": "discover_tools", "args": {"query": "web"}}], "text": ""},
        {"tool_calls": [{"name": "mcp_search_web", "args": {"query": "oauth"}}], "text": ""},
        {"tool_calls": [], "text": "Here is the summary from web search."},
    ])

    reply = app_mod.run_agent_turn(
        "Cari info oauth dong",
        "th-unified",
        "u-dev",
        "C123",
        llm,
        store,
        memory,
        settings,
        actor=actor,
        tool_registry=registry,
    )

    assert reply == "Here is the summary from web search."
    # Round 1: compact core tools only; Round 2: mcp_search_web unlocked after discover_tools
    assert "mcp_search_web" not in llm.calls[0]["tool_names"]
    assert "mcp_search_web" in llm.calls[1]["tool_names"]
    assert "role=admin_devops" in (llm.calls[0]["system"] or "")


def test_unified_agent_turn_isolates_tenant_memory_and_blocks_disallowed_tool(tmp_path):
    settings = Settings(
        unified_agent_mode=True,
        audit_log_path=str(tmp_path / "audit.log"),
        approvals_db_path=str(tmp_path / "approvals.db"),
    )
    store = ApprovalStore(settings.approvals_db_path)
    memory = ThreadMemory()
    outlet_a = ActorContext(user_id="u-a", role="outlet", tenant_id="outlet-A")
    outlet_b = ActorContext(user_id="u-b", role="outlet", tenant_id="outlet-B")

    # Outlet A tries to call propose_restart (forbidden for outlet role)
    llm_a = _FakeUnifiedLLM([
        {"tool_calls": [{"name": "propose_restart", "args": {"service": "api"}}], "text": ""},
        {"tool_calls": [], "text": "Maaf, tidak diizinkan."},
    ])
    reply_a = app_mod.run_agent_turn(
        "Restart api",
        "shared-thread",
        "u-a",
        "C123",
        llm_a,
        store,
        memory,
        settings,
        actor=outlet_a,
    )
    assert reply_a == "Maaf, tidak diizinkan."
    # Proposal was NOT created because role gate blocked it
    assert store.list_pending() == []

    # Memory for outlet B on same thread_key is isolated from outlet A
    llm_b = _FakeUnifiedLLM([{"tool_calls": [], "text": "Halo outlet B"}])
    app_mod.run_agent_turn(
        "Halo",
        "shared-thread",
        "u-b",
        "C123",
        llm_b,
        store,
        memory,
        settings,
        actor=outlet_b,
    )
    assert len(memory.get_history(outlet_a.memory_namespace("shared-thread"))) == 2
    assert len(memory.get_history(outlet_b.memory_namespace("shared-thread"))) == 2
