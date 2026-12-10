"""Checks + order tools + order intent tests (mocked DB, no real Postgres).

A stub Database object (``FakeDB``) answers ``query(sql, params)`` from a
handler, so the check logic, redaction, and graceful degradation are all
testable without a server.
"""

import os

import pytest

from agent.approvals import ApprovalStore
from agent.checks import get_order, load_checks, run_checks
from agent.db import Database
from agent.intent import (
    classify_intent,
    extract_order_id,
    is_fraud_or_check_query,
    route_intent,
)
from agent.tools import ToolContext, check_order, dispatch_tool, handle_order_query, lookup_order
from config import Settings


# ---------------------------------------------------------------------------
# Fake DB stub
# ---------------------------------------------------------------------------

class FakeDB:
    """Minimal stand-in for agent.db.Database (query + is_configured)."""

    def __init__(self, handler):
        self.handler = handler
        self.is_configured = True

    def query(self, sql, params=None):
        return self.handler(sql, params or {})


def checks_handler(sql, params):
    """Canned answers keyed on distinctive SQL fragments (shipped checks)."""
    if "SELECT 1 AS found" in sql:
        return [{"found": 1}] if params.get("order_id") != "ORD-MISSING" else []
    if "HAVING COUNT(*) > 1" in sql:
        return []  # no duplicates -> pass
    if "items_total" in sql:
        return []  # totals match -> pass
    if "email IS NULL" in sql:
        return [{"id": params.get("order_id")}]  # missing fields -> FAIL
    if "customers c ON" in sql:
        return []  # customer exists -> pass
    if sql.strip().upper().startswith("SELECT ID, CUSTOMER_ID"):
        return [{
            "id": params.get("order_id"),
            "customer_id": "CUST-1",
            "email": "buyer@example.com",
            "phone": "08123456789",
            "total_amount": 150000,
            "currency": "IDR",
            "status": "paid",
            "created_at": "2026-11-23",
        }]
    return []


def shipped_checks_path():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "..", "checks.yaml")


def make_ctx(tmp_path, db=None):
    settings = Settings(
        database_url="mysql://u:p@host/db",
        checks_path=shipped_checks_path(),
        order_table="orders",
    )
    store = ApprovalStore(str(tmp_path / "a.db"))
    return ToolContext(settings, store, db=db), store


# ---------------------------------------------------------------------------
# checks.yaml loading
# ---------------------------------------------------------------------------

def test_load_shipped_checks_yaml():
    lookups, checks = load_checks(shipped_checks_path(), table="orders")
    assert "get_order" in lookups
    assert [c.name for c in checks] == [
        "order_exists",
        "duplicate_orders",
        "amount_mismatch",
        "missing_required_fields",
        "orphan_records",
    ]
    assert all(c.pass_when in ("empty", "non_empty") for c in checks)


def test_load_checks_substitutes_table_name(tmp_path):
    path = tmp_path / "checks.yaml"
    path.write_text(
        "lookups:\n"
        "  get_order:\n"
        "    description: x\n"
        "    sql: |\n"
        "      SELECT id FROM {table} WHERE id = %(order_id)s\n"
        "checks: []\n"
    )
    lookups, _ = load_checks(str(path), table="shop_orders")
    assert "shop_orders" in lookups["get_order"].sql
    assert "{table}" not in lookups["get_order"].sql


def test_load_checks_rejects_unsafe_template(tmp_path):
    path = tmp_path / "checks.yaml"
    path.write_text(
        "lookups: {}\n"
        "checks:\n"
        "  - name: evil\n"
        "    description: x\n"
        "    sql: |\n"
        "      DELETE FROM orders WHERE id = %(order_id)s\n"
        "    pass_when: empty\n"
    )
    with pytest.raises(Exception):
        load_checks(str(path))


def test_load_checks_rejects_bad_pass_when(tmp_path):
    path = tmp_path / "checks.yaml"
    path.write_text(
        "lookups: {}\n"
        "checks:\n"
        "  - name: weird\n"
        "    description: x\n"
        "    sql: |\n"
        "      SELECT 1\n"
        "    pass_when: sometimes\n"
    )
    with pytest.raises(Exception):
        load_checks(str(path))


# ---------------------------------------------------------------------------
# run_checks / get_order
# ---------------------------------------------------------------------------

def test_run_checks_reports_pass_and_fail():
    _lookups, checks = load_checks(shipped_checks_path())
    db = FakeDB(checks_handler)
    results = run_checks(db, checks, "ORD-1")
    by_name = {r["name"]: r for r in results}
    assert by_name["order_exists"]["passed"] is True
    assert by_name["duplicate_orders"]["passed"] is True
    assert by_name["amount_mismatch"]["passed"] is True
    assert by_name["missing_required_fields"]["passed"] is False
    assert by_name["orphan_records"]["passed"] is True


def test_run_checks_skips_after_missing_order():
    _lookups, checks = load_checks(shipped_checks_path())
    db = FakeDB(checks_handler)
    results = run_checks(db, checks, "ORD-MISSING")
    by_name = {r["name"]: r for r in results}
    assert by_name["order_exists"]["passed"] is False
    assert by_name["duplicate_orders"]["passed"] is None
    assert by_name["duplicate_orders"]["skipped"] == "order not found"


def test_get_order_returns_row_or_none():
    lookups, _ = load_checks(shipped_checks_path())
    db = FakeDB(checks_handler)
    row = get_order(db, lookups, "ORD-1")
    assert row is not None and row["id"] == "ORD-1"
    # A genuinely missing order returns no rows:
    db_empty = FakeDB(lambda sql, params: [])
    assert get_order(db_empty, lookups, "ORD-1") is None


# ---------------------------------------------------------------------------
# lookup_order / check_order via tools (real Database redaction path)
# ---------------------------------------------------------------------------

def test_lookup_order_redacts_pii(tmp_path):
    ctx, store = make_ctx(tmp_path)
    # Real Database with a fake connection: redaction happens in query().
    from fakes import FakeConnection

    def handler(sql, params):
        return [checks_handler(sql, params)[0]] if "customer_id" in sql else []

    def fake_connect(dsn, **kwargs):
        return FakeConnection(handler)

    db = Database(
        "mysql://u:p@host/db",
        redacted_columns=["email", "phone"],
        connect=fake_connect,
    )
    result = lookup_order("ORD-1", ctx, db=db)
    assert result["found"] is True
    assert result["order"]["email"] == "[redacted]"
    assert result["order"]["phone"] == "[redacted]"
    assert result["order"]["total_amount"] == 150000
    store.close()


def test_lookup_order_not_found_and_invalid_id(tmp_path):
    ctx, store = make_ctx(tmp_path)
    db = FakeDB(lambda sql, params: [])
    assert lookup_order("ORD-1", ctx, db=db)["found"] is False
    with pytest.raises(ValueError):
        lookup_order("bad id!", ctx, db=db)
    with pytest.raises(ValueError):
        lookup_order("1; DROP TABLE orders", ctx, db=db)
    store.close()


def test_check_order_reports_failed_checks(tmp_path):
    ctx, store = make_ctx(tmp_path)
    result = check_order("ORD-1", ctx, db=FakeDB(checks_handler))
    assert result["passed"] is False
    assert result["failed_checks"] == ["missing_required_fields"]
    assert result["errored_checks"] == []
    store.close()


def test_order_tools_graceful_without_database(tmp_path):
    settings = Settings(database_url="", checks_path=shipped_checks_path())
    store = ApprovalStore(str(tmp_path / "a.db"))
    ctx = ToolContext(settings, store)
    assert "not configured" in lookup_order("ORD-1", ctx)["error"]
    assert "not configured" in check_order("ORD-1", ctx)["error"]
    store.close()


def test_dispatch_routes_order_tools(tmp_path):
    ctx, store = make_ctx(tmp_path, db=FakeDB(checks_handler))
    result = dispatch_tool("lookup_order", {"order_id": "ORD-1"}, ctx, "U1", "C1")
    assert result["found"] is True
    assert result["order"]["email"] == "buyer@example.com"  # FakeDB does not redact
    result = dispatch_tool("check_order", {"order_id": "ORD-1"}, ctx, "U1", "C1")
    assert result["failed_checks"] == ["missing_required_fields"]
    store.close()


# ---------------------------------------------------------------------------
# Order intent + fast-path handler
# ---------------------------------------------------------------------------

def test_extract_order_id():
    assert extract_order_id("check order 12345 for fraud") == "12345"
    assert extract_order_id("where is order ORD-2026-001?") == "ORD-2026-001"
    assert extract_order_id("pesanan 12345 statusnya gimana?") == "12345"
    assert extract_order_id("order status") is None  # no digit -> no id
    assert extract_order_id("how do I cancel?") is None


def test_is_fraud_or_check_query():
    assert is_fraud_or_check_query("check order 123 for fraud") is True
    assert is_fraud_or_check_query("apakah order 123 ini penipuan?") is True
    assert is_fraud_or_check_query("ada data yang hilang di order 123?") is True
    assert is_fraud_or_check_query("where is order 123?") is False


def test_order_lookup_intent_classification():
    assert classify_intent("check order 12345 for fraud") == "order_lookup"
    assert classify_intent("where is order ORD-2026-001?") == "order_lookup"
    assert classify_intent("pesanan 12345 statusnya gimana?") == "order_lookup"
    assert classify_intent("fix order 123") == "action_request"  # fix still wins
    assert classify_intent("is the api up?") == "status_check"


def test_order_lookup_routing():
    route = route_intent("order_lookup")
    assert route["fast_path"] == "order_lookup"
    assert "lookup_order" in route["tools"]
    assert "check_order" in route["tools"]
    assert "propose_deploy" not in route["tools"]


def test_handle_order_query_modes(tmp_path):
    ctx, store = make_ctx(tmp_path, db=FakeDB(checks_handler))
    fraud = handle_order_query("check order ORD-1 for fraud", ctx)
    assert fraud is not None and fraud["mode"] == "check"
    assert fraud["result"]["failed_checks"] == ["missing_required_fields"]
    plain = handle_order_query("where is order ORD-1?", ctx)
    assert plain is not None and plain["mode"] == "lookup"
    assert plain["result"]["found"] is True
    assert handle_order_query("how do I cancel a booking?", ctx) is None
    store.close()
