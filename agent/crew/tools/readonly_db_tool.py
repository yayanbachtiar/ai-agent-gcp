"""Read-only SQL and order-fraud check tools wrapping ``agent.db`` & ``agent.tools``."""

from __future__ import annotations

import json
from pydantic import BaseModel, Field

from agent.db import Database, DatabaseError, NotConfiguredError, validate_select
from agent.tools import ToolContext, check_order, lookup_order


def _build_db(settings) -> Database | None:
    dsn = getattr(settings, "database_url", "")
    if not dsn:
        return None
    return Database(
        dsn,
        db_type=getattr(settings, "db_type", "mysql"),
        statement_timeout_ms=getattr(settings, "db_statement_timeout_ms", 5000),
        max_rows=getattr(settings, "db_max_rows", 100),
        redacted_columns=getattr(settings, "redacted_columns", []),
    )


def run_readonly_sql(
    sql: str,
    params_json: str = "{}",
    db: Database | None = None,
    settings=None,
) -> str:
    """Execute a validated single SELECT query with bound parameters and PII redaction."""
    try:
        params = json.loads(params_json or "{}")
    except json.JSONDecodeError as exc:
        return json.dumps({"ok": False, "error": f"invalid params_json: {exc}"})
    if not isinstance(params, dict):
        return json.dumps(
            {"ok": False, "error": "params_json must decode to a JSON object/dict"}
        )

    max_rows = getattr(settings, "db_max_rows", 100) if settings is not None else 100
    try:
        safe_sql = validate_select(sql, max_rows)
    except ValueError as exc:
        return json.dumps({"ok": False, "error": f"SQL rejected: {exc}"})

    target_db = db or (_build_db(settings) if settings is not None else None)
    if target_db is None:
        return json.dumps(
            {
                "ok": False,
                "error": "database is not configured (DATABASE_URL is empty)",
            }
        )

    try:
        rows = target_db.query(safe_sql, params)
    except (NotConfiguredError, DatabaseError) as exc:
        return json.dumps({"ok": False, "error": str(exc)})

    return json.dumps(
        {
            "ok": True,
            "row_count": len(rows),
            "rows": rows,
        },
        ensure_ascii=False,
        default=str,
    )


def run_order_fraud_checks(
    order_id: str,
    settings=None,
    db: Database | None = None,
) -> str:
    """Run predefined order lookup + fraud/missing-data checks for *order_id*."""
    from agent.approvals import ApprovalStore

    if settings is None:
        return json.dumps({"ok": False, "error": "settings missing"})
    # ToolContext only needs settings + optional db for read-only order checks.
    dummy_store = ApprovalStore(getattr(settings, "approvals_db_path", ":memory:"))
    try:
        ctx = ToolContext(settings, dummy_store, db=db)
        lookup = lookup_order(order_id, ctx, db=db)
        checks = check_order(order_id, ctx, db=db)
        return json.dumps(
            {"ok": True, "order_id": order_id, "lookup": lookup, "checks": checks},
            ensure_ascii=False,
            default=str,
        )
    except ValueError as exc:
        return json.dumps({"ok": False, "error": str(exc)})
    finally:
        dummy_store.close()


class ReadonlySqlInput(BaseModel):
    sql: str = Field(
        ...,
        description=(
            "A single read-only SELECT (or WITH ... SELECT) query using "
            "%(name)s pyformat placeholders. Semicolons and write keywords are forbidden."
        ),
    )
    params_json: str = Field(
        default="{}",
        description="JSON object of bound parameter values matching %(name)s placeholders.",
    )


class OrderFraudCheckInput(BaseModel):
    order_id: str = Field(..., description="Order ID to look up and run fraud checks on.")


class _FallbackReadonlyDbTool:
    name: str = "readonly_db_tool"
    description: str = (
        "Run a single parameterized SELECT query against the read-only database "
        "(PII redacted, row limit enforced). Write queries are strictly blocked."
    )
    args_schema: type[BaseModel] = ReadonlySqlInput

    def __init__(self, settings, db=None):
        self._settings = settings
        self._db = db

    def _run(self, sql: str, params_json: str = "{}") -> str:
        return run_readonly_sql(sql, params_json=params_json, db=self._db, settings=self._settings)

    def run(self, **kwargs) -> str:
        return self._run(**kwargs)


class _FallbackOrderFraudCheckTool:
    name: str = "order_fraud_check_tool"
    description: str = (
        "Run predefined order lookup and fraud/missing-data checks for a specific order_id."
    )
    args_schema: type[BaseModel] = OrderFraudCheckInput

    def __init__(self, settings, db=None):
        self._settings = settings
        self._db = db

    def _run(self, order_id: str) -> str:
        return run_order_fraud_checks(order_id, settings=self._settings, db=self._db)

    def run(self, **kwargs) -> str:
        return self._run(**kwargs)


def build_readonly_db_tool(settings, db: Database | None = None):
    """Build a CrewAI-compatible ``readonly_db_tool`` instance."""
    try:
        from crewai.tools import BaseTool as CrewBaseTool
    except ImportError:
        return _FallbackReadonlyDbTool(settings, db=db)

    class CrewReadonlyDbTool(CrewBaseTool):
        name: str = "readonly_db_tool"
        description: str = _FallbackReadonlyDbTool.description
        args_schema: type[BaseModel] = ReadonlySqlInput

        def _run(self, sql: str, params_json: str = "{}") -> str:
            return _FallbackReadonlyDbTool(settings, db=db)._run(
                sql=sql, params_json=params_json
            )

    return CrewReadonlyDbTool()


def build_order_fraud_check_tool(settings, db: Database | None = None):
    """Build a CrewAI-compatible ``order_fraud_check_tool`` instance."""
    try:
        from crewai.tools import BaseTool as CrewBaseTool
    except ImportError:
        return _FallbackOrderFraudCheckTool(settings, db=db)

    class CrewOrderFraudCheckTool(CrewBaseTool):
        name: str = "order_fraud_check_tool"
        description: str = _FallbackOrderFraudCheckTool.description
        args_schema: type[BaseModel] = OrderFraudCheckInput

        def _run(self, order_id: str) -> str:
            return _FallbackOrderFraudCheckTool(settings, db=db)._run(order_id=order_id)

    return CrewOrderFraudCheckTool()
