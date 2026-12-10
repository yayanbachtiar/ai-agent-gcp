"""Named fraud / missing-data checks, loaded from ``checks.yaml``.

Each check is a *predefined* parameterized SQL template — the LLM never
writes SQL. Templates are validated with :func:`agent.db.validate_select`
at load time, so a bad template fails loudly at startup instead of at
2 a.m. in a client channel.

``{table}`` in a template is replaced with the configured ``ORDER_TABLE``.
Every check takes exactly one parameter: ``%(order_id)s``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .db import Database, DatabaseError, validate_select


@dataclass
class Check:
    """One named check from checks.yaml."""

    name: str
    description: str
    sql: str
    pass_when: str  # "empty" | "non_empty"
    evidence_columns: list[str] = field(default_factory=list)


@dataclass
class Lookup:
    """One named lookup query from checks.yaml."""

    name: str
    description: str
    sql: str


def _load_yaml(path: str) -> dict:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - pyyaml is in requirements
        raise DatabaseError(
            "pyyaml is not installed (pip install -r requirements.txt)"
        ) from exc
    try:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except FileNotFoundError as exc:
        raise DatabaseError(f"checks file not found: {path}") from exc
    except Exception as exc:
        raise DatabaseError(f"could not parse checks file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise DatabaseError(f"checks file {path} must contain a mapping")
    return data


def load_checks(path: str, table: str = "orders", max_rows: int = 100) -> tuple[dict[str, Lookup], list[Check]]:
    """Load lookups + checks from *path*, substituting ``{table}``.

    Every SQL template is validated as a safe single SELECT here. Raises
    :class:`DatabaseError` (wrapping ValueError) on any problem.
    """
    data = _load_yaml(path)
    lookups: dict[str, Lookup] = {}
    for name, spec in (data.get("lookups") or {}).items():
        if not isinstance(spec, dict) or "sql" not in spec:
            raise DatabaseError(f"lookup {name!r} in {path} has no 'sql'")
        sql = str(spec["sql"]).replace("{table}", table)
        try:
            validate_select(sql, max_rows)
        except ValueError as exc:
            raise DatabaseError(f"lookup {name!r} is not a safe SELECT: {exc}") from exc
        lookups[name] = Lookup(
            name=name,
            description=str(spec.get("description", "")),
            sql=sql,
        )
    checks: list[Check] = []
    for spec in data.get("checks") or []:
        if not isinstance(spec, dict) or "name" not in spec or "sql" not in spec:
            raise DatabaseError(f"a check in {path} is missing 'name' or 'sql'")
        pass_when = str(spec.get("pass_when", "")).strip()
        if pass_when not in ("empty", "non_empty"):
            raise DatabaseError(
                f"check {spec['name']!r} has invalid pass_when {pass_when!r} "
                "(must be 'empty' or 'non_empty')"
            )
        sql = str(spec["sql"]).replace("{table}", table)
        try:
            validate_select(sql, max_rows)
        except ValueError as exc:
            raise DatabaseError(f"check {spec['name']!r} is not a safe SELECT: {exc}") from exc
        checks.append(
            Check(
                name=str(spec["name"]),
                description=str(spec.get("description", "")),
                sql=sql,
                pass_when=pass_when,
                evidence_columns=[str(c) for c in (spec.get("evidence_columns") or [])],
            )
        )
    return lookups, checks


def get_order(db: Database, lookups: dict[str, Lookup], order_id: str) -> dict | None:
    """Run the ``get_order`` lookup. Returns the (redacted) row or None."""
    lookup = lookups.get("get_order")
    if lookup is None:
        raise DatabaseError("no 'get_order' lookup defined in checks file")
    rows = db.query(lookup.sql, {"order_id": order_id})
    return rows[0] if rows else None


def run_checks(
    db: Database,
    checks: list[Check],
    order_id: str,
    max_evidence_rows: int = 3,
) -> list[dict]:
    """Run every check for *order_id*.

    Returns one dict per check: ``{name, description, passed, row_count,
    evidence, error?}``. ``passed`` is True/False, or None when the check
    was skipped or errored. The ``order_exists`` check runs first: if the
    order does not exist, the remaining checks are marked ``skipped``
    (their queries would otherwise pass vacuously on a missing order).
    """
    results: list[dict] = []
    order_missing = False
    for check in checks:
        if order_missing:
            results.append(
                {
                    "name": check.name,
                    "description": check.description,
                    "passed": None,
                    "row_count": 0,
                    "evidence": [],
                    "skipped": "order not found",
                }
            )
            continue
        try:
            rows = db.query(check.sql, {"order_id": order_id})
        except DatabaseError as exc:
            results.append(
                {
                    "name": check.name,
                    "description": check.description,
                    "passed": None,
                    "row_count": 0,
                    "evidence": [],
                    "error": str(exc),
                }
            )
            continue
        passed = (len(rows) == 0) if check.pass_when == "empty" else (len(rows) > 0)
        evidence = []
        for row in rows[:max_evidence_rows]:
            if check.evidence_columns:
                evidence.append(
                    {col: row.get(col) for col in check.evidence_columns if col in row}
                )
            else:
                evidence.append(dict(row))
        results.append(
            {
                "name": check.name,
                "description": check.description,
                "passed": passed,
                "row_count": len(rows),
                "evidence": evidence,
            }
        )
        if check.name == "order_exists" and not passed:
            order_missing = True
    return results
