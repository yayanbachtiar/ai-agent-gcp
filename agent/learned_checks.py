"""Permanent self-learning DB checks backed by Firestore (or local YAML fallback).

Safety model:
- The LLM/agent can NEVER write to Firestore or ``checks.rhs.yaml`` directly.
  It can only call ``propose_add_check``, which validates the SQL, runs a
  read-only dry-run against MySQL/Postgres, and creates a ``pending`` approval
  record for the approver.
- Only after the approver clicks Approve -> Execute does ``apply_approved_check``
  re-validate the SQL and persist it permanently to Firestore (collection
  ``learned_checks``, no TTL) or ``CHECKS_PATH``.
- Every learned check loaded from Firestore is re-validated with
  :func:`agent.db.validate_select` before merging with the base YAML checks.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from datetime import datetime, timezone

import yaml

from .checks import Check, Lookup, load_checks
from .db import Database, DatabaseError, validate_select

LEARNED_CHECKS_COLLECTION = "learned_checks"
_CHECK_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,48}$")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_candidate_check(
    name: str,
    description: str,
    sql: str,
    pass_when: str,
    evidence_columns: list[str] | None = None,
    *,
    table: str = "orders",
    max_rows: int = 100,
    db: Database | None = None,
) -> dict:
    """Validate a proposed check definition and optionally dry-run it read-only."""
    clean_name = (name or "").strip().lower()
    if not _CHECK_NAME_RE.match(clean_name):
        raise ValueError(
            f"invalid check name {name!r} (use 3-49 lowercase letters, digits, underscores)"
        )
    clean_desc = (description or "").strip()
    if not clean_desc:
        raise ValueError("check description must not be empty")
    clean_pass = (pass_when or "").strip().lower()
    if clean_pass not in ("empty", "non_empty"):
        raise ValueError(
            f"invalid pass_when {pass_when!r} (must be 'empty' or 'non_empty')"
        )
    clean_sql = (sql or "").strip()
    if "%(order_id)s" not in clean_sql:
        raise ValueError("check SQL must use the bound parameter %(order_id)s")

    rendered = clean_sql.replace("{table}", table)
    validate_select(rendered, max_rows)

    cols = [str(c).strip() for c in (evidence_columns or []) if str(c).strip()]

    if db is not None and getattr(db, "is_configured", False):
        try:
            db.query(rendered, {"order_id": "__dry_run_check__"})
        except DatabaseError as exc:
            raise ValueError(f"read-only SQL dry-run failed: {exc}") from exc

    return {
        "name": clean_name,
        "description": clean_desc,
        "sql": clean_sql,
        "pass_when": clean_pass,
        "evidence_columns": cols,
    }


class YamlLearnedChecksStore:
    """Persists approved checks atomically into the configured YAML checks file."""

    backend = "yaml"

    def __init__(self, checks_path: str):
        self.checks_path = checks_path

    def list_checks(self) -> list[dict]:
        # Base YAML file already holds these checks; nothing extra to merge.
        return []

    def save_check(
        self,
        spec: dict,
        *,
        approved_by: str = "",
        table: str = "orders",
        max_rows: int = 100,
    ) -> dict:
        with open(self.checks_path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError(f"checks file {self.checks_path!r} must be a YAML mapping")

        checks = list(data.get("checks") or [])
        entry = {
            "name": spec["name"],
            "description": spec["description"],
            "sql": spec["sql"],
            "pass_when": spec["pass_when"],
            "evidence_columns": list(spec.get("evidence_columns") or []),
        }
        updated = False
        for idx, existing in enumerate(checks):
            if isinstance(existing, dict) and existing.get("name") == entry["name"]:
                checks[idx] = entry
                updated = True
                break
        if not updated:
            checks.append(entry)
        data["checks"] = checks

        # Validate the entire resulting YAML via load_checks on a temp file first.
        parent = os.path.dirname(os.path.abspath(self.checks_path)) or "."
        fd, tmp_path = tempfile.mkstemp(prefix=".checks_", suffix=".yaml", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_fh:
                yaml.safe_dump(data, tmp_fh, sort_keys=False, allow_unicode=True)
            load_checks(tmp_path, table=table, max_rows=max_rows)
            os.replace(tmp_path, self.checks_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

        return {
            "backend": self.backend,
            "path": self.checks_path,
            "name": entry["name"],
            "updated": updated,
            "approved_by": approved_by,
        }


class FirestoreLearnedChecksStore:
    """Permanent (no-TTL) Firestore store for approver-verified learned DB checks."""

    backend = "firestore"

    def __init__(
        self,
        client=None,
        project_id: str | None = None,
        database: str = "(default)",
    ):
        if client is not None:
            self._client = client
        else:
            from .firestore_store import FirestoreUnavailableError, _firestore

            if _firestore is None:
                raise FirestoreUnavailableError(
                    "google-cloud-firestore is not installed"
                )
            try:
                self._client = _firestore.Client(
                    project=project_id or None,
                    database=database or "(default)",
                )
            except Exception as exc:  # noqa: BLE001
                raise FirestoreUnavailableError(
                    f"Firestore learned_checks unavailable: {exc}"
                ) from exc
        self._collection = self._client.collection(LEARNED_CHECKS_COLLECTION)

    def list_checks(self) -> list[dict]:
        docs = self._collection.where("enabled", "==", True).stream()
        items: list[dict] = []
        for doc in docs:
            data = doc.to_dict() or {}
            if data.get("name") and data.get("sql"):
                items.append(data)
        items.sort(key=lambda d: str(d.get("created_at", "")))
        return items

    def save_check(
        self,
        spec: dict,
        *,
        approved_by: str = "",
        table: str = "orders",
        max_rows: int = 100,
    ) -> dict:
        now = _now()
        doc_ref = self._collection.document(spec["name"])
        snap = doc_ref.get()
        existed = bool(getattr(snap, "exists", False))
        prev = snap.to_dict() if existed else {}
        payload = {
            "name": spec["name"],
            "description": spec["description"],
            "sql": spec["sql"],
            "pass_when": spec["pass_when"],
            "evidence_columns": list(spec.get("evidence_columns") or []),
            "enabled": True,
            "approved_by": approved_by,
            "created_at": (prev or {}).get("created_at") or now,
            "updated_at": now,
        }
        doc_ref.set(payload)
        return {
            "backend": self.backend,
            "collection": LEARNED_CHECKS_COLLECTION,
            "name": spec["name"],
            "updated": existed,
            "approved_by": approved_by,
        }


def make_learned_checks_store(settings):
    """Build the learned-checks store (`firestore` or `yaml`, with graceful fallback)."""
    backend = getattr(settings, "learned_checks_backend", "yaml") or "yaml"
    if backend == "firestore":
        from .firestore_store import FirestoreUnavailableError

        try:
            return FirestoreLearnedChecksStore(
                project_id=getattr(settings, "gcp_project_id", "") or None,
                database=getattr(settings, "firestore_database", "(default)") or "(default)",
            )
        except FirestoreUnavailableError as exc:
            print(
                f"WARNING: {exc} — falling back to local YAML checks ({settings.checks_path}).",
                file=sys.stderr,
            )
            return YamlLearnedChecksStore(settings.checks_path)
    return YamlLearnedChecksStore(settings.checks_path)


def load_effective_checks(
    settings,
    *,
    learned_store=None,
) -> tuple[dict[str, Lookup], list[Check]]:
    """Load base YAML checks and merge any approved Firestore learned checks."""
    table = getattr(settings, "order_table", "orders")
    max_rows = getattr(settings, "db_max_rows", 100)
    lookups, checks = load_checks(
        settings.checks_path, table=table, max_rows=max_rows
    )

    store = learned_store
    if store is None and getattr(settings, "learned_checks_backend", "yaml") == "firestore":
        store = make_learned_checks_store(settings)

    if store is None:
        return lookups, checks

    try:
        extras = store.list_checks()
    except Exception as exc:  # noqa: BLE001 - never break base checks if Firestore hiccups
        print(f"WARNING: could not load learned_checks from Firestore: {exc}", file=sys.stderr)
        return lookups, checks

    by_name = {c.name: idx for idx, c in enumerate(checks)}
    for raw in extras:
        try:
            validated = validate_candidate_check(
                raw.get("name", ""),
                raw.get("description", ""),
                raw.get("sql", ""),
                raw.get("pass_when", ""),
                raw.get("evidence_columns"),
                table=table,
                max_rows=max_rows,
            )
        except ValueError:
            continue
        rendered_sql = validated["sql"].replace("{table}", table)
        check_obj = Check(
            name=validated["name"],
            description=validated["description"],
            sql=rendered_sql,
            pass_when=validated["pass_when"],
            evidence_columns=validated["evidence_columns"],
        )
        if check_obj.name in by_name:
            checks[by_name[check_obj.name]] = check_obj
        else:
            by_name[check_obj.name] = len(checks)
            checks.append(check_obj)
    return lookups, checks
