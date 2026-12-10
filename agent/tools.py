"""Tools: free-tier tools + approval-tier proposals + the gated executor.

Two tiers, enforced in code:

FREE tier (no approval, callable by the LLM):
- ``healthcheck`` — HTTP health-check of configured URLs.
- ``read_logs`` — tail configured log files (strict path allowlist).
- ``answer_from_docs`` — BM25 retrieval over the knowledge base; answers
  are grounded in retrieved chunks with citations, or an explicit
  "I don't know based on the docs" when nothing relevant is found.

APPROVAL tier (never executed by the LLM):
- ``propose_restart`` / ``propose_deploy`` / ``propose_run_command`` — these
  only create a pending record in the approval store and return its id.
  Execution happens only through ``execute_action``, which refuses to run
  anything whose approval record is not in status ``approved``.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
import urllib.request
import urllib.error
import uuid
from datetime import datetime, timezone

from . import guardrails
from .approvals import ApprovalStore
from .tracing import traceable
from .checks import get_order as run_get_order
from .checks import load_checks, run_checks
from .db import Database, DatabaseError
from .learned_checks import (
    load_effective_checks,
    make_learned_checks_store,
    validate_candidate_check,
)
from .learned_kb import (
    entries_to_chunks,
    make_learned_kb_store,
    validate_candidate_kb_entry,
)
from .policies import (
    check_policy,
    check_run_command_policy,
    check_scale_bounds,
    get_service_policy,
    load_policies,
)
from .retrieval import (
    DEFAULT_EMBEDDING_MODEL,
    GeminiEmbedder,
    Retriever,
    build_index,
    load_index,
    merge_chunks_into_index,
)

# ---------------------------------------------------------------------------
# Free-tier tools
# ---------------------------------------------------------------------------

def healthcheck(urls: list[str], timeout: float = 5.0) -> list[dict]:
    """GET each URL; return status code + latency (never raises)."""
    results = []
    for url in urls:
        started = time.monotonic()
        try:
            req = urllib.request.Request(url, method="GET", headers={"User-Agent": "slack-client-agent/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                results.append(
                    {
                        "url": url,
                        "ok": True,
                        "status": resp.status,
                        "latency_ms": round((time.monotonic() - started) * 1000),
                    }
                )
        except urllib.error.HTTPError as exc:
            results.append(
                {
                    "url": url,
                    "ok": False,
                    "status": exc.code,
                    "latency_ms": round((time.monotonic() - started) * 1000),
                    "error": f"HTTP {exc.code}",
                }
            )
        except Exception as exc:  # noqa: BLE001 - health check must not crash
            results.append(
                {
                    "url": url,
                    "ok": False,
                    "status": None,
                    "latency_ms": round((time.monotonic() - started) * 1000),
                    "error": str(exc),
                }
            )
    return results


def read_logs(paths: list[str], allowed_paths: list[str], lines: int = 50, max_chars: int = 4000) -> list[dict]:
    """Tail log files. A path must exactly match a configured LOG_PATHS entry.

    Anything outside the allowlist is refused — the LLM (and therefore the
    client channel) can never use this tool to read arbitrary files.
    """
    allowed = {os.path.abspath(p) for p in allowed_paths}
    results = []
    for path in paths:
        abspath = os.path.abspath(path)
        if abspath not in allowed:
            results.append({"path": path, "error": "refused: path is not in LOG_PATHS"})
            continue
        try:
            with open(abspath, encoding="utf-8", errors="replace") as fh:
                all_lines = fh.readlines()
            tail = "".join(all_lines[-lines:])[-max_chars:]
            results.append({"path": path, "lines": tail})
        except Exception as exc:  # noqa: BLE001 - report, don't crash
            results.append({"path": path, "error": str(exc)})
    return results


# ---------------------------------------------------------------------------
# Knowledge-base answers (grounded retrieval)
# ---------------------------------------------------------------------------

def answer_from_docs(
    query: str,
    docs_dir: str = "knowledge",
    index_path: str | None = None,
    top_k: int = 3,
    *,
    embedder=None,
    settings=None,
    learned_kb_store=None,
    audience_role: str | None = None,
) -> dict:
    """Answer a question from the knowledge base using BM25 or Hybrid BM25+Semantic retrieval.

    Returns ``{"found": bool, "text": str, "citations": [...], "chunks": [...]}``.
    When nothing relevant is found, ``found`` is False and the text says so
    explicitly — the agent must never hallucinate an answer.
    """
    active_embedder = embedder
    min_cosine = float(getattr(settings, "rag_min_cosine", 0.52) or 0.52)

    if index_path and os.path.exists(index_path):
        index = load_index(index_path)
    else:
        index = build_index(docs_dir) if os.path.isdir(docs_dir) else {
            "version": 1,
            "docs_dir": "",
            "chunk_count": 0,
            "avgdl": 0.0,
            "idf": {},
            "chunks": [],
        }

    kb_store = learned_kb_store
    if kb_store is None and settings is not None:
        try:
            kb_store = make_learned_kb_store(settings)
        except Exception:  # noqa: BLE001 - never break base KB if store init fails
            kb_store = None

    if kb_store is not None:
        try:
            learned_entries = kb_store.list_entries()
        except Exception:  # noqa: BLE001 - never break base KB if Firestore hiccups
            learned_entries = []
        if learned_entries:
            extra_chunks, extra_embs = entries_to_chunks(learned_entries)
            index = merge_chunks_into_index(index, extra_chunks, extra_embs)

    if (
        active_embedder is None
        and index.get("embeddings")
        and getattr(settings, "hybrid_rag_enabled", True)
    ):
        api_key = (
            getattr(settings, "gemini_api_key", "")
            or os.environ.get("GEMINI_API_KEY", "")
        ).strip()
        if api_key:
            try:
                emb_model = (
                    index.get("embedding_model")
                    or getattr(settings, "gemini_embedding_model", DEFAULT_EMBEDDING_MODEL)
                    or DEFAULT_EMBEDDING_MODEL
                )
                active_embedder = GeminiEmbedder(api_key, model=emb_model)
            except Exception:  # noqa: BLE001 - graceful BM25 fallback
                active_embedder = None

    retriever = Retriever(index, embedder=active_embedder, min_cosine=min_cosine)
    chunks = retriever.search(query, top_k=top_k, audience_role=audience_role)
    if not chunks:
        return {
            "found": False,
            "text": "I don't know based on the docs. No runbook or document covers this question.",
            "citations": [],
            "chunks": [],
        }
    citations = [{"doc": c["doc"], "section": c["section"]} for c in chunks]
    parts = ["Based on the docs:\n"]
    for chunk in chunks:
        parts.append(
            f"[{chunk['doc']} — {chunk['section']}]\n{chunk['text']}\n"
        )
    return {
        "found": True,
        "text": "\n".join(parts),
        "citations": citations,
        "chunks": chunks,
    }


# ---------------------------------------------------------------------------
# Reminders / follow-up notes (free tier)
# ---------------------------------------------------------------------------

def create_reminder(
    title: str,
    *,
    notes: str = "",
    due: str = "",
    requested_by: str = "?",
    channel_id: str = "?",
    thread_ts: str = "",
    reminders_path: str = "data/reminders.jsonl",
    notify=None,
) -> dict:
    """Persist a reminder/follow-up note and optionally notify the approver.

    Free-tier BY DESIGN: saves a note locally and sends an optional handoff
    ping, never executes any infrastructure action.
    """
    clean_title = (title or "").strip()
    if not clean_title:
        raise ValueError("reminder title cannot be empty")
    clean_notes = (notes or "").strip()
    clean_due = (due or "").strip()
    record = {
        "id": uuid.uuid4().hex[:10],
        "title": clean_title[:200],
        "notes": clean_notes[:1000],
        "due": clean_due[:120] or None,
        "requested_by": requested_by,
        "channel_id": channel_id,
        "thread_ts": thread_ts or None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "open",
    }
    parent = os.path.dirname(os.path.abspath(reminders_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(reminders_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    notified = False
    if notify is not None:
        lines = [f"Reminder dicatat ({record['id']}):", f"• {record['title']}"]
        if record["due"]:
            lines.append(f"• Waktu: {record['due']}")
        if record["notes"]:
            lines.append(f"• Catatan: {record['notes']}")
        if requested_by and requested_by != "?":
            lines.append(f"• Dari: <@{requested_by}> (channel {channel_id})")
        try:
            notified = bool(notify("\n".join(lines)))
        except Exception:  # noqa: BLE001 - reminder save must not fail on notify
            notified = False

    return {
        "reminder_id": record["id"],
        "title": record["title"],
        "notes": record["notes"],
        "due": record["due"],
        "status": "saved",
        "notified": notified,
    }


# ---------------------------------------------------------------------------
# Read-only database tools (Phase 2) — order lookups + fraud checks
# ---------------------------------------------------------------------------
# FREE tier (read-only), but they only work through predefined SQL templates
# from checks.yaml. The LLM never writes SQL; order ids are validated and
# always passed as bound parameters. When DATABASE_URL is unset these tools
# return a graceful "database not configured" error instead of crashing.

_ORDER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

_NOT_CONFIGURED = (
    "database not configured: set DATABASE_URL to a read-only database "
    "user (MySQL by default, DB_TYPE=postgres for Postgres) to enable "
    "order lookups (see README)."
)


def _get_db(settings) -> Database | None:
    """Build the read-only Database from settings, or None when unset."""
    if not settings.database_url:
        return None
    return Database(
        settings.database_url,
        db_type=getattr(settings, "db_type", "mysql"),
        statement_timeout_ms=settings.db_statement_timeout_ms,
        max_rows=settings.db_max_rows,
        redacted_columns=settings.redacted_columns,
    )


def _validate_order_id(order_id: str) -> str:
    order_id = (order_id or "").strip()
    if not _ORDER_ID_RE.match(order_id):
        raise ValueError(f"invalid order id: {order_id!r}")
    return order_id


_OUTLET_ID_KEYS = ("outlet_id", "outletId", "branch_id", "store_id")
_CUSTOMER_ID_KEYS = ("customer_id", "customerId", "user_id")


def _row_matches_actor_scope(
    row: dict,
    *,
    actor_outlet_id: str | None = None,
    actor_customer_id: str | None = None,
) -> bool:
    """Fail-closed check ensuring *row* belongs to the verified actor tenant."""
    if actor_outlet_id:
        matched = False
        for key in _OUTLET_ID_KEYS:
            if key in row and row[key] is not None and str(row[key]).strip() == str(actor_outlet_id).strip():
                matched = True
                break
        if not matched:
            return False
    if actor_customer_id:
        matched = False
        for key in _CUSTOMER_ID_KEYS:
            if key in row and row[key] is not None and str(row[key]).strip() == str(actor_customer_id).strip():
                matched = True
                break
        if not matched:
            return False
    return True


def lookup_order(
    order_id: str,
    ctx: ToolContext,
    db: Database | None = None,
    *,
    actor_outlet_id: str | None = None,
    actor_customer_id: str | None = None,
) -> dict:
    """Fetch one order row (PII-redacted). Returns {"found": bool, ...}."""
    order_id = _validate_order_id(order_id)
    db = db or getattr(ctx, "db", None) or _get_db(ctx.settings)
    if db is None:
        return {"error": _NOT_CONFIGURED, "order_id": order_id}
    try:
        lookups, _checks = load_checks(ctx.settings.checks_path, table=ctx.settings.order_table)
        row = run_get_order(db, lookups, order_id)
    except DatabaseError as exc:
        return {"error": str(exc), "order_id": order_id}
    if row is None:
        return {"found": False, "order_id": order_id}
    if not _row_matches_actor_scope(
        row, actor_outlet_id=actor_outlet_id, actor_customer_id=actor_customer_id
    ):
        return {"found": False, "order_id": order_id}
    return {"found": True, "order_id": order_id, "order": row}


def check_order(
    order_id: str,
    ctx: ToolContext,
    db: Database | None = None,
    *,
    actor_outlet_id: str | None = None,
    actor_customer_id: str | None = None,
) -> dict:
    """Run every fraud / missing-data check (base YAML + approved Firestore learned checks)."""
    order_id = _validate_order_id(order_id)
    db = db or getattr(ctx, "db", None) or _get_db(ctx.settings)
    if db is None:
        return {"error": _NOT_CONFIGURED, "order_id": order_id}
    if actor_outlet_id or actor_customer_id:
        ownership = lookup_order(
            order_id,
            ctx,
            db=db,
            actor_outlet_id=actor_outlet_id,
            actor_customer_id=actor_customer_id,
        )
        if not ownership.get("found"):
            return {"found": False, "order_id": order_id, "error": "order not found or not accessible"}
    try:
        _lookups, checks = load_effective_checks(ctx.settings)
        results = run_checks(db, checks, order_id)
    except DatabaseError as exc:
        return {"error": str(exc), "order_id": order_id}
    failed = [r["name"] for r in results if r["passed"] is False]
    errored = [r["name"] for r in results if r["passed"] is None and "error" in r]
    return {
        "order_id": order_id,
        "passed": not failed and not errored,
        "failed_checks": failed,
        "errored_checks": errored,
        "checks": results,
    }


def check_db_connection(settings, db: Database | None = None) -> dict:
    """Run a lightweight read-only ``SELECT 1 AS ok`` health check against the DB."""
    target_db = db or _get_db(settings)
    if target_db is None:
        return {"connected": False, "error": _NOT_CONFIGURED}
    try:
        rows = target_db.query("SELECT 1 AS ok")
        return {
            "connected": bool(rows),
            "db_type": target_db.db_type,
            "order_table": getattr(settings, "order_table", "orders"),
            "checks_path": getattr(settings, "checks_path", "checks.yaml"),
        }
    except DatabaseError as exc:
        return {"connected": False, "db_type": target_db.db_type, "error": str(exc)}


def handle_order_query(text: str, ctx: ToolContext, db: Database | None = None) -> dict | None:
    """Fast-path handler for order questions.

    Extracts the order id from *text*; returns None when there is no
    order id (caller falls through to the general LLM turn). Fraud /
    check wording runs the full check suite (plus order lookup summary),
    anything else is a plain lookup.
    """
    from .intent import extract_order_id, is_fraud_or_check_query

    order_id = extract_order_id(text)
    if order_id is None:
        return None
    if is_fraud_or_check_query(text):
        return {
            "mode": "check",
            "order_id": order_id,
            "lookup": lookup_order(order_id, ctx, db=db),
            "result": check_order(order_id, ctx, db=db),
        }
    return {"mode": "lookup", "order_id": order_id, "result": lookup_order(order_id, ctx, db=db)}


# ---------------------------------------------------------------------------
# Approval-tier proposals (create a pending record — never execute)
# ---------------------------------------------------------------------------

_SERVICE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_TARGET_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


def propose_restart(
    service: str,
    store: ApprovalStore,
    requested_by: str,
    channel_id: str,
    policies: dict | None = None,
    region: str = "",
) -> dict:
    """Propose restarting a service. Returns the pending action record."""
    if not _SERVICE_RE.match(service or ""):
        raise ValueError(f"invalid service name: {service!r}")
    check_policy(policies, service, "restart")
    entry = get_service_policy(policies, service) or {}
    if entry.get("platform") == "cloud_run":
        loc = (region or entry.get("region") or "").strip()
        payload = {"service": service, "region": loc}
        summary = f"Rollout restart Cloud Run service '{service}'" + (f" ({loc})" if loc else "") + "."
        return store.propose(
            action="cloud_run_restart",
            target=service,
            command=["cloud_run_restart", json.dumps(payload, ensure_ascii=False)],
            summary=summary,
            requested_by=requested_by,
            channel_id=channel_id,
        )
    command = ["systemctl", "restart", service]
    summary = f"Restart service '{service}' (systemctl restart {service})."
    return store.propose(
        action="restart_service",
        target=service,
        command=command,
        summary=summary,
        requested_by=requested_by,
        channel_id=channel_id,
    )


def propose_deploy(
    service: str,
    store: ApprovalStore,
    requested_by: str,
    channel_id: str,
    deploy_command_template: str = "",
    policies: dict | None = None,
    branch: str = "main",
) -> dict:
    """Propose a deploy of *service*. Returns the pending action record.

    For Cloud Run services with a ``cloudbuild_trigger`` in ``policies.yaml``,
    creates a ``cloud_build_deploy`` proposal. Otherwise uses
    ``DEPLOY_COMMAND_TEMPLATE`` (e.g. ``deploy.sh {service}``).
    """
    if not _TARGET_RE.match(service or ""):
        raise ValueError(f"invalid deploy service: {service!r}")
    check_policy(policies, service, "deploy")
    entry = get_service_policy(policies, service) or {}
    trigger_id = (entry.get("cloudbuild_trigger") or "").strip()
    if entry.get("platform") == "cloud_run" and trigger_id and not (deploy_command_template or "").strip():
        loc = (entry.get("region") or "").strip()
        clean_branch = (branch or "main").strip() or "main"
        payload = {
            "service": service,
            "trigger_id": trigger_id,
            "branch": clean_branch,
            "region": loc,
        }
        summary = (
            f"Deploy Cloud Run service '{service}' via Cloud Build trigger "
            f"'{trigger_id}' (branch '{clean_branch}')."
        )
        return store.propose(
            action="cloud_build_deploy",
            target=service,
            command=["cloud_build_deploy", json.dumps(payload, ensure_ascii=False)],
            summary=summary,
            requested_by=requested_by,
            channel_id=channel_id,
        )
    template = (deploy_command_template or "").strip()
    if not template:
        raise ValueError(
            "deploy entrypoint is not configured: set DEPLOY_COMMAND_TEMPLATE "
            "(e.g. 'deploy.sh {service}') or configure 'cloudbuild_trigger' in "
            "policies.yaml before proposing a deploy (see README)"
        )
    try:
        argv = shlex.split(template.replace("{service}", service))
    except ValueError as exc:
        raise ValueError(f"could not parse DEPLOY_COMMAND_TEMPLATE: {exc}") from exc
    if not argv:
        raise ValueError("DEPLOY_COMMAND_TEMPLATE produced an empty command")
    command = argv
    summary = f"Deploy service '{service}' (command: {' '.join(command)})."
    return store.propose(
        action="deploy",
        target=service,
        command=command,
        summary=summary,
        requested_by=requested_by,
        channel_id=channel_id,
    )


def propose_rollback(
    service: str,
    target_revision: str,
    store: ApprovalStore,
    requested_by: str,
    channel_id: str,
    policies: dict | None = None,
    region: str = "",
) -> dict:
    """Propose rolling back a Cloud Run service to *target_revision* (100% traffic)."""
    if not _SERVICE_RE.match(service or ""):
        raise ValueError(f"invalid service name: {service!r}")
    rev = (target_revision or "").strip()
    if not _SERVICE_RE.match(rev):
        raise ValueError(f"invalid target_revision: {target_revision!r}")
    check_policy(policies, service, "rollback")
    entry = get_service_policy(policies, service) or {}
    loc = (region or entry.get("region") or "").strip()
    payload = {"service": service, "target_revision": rev, "region": loc}
    summary = (
        f"Rollback Cloud Run service '{service}' to revision '{rev}' (100% traffic)"
        + (f" in {loc}" if loc else "")
        + "."
    )
    return store.propose(
        action="cloud_run_rollback",
        target=service,
        command=["cloud_run_rollback", json.dumps(payload, ensure_ascii=False)],
        summary=summary,
        requested_by=requested_by,
        channel_id=channel_id,
    )


def propose_scale(
    service: str,
    min_instances: int | None,
    max_instances: int | None,
    store: ApprovalStore,
    requested_by: str,
    channel_id: str,
    policies: dict | None = None,
    region: str = "",
) -> dict:
    """Propose updating Cloud Run min/max instances within policy bounds."""
    if not _SERVICE_RE.match(service or ""):
        raise ValueError(f"invalid service name: {service!r}")
    check_policy(policies, service, "scale")
    check_scale_bounds(policies, service, min_instances, max_instances)
    entry = get_service_policy(policies, service) or {}
    loc = (region or entry.get("region") or "").strip()
    payload = {
        "service": service,
        "min_instances": min_instances,
        "max_instances": max_instances,
        "region": loc,
    }
    parts = []
    if min_instances is not None:
        parts.append(f"min_instances={min_instances}")
    if max_instances is not None:
        parts.append(f"max_instances={max_instances}")
    summary = (
        f"Scale Cloud Run service '{service}' ({', '.join(parts)})"
        + (f" in {loc}" if loc else "")
        + "."
    )
    return store.propose(
        action="cloud_run_scale",
        target=service,
        command=["cloud_run_scale", json.dumps(payload, ensure_ascii=False)],
        summary=summary,
        requested_by=requested_by,
        channel_id=channel_id,
    )


def propose_run_command(
    command: str,
    store: ApprovalStore,
    requested_by: str,
    channel_id: str,
    policies: dict | None = None,
) -> dict:
    """Propose running an arbitrary command. The executor's binary allowlist
    decides at execution time whether it may run at all."""
    check_run_command_policy(policies)
    try:
        argv = shlex.split(command or "")
    except ValueError as exc:
        raise ValueError(f"could not parse command: {exc}") from exc
    if not argv:
        raise ValueError("empty command")
    summary = f"Run command: {command}"
    return store.propose(
        action="run_command",
        target=argv[0],
        command=argv,
        summary=summary,
        requested_by=requested_by,
        channel_id=channel_id,
    )


def propose_add_check(
    name: str,
    description: str,
    sql: str,
    pass_when: str,
    evidence_columns: list[str] | None,
    store: ApprovalStore,
    requested_by: str,
    channel_id: str,
    *,
    table: str = "orders",
    max_rows: int = 100,
    db: Database | None = None,
) -> dict:
    """Validate + dry-run a new read-only DB check and create a pending approval record.

    NEVER writes to checks.yaml or Firestore directly; the approver must approve & execute first.
    """
    spec = validate_candidate_check(
        name,
        description,
        sql,
        pass_when,
        evidence_columns,
        table=table,
        max_rows=max_rows,
        db=db,
    )
    summary = f"Add read-only DB check '{spec['name']}': {spec['description']}"
    return store.propose(
        action="add_check",
        target=spec["name"],
        command=["add_check", json.dumps(spec, ensure_ascii=False)],
        summary=summary,
        requested_by=requested_by,
        channel_id=channel_id,
    )


def propose_add_kb(
    title: str,
    category: str,
    content: str,
    store: ApprovalStore,
    requested_by: str,
    channel_id: str,
    *,
    slug: str = "",
    tags: list[str] | None = None,
    source: str = "",
) -> dict:
    """Validate a new knowledge-base entry and create a pending approval record.

    NEVER writes to Firestore or ``data/learned_kb.json`` directly; the approver must
    approve & execute first.
    """
    spec = validate_candidate_kb_entry(
        title,
        category,
        content,
        slug=slug,
        tags=tags,
        source=source,
    )
    summary = f"Add KB '{spec['title']}' ({spec['category']})"
    return store.propose(
        action="add_kb",
        target=f"{spec['category']}/{spec['slug']}",
        command=["add_kb", json.dumps(spec, ensure_ascii=False)],
        summary=summary,
        requested_by=requested_by,
        channel_id=channel_id,
    )


# ---------------------------------------------------------------------------
# Gated executor — the approval gate, enforced in code
# ---------------------------------------------------------------------------

def _default_runner(argv: list[str], allowed_binaries: list[str]) -> dict:
    """Run a command with shell=False, only if its binary is allowlisted."""
    binary = argv[0] if argv else ""
    if binary not in allowed_binaries:
        raise PermissionError(
            f"binary {binary!r} is not in ALLOWED_BINARIES; refusing to run"
        )
    proc = subprocess.run(argv, shell=False, capture_output=True, text=True, timeout=120)
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout[-2000:],
        "stderr": proc.stderr[-2000:],
    }


def execute_action(
    action_id: str,
    store: ApprovalStore,
    runner=None,
    allowed_binaries: list[str] | None = None,
    *,
    settings=None,
    learned_store=None,
    learned_kb_store=None,
    embedder=None,
    http_client=None,
    token_provider=None,
) -> dict:
    """Execute an approval-tier action — ONLY with a matching approved record.

    Raises:
        KeyError: unknown action id.
        PermissionError: the action is not approved (pending/denied), or its
            binary is not allowlisted.
        ValueError: the action was already executed.
    """
    action = store.get(action_id)
    if action is None:
        raise KeyError(f"unknown action: {action_id}")
    if action["status"] == "executed":
        raise ValueError(f"action {action_id} was already executed")
    if action["status"] != "approved":
        raise PermissionError(
            f"action {action_id} is {action['status']}, not approved — refusing to execute"
        )

    if action.get("action") == "add_check":
        cmd = list(action.get("command") or [])
        if len(cmd) < 2:
            raise ValueError("malformed add_check action payload")
        raw_spec = json.loads(cmd[1])
        table = getattr(settings, "order_table", "orders") if settings is not None else "orders"
        max_rows = getattr(settings, "db_max_rows", 100) if settings is not None else 100
        # Defense in depth: re-validate SQL before persisting.
        spec = validate_candidate_check(
            raw_spec.get("name", ""),
            raw_spec.get("description", ""),
            raw_spec.get("sql", ""),
            raw_spec.get("pass_when", ""),
            raw_spec.get("evidence_columns"),
            table=table,
            max_rows=max_rows,
        )
        target_store = learned_store
        if target_store is None:
            if settings is None:
                raise ValueError("settings or learned_store is required to save add_check")
            target_store = make_learned_checks_store(settings)
        saved = target_store.save_check(
            spec,
            approved_by=str(action.get("decided_by") or ""),
            table=table,
            max_rows=max_rows,
        )
        result = {"returncode": 0, **saved}
        store.mark_executed(action_id, result)
        return result

    if action.get("action") == "add_kb":
        cmd = list(action.get("command") or [])
        if len(cmd) < 2:
            raise ValueError("malformed add_kb action payload")
        raw_spec = json.loads(cmd[1])
        spec = validate_candidate_kb_entry(
            raw_spec.get("title", ""),
            raw_spec.get("category", "general"),
            raw_spec.get("content", ""),
            slug=raw_spec.get("slug", ""),
            tags=raw_spec.get("tags"),
            source=raw_spec.get("source", ""),
        )
        target_kb_store = learned_kb_store
        if target_kb_store is None:
            if settings is None:
                raise ValueError("settings or learned_kb_store is required to save add_kb")
            target_kb_store = make_learned_kb_store(settings)
        active_embedder = embedder
        emb_model = (
            getattr(settings, "gemini_embedding_model", DEFAULT_EMBEDDING_MODEL)
            if settings is not None
            else DEFAULT_EMBEDDING_MODEL
        )
        if (
            active_embedder is None
            and settings is not None
            and getattr(settings, "hybrid_rag_enabled", True)
        ):
            api_key = (
                getattr(settings, "gemini_api_key", "")
                or os.environ.get("GEMINI_API_KEY", "")
            ).strip()
            if api_key:
                try:
                    active_embedder = GeminiEmbedder(api_key, model=emb_model)
                except Exception:  # noqa: BLE001 - best-effort embedding
                    active_embedder = None
        saved = target_kb_store.save_entry(
            spec,
            approved_by=str(action.get("decided_by") or ""),
            embedder=active_embedder,
            embedding_model=emb_model,
        )
        result = {"returncode": 0, **saved}
        store.mark_executed(action_id, result)
        return result

    if action.get("action") == "create_github_issue":
        from .github_issues import create_github_issue

        cmd = list(action.get("command") or [])
        if len(cmd) < 2:
            raise ValueError("malformed create_github_issue action payload")
        raw_spec = json.loads(cmd[1])
        result = create_github_issue(
            raw_spec,
            settings=settings,
            approved_by=str(action.get("decided_by") or ""),
            action_id=action_id,
        )
        store.mark_executed(action_id, result)
        return result

    if action.get("action") in (
        "cloud_run_rollback",
        "cloud_run_scale",
        "cloud_run_restart",
        "cloud_build_deploy",
    ):
        from .devops.cloud_run import (
            execute_cloudbuild_deploy,
            execute_restart as execute_cloud_run_restart,
            execute_rollback as execute_cloud_run_rollback,
            execute_scale as execute_cloud_run_scale,
        )

        if settings is None:
            raise ValueError(f"settings is required to execute {action.get('action')}")
        cmd = list(action.get("command") or [])
        if len(cmd) < 2:
            raise ValueError(f"malformed {action.get('action')} action payload")
        payload = json.loads(cmd[1])
        act = action.get("action")
        if act == "cloud_run_rollback":
            result = execute_cloud_run_rollback(
                settings,
                payload["service"],
                payload["target_revision"],
                region=payload.get("region", ""),
                token_provider=token_provider,
                http_client=http_client,
            )
        elif act == "cloud_run_scale":
            result = execute_cloud_run_scale(
                settings,
                payload["service"],
                min_instances=payload.get("min_instances"),
                max_instances=payload.get("max_instances"),
                region=payload.get("region", ""),
                token_provider=token_provider,
                http_client=http_client,
            )
        elif act == "cloud_run_restart":
            result = execute_cloud_run_restart(
                settings,
                payload["service"],
                region=payload.get("region", ""),
                token_provider=token_provider,
                http_client=http_client,
            )
        else:
            result = execute_cloudbuild_deploy(
                settings,
                payload["service"],
                payload["trigger_id"],
                branch=payload.get("branch", "main"),
                region=payload.get("region", ""),
                token_provider=token_provider,
                http_client=http_client,
            )
        store.mark_executed(action_id, result)
        return result

    run = runner or (lambda argv: _default_runner(argv, allowed_binaries or []))
    result = run(list(action["command"]))
    store.mark_executed(action_id, result)
    return result


# ---------------------------------------------------------------------------
# Dispatcher (used by app.py): allowlist-checked tool calls from the LLM
# ---------------------------------------------------------------------------

class ToolContext:
    """Everything tool functions need: config, store, retriever paths."""

    def __init__(
        self,
        settings,
        store: ApprovalStore,
        db: Database | None = None,
        firebase_client=None,
    ):
        self.settings = settings
        self.store = store
        # Optional pre-built Database (used by tests to inject a fake).
        # When None, lookup_order/check_order build one from settings.
        self.db = db
        self.firebase_client = firebase_client
        self._policies = ...

    @property
    def policies(self) -> dict | None:
        """Per-service approval policies, loaded once (None = no file)."""
        if self._policies is ...:
            self._policies = load_policies(self.settings.policies_path)
        return self._policies

    @property
    def index_path(self) -> str | None:
        candidate = "data/kb_index.json"
        return candidate if os.path.exists(candidate) else None


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


def list_db_tables(settings, db: Database | None = None, limit: int = 50) -> dict:
    """List tables in the configured read-only database (SELECT on information_schema)."""
    cap = max(1, min(int(limit or 50), 100))
    active_db = db or _get_db(settings)
    if active_db is None or not active_db.is_configured:
        return {"configured": False, "tables": [], "error": "database is not configured"}
    try:
        tables = active_db.list_tables(limit=cap)
    except DatabaseError as exc:
        return {"configured": True, "tables": [], "error": str(exc)}
    return {"configured": True, "count": len(tables), "tables": tables}


def describe_db_table(table: str, settings, db: Database | None = None) -> dict:
    """Return column names and types for one table (read-only)."""
    clean_table = (table or "").strip()
    if not _IDENT_RE.match(clean_table):
        raise ValueError(f"invalid table name {table!r}")
    active_db = db or _get_db(settings)
    if active_db is None or not active_db.is_configured:
        return {"configured": False, "table": clean_table, "columns": [], "error": "database is not configured"}
    try:
        rows = active_db.describe_table(clean_table)
    except DatabaseError as exc:
        return {"configured": True, "table": clean_table, "columns": [], "error": str(exc)}
    return {"configured": True, "table": clean_table, "columns": rows}


def query_readonly_sql(
    sql: str,
    settings,
    db: Database | None = None,
    limit: int = 50,
) -> dict:
    """Execute an ad-hoc SELECT query via Database.query (SELECT-only, LIMIT & PII-redacted)."""
    clean_sql = (sql or "").strip()
    if not clean_sql:
        raise ValueError("sql must not be empty")
    cap = max(1, min(int(limit or 50), 100))
    active_db = db or _get_db(settings)
    if active_db is None or not active_db.is_configured:
        return {"configured": False, "row_count": 0, "rows": [], "error": "database is not configured"}
    try:
        rows = active_db.query(clean_sql)
    except (ValueError, DatabaseError) as exc:
        return {"configured": True, "row_count": 0, "rows": [], "error": str(exc)}
    trimmed = rows[:cap]
    return {"configured": True, "row_count": len(trimmed), "rows": trimmed}


def web_search(
    query: str,
    settings,
    max_results: int = 5,
    http_post=None,
) -> dict:
    """Search the web using Tavily (if TAVILY_API_KEY is set) or Gemini Google Search grounding."""
    clean_query = (query or "").strip()
    if not clean_query:
        raise ValueError("query must not be empty")
    cap = max(1, min(int(max_results or 5), 10))

    tavily_key = (
        getattr(settings, "tavily_api_key", "")
        or os.environ.get("TAVILY_API_KEY", "")
    ).strip()
    if tavily_key:
        payload = {
            "api_key": tavily_key,
            "query": clean_query,
            "max_results": cap,
            "include_answer": True,
        }
        try:
            if http_post is not None:
                data = http_post("https://api.tavily.com/search", payload)
            else:
                req = urllib.request.Request(
                    "https://api.tavily.com/search",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=12) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            sources = [
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "snippet": (item.get("content") or "")[:300],
                }
                for item in (data.get("results") or [])[:cap]
            ]
            return {
                "found": bool(data.get("answer") or sources),
                "provider": "tavily",
                "query": clean_query,
                "answer": data.get("answer", ""),
                "sources": sources,
            }
        except Exception as exc:
            return {"found": False, "provider": "tavily", "query": clean_query, "error": str(exc)}

    gemini_key = (getattr(settings, "gemini_api_key", "") or "").strip()
    if gemini_key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=gemini_key)
            model = getattr(settings, "gemini_model", "gemini-2.5-flash") or "gemini-2.5-flash"
            resp = client.models.generate_content(
                model=model,
                contents=clean_query,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.1,
                ),
            )
            answer_text = (getattr(resp, "text", None) or "").strip()
            return {
                "found": bool(answer_text),
                "provider": "gemini_google_search",
                "query": clean_query,
                "answer": answer_text,
                "sources": [],
            }
        except Exception as exc:
            return {
                "found": False,
                "provider": "gemini_google_search",
                "query": clean_query,
                "error": str(exc),
            }

    return {
        "found": False,
        "provider": "none",
        "query": clean_query,
        "error": "web_search is not configured (set TAVILY_API_KEY or GEMINI_API_KEY)",
    }


@traceable(name="tools.dispatch_tool", run_type="tool")
def dispatch_tool(name: str, args: dict, ctx: ToolContext, requested_by: str, channel_id: str) -> dict:
    """Run one LLM-requested tool call. Rejects anything off the allowlist.

    Returns a result dict (never raises for a bad tool name — the LLM gets a
    refusal it can report). Argument validation errors raise ValueError and
    are reported the same way by the caller.
    """
    if name in guardrails.FORBIDDEN_TOOLS or not guardrails.is_allowed_tool(name):
        return {"error": f"tool {name!r} is not allowed"}
    if name in guardrails.DEVOPS_ONLY_TOOLS and not guardrails.is_devops_channel(
        channel_id, ctx.settings
    ):
        return {
            "error": (
                f"tool {name!r} is restricted to internal DevOps/Incident channels "
                f"and cannot be used in this channel"
            )
        }
    if name == "get_gcp_metrics":
        from .devops.gcp_metrics import fetch_gcp_metrics

        return fetch_gcp_metrics(
            ctx.settings,
            service=str(args.get("service") or ""),
            minutes=args.get("minutes"),
            include_sql=bool(args.get("include_sql", True)),
            include_vm=bool(args.get("include_vm", True)),
        )
    if name == "get_gcp_billing_summary":
        from .devops.finops import fetch_gcp_billing_summary

        return fetch_gcp_billing_summary(
            ctx.settings,
            month=str(args.get("month") or ""),
            top_n=int(args.get("top_n") or 8),
        )
    if name == "check_infra_health":
        from .devops.infra_health import check_infra_health

        return check_infra_health(
            ctx.settings,
            target=str(args.get("target") or "all"),
            slow_threshold_seconds=int(args.get("slow_threshold_seconds") or 2),
            db=ctx.db,
        )
    if name == "list_cloud_run_revisions":
        from .devops.cloud_run import list_revisions

        return list_revisions(
            ctx.settings,
            service=str(args.get("service") or ""),
            region=str(args.get("region") or ""),
            limit=int(args.get("limit") or 5),
        )
    if name == "get_ci_status":
        from .devops.ci_status import get_ci_status

        return get_ci_status(
            ctx.settings,
            service=str(args.get("service") or ""),
            limit=int(args.get("limit") or 5),
        )
    if name == "healthcheck":
        urls = args.get("urls") or ctx.settings.healthcheck_urls
        return {"results": healthcheck(urls)}
    if name == "read_logs":
        paths = args.get("paths") or ctx.settings.log_paths
        return {"results": read_logs(paths, ctx.settings.log_paths)}
    if name == "get_error_summary":
        from .crew.tools.incident_history_tool import fetch_incident_history

        return fetch_incident_history(
            ctx.settings,
            period=str(args.get("period") or "today"),
            hours=args.get("hours"),
            service=str(args.get("service") or ""),
            severity=str(args.get("severity") or ""),
            include_slack_history=bool(args.get("include_slack_history", True)),
        )
    if name == "check_firebase_sync":
        from .crew.tools.firebase_sync_tool import (
            fetch_firebase_sync_logs,
            resolve_firebase_project_id,
        )

        raw = fetch_firebase_sync_logs(
            mode=str(args.get("mode") or "all"),
            outlet_id=str(args.get("outlet_id") or ""),
            order_id=str(args.get("order_id") or ""),
            limit=int(args.get("limit") or getattr(ctx.settings, "firebase_sync_max_entries", 25)),
            project_id=resolve_firebase_project_id(ctx.settings),
            database=getattr(ctx.settings, "firebase_firestore_database", "(default)"),
            redacted_columns=getattr(ctx.settings, "redacted_columns", None),
            client=ctx.firebase_client,
        )
        return json.loads(raw)
    if name == "answer_from_docs":
        return answer_from_docs(
            args.get("query", ""),
            docs_dir=ctx.settings.docs_dir,
            index_path=ctx.index_path,
            settings=ctx.settings,
            audience_role=args.get("_actor_role"),
        )
    if name == "create_reminder":
        audit_dir = os.path.dirname(os.path.abspath(ctx.settings.audit_log_path)) or "."
        reminders_path = os.path.join(audit_dir, "reminders.jsonl")
        return create_reminder(
            args.get("title", ""),
            notes=args.get("notes", ""),
            due=args.get("due", ""),
            requested_by=requested_by,
            channel_id=channel_id,
            reminders_path=reminders_path,
        )
    if name == "lookup_order":
        return lookup_order(
            args.get("order_id", ""),
            ctx,
            db=ctx.db,
            actor_outlet_id=args.get("_actor_outlet_id"),
            actor_customer_id=args.get("_actor_customer_id"),
        )
    if name == "check_order":
        return check_order(
            args.get("order_id", ""),
            ctx,
            db=ctx.db,
            actor_outlet_id=args.get("_actor_outlet_id"),
            actor_customer_id=args.get("_actor_customer_id"),
        )
    if name == "list_db_tables":
        return list_db_tables(ctx.settings, db=ctx.db, limit=int(args.get("limit", 50)))
    if name == "describe_db_table":
        return describe_db_table(args.get("table", ""), ctx.settings, db=ctx.db)
    if name == "query_readonly_sql":
        return query_readonly_sql(
            args.get("sql", ""),
            ctx.settings,
            db=ctx.db,
            limit=int(args.get("limit", 50)),
        )
    if name == "web_search":
        return web_search(
            args.get("query", ""),
            ctx.settings,
            max_results=int(args.get("max_results", 5)),
        )
    if name == "propose_restart":
        record = propose_restart(
            args.get("service", ""),
            ctx.store,
            requested_by,
            channel_id,
            policies=ctx.policies,
            region=str(args.get("region") or ""),
        )
        return {"action_id": record["id"], "status": "pending", "summary": record["summary"]}
    if name == "propose_deploy":
        service = args.get("service") or args.get("target", "")
        record = propose_deploy(
            service,
            ctx.store,
            requested_by,
            channel_id,
            deploy_command_template=ctx.settings.deploy_command_template,
            policies=ctx.policies,
            branch=str(args.get("branch") or "main"),
        )
        return {"action_id": record["id"], "status": "pending", "summary": record["summary"]}
    if name == "propose_rollback":
        record = propose_rollback(
            args.get("service", ""),
            args.get("target_revision", ""),
            ctx.store,
            requested_by,
            channel_id,
            policies=ctx.policies,
            region=str(args.get("region") or ""),
        )
        return {"action_id": record["id"], "status": "pending", "summary": record["summary"]}
    if name == "propose_scale":
        raw_min = args.get("min_instances")
        raw_max = args.get("max_instances")
        record = propose_scale(
            args.get("service", ""),
            int(raw_min) if raw_min is not None else None,
            int(raw_max) if raw_max is not None else None,
            ctx.store,
            requested_by,
            channel_id,
            policies=ctx.policies,
            region=str(args.get("region") or ""),
        )
        return {"action_id": record["id"], "status": "pending", "summary": record["summary"]}
    if name == "propose_run_command":
        record = propose_run_command(args.get("command", ""), ctx.store, requested_by, channel_id, policies=ctx.policies)
        return {"action_id": record["id"], "status": "pending", "summary": record["summary"]}
    if name == "propose_add_check":
        db = ctx.db or _get_db(ctx.settings)
        record = propose_add_check(
            name=args.get("name", ""),
            description=args.get("description", ""),
            sql=args.get("sql", ""),
            pass_when=args.get("pass_when", "empty"),
            evidence_columns=args.get("evidence_columns") or [],
            store=ctx.store,
            requested_by=requested_by,
            channel_id=channel_id,
            table=ctx.settings.order_table,
            max_rows=ctx.settings.db_max_rows,
            db=db,
        )
        return {"action_id": record["id"], "status": "pending", "summary": record["summary"]}
    if name == "propose_add_kb":
        record = propose_add_kb(
            title=args.get("title", ""),
            category=args.get("category", "general"),
            content=args.get("content", ""),
            slug=args.get("slug", ""),
            tags=args.get("tags") or [],
            source=args.get("source", f"slack:{requested_by}"),
            store=ctx.store,
            requested_by=requested_by,
            channel_id=channel_id,
        )
        return {"action_id": record["id"], "status": "pending", "summary": record["summary"]}
    return {"error": f"unknown tool {name!r}"}


TOOL_SCHEMAS = [
    {
        "name": "healthcheck",
        "description": "GET each URL and report status + latency.",
        "args": {"urls": "list of URLs (optional, defaults to configured list)"},
    },
    {
        "name": "read_logs",
        "description": "Tail configured log files (paths must be in LOG_PATHS).",
        "args": {"paths": "list of log file paths (optional, defaults to configured list)"},
    },
    {
        "name": "get_error_summary",
        "description": "Collect and summarize recorded error alerts, RCAs, and Slack alert history for a time window (read-only).",
        "args": {
            "period": "optional preset: 'today' (default), 'yesterday', or 'week'",
            "hours": "optional lookback in hours (1-168, overrides period)",
            "service": "optional service name filter (e.g. 'go-outlet', 'go-ho')",
            "severity": "optional severity filter: low, medium, high, critical",
        },
    },
    {
        "name": "check_firebase_sync",
        "description": (
            "Inspect Firebase Firestore POS dead-letter transactions and failed "
            "transaction_queue sync entries (read-only, PII-redacted)."
        ),
        "args": {
            "mode": "optional: 'all' (default), 'dead_letters', 'unsynced', 'transaction_queue', or 'order'",
            "outlet_id": "optional outlet ID to filter outlets/{outlet_id}/...",
            "order_id": "optional POS order UUID / localOrderID to inspect",
            "limit": "optional max entries (1..50)",
        },
    },
    {
        "name": "answer_from_docs",
        "description": "Search the knowledge base and return grounded chunks with citations.",
        "args": {"query": "the question to search for"},
    },
    {
        "name": "create_reminder",
        "description": "Save a reminder or follow-up note when someone asks to be reminded or to remember an item (free tier).",
        "args": {
            "title": "short description of what to remember, e.g. 'Fix Employee App issues including update profile'",
            "notes": "optional extra context or details",
            "due": "optional target date/time if mentioned, e.g. 'besok 09:00' or ''",
        },
    },
    {
        "name": "log_task",
        "description": "Log a bug report, feature request, or work item as a structured task and send it to the approver on Telegram (free tier).",
        "args": {"request": "clear description of the bug/feature/work item to log"},
    },
    {
        "name": "lookup_order",
        "description": "Look up one order by id (read-only, PII-redacted). Returns the order summary or found=false.",
        "args": {"order_id": "the order id, e.g. ORD-2026-001"},
    },
    {
        "name": "check_order",
        "description": "Run the fraud / missing-data checks for one order id (read-only). Reports which checks passed or failed.",
        "args": {"order_id": "the order id, e.g. ORD-2026-001"},
    },
    {
        "name": "propose_restart",
        "description": "PROPOSE restarting a service. Creates a pending approval request; does NOT restart anything.",
        "args": {"service": "service name, e.g. api"},
    },
    {
        "name": "propose_deploy",
        "description": "PROPOSE a deploy of a service. Creates a pending approval request; does NOT deploy. Requires DEPLOY_COMMAND_TEMPLATE to be configured.",
        "args": {"service": "service name, e.g. api"},
    },
    {
        "name": "propose_run_command",
        "description": "PROPOSE running a command. Creates a pending approval request; does NOT run anything.",
        "args": {"command": "the command line to propose"},
    },
    {
        "name": "propose_add_check",
        "description": (
            "PROPOSE adding a new read-only SQL check to the permanent check catalog "
            "(Firestore or checks.rhs.yaml). Validates + dry-runs the SELECT query first; "
            "requires human approval before anything is saved."
        ),
        "args": {
            "name": "snake_case check name (e.g. voucher_usage_check)",
            "description": "what this check verifies",
            "sql": "single SELECT query using %(order_id)s placeholder and optional {table}",
            "pass_when": "'empty' (anomaly check) or 'non_empty' (existence/info check)",
            "evidence_columns": "list of column names to show in results",
        },
    },
    {
        "name": "propose_add_kb",
        "description": (
            "PROPOSE adding a new knowledge-base article/runbook note from user input "
            "(saved to Firestore or data/learned_kb.json only after the approver approves)."
        ),
        "args": {
            "title": "concise article title (e.g. 'Outlet POS Offline Sync Workaround')",
            "category": "category slug (e.g. 'runbooks', 'features', 'pos', 'outlet', 'ho', 'general')",
            "content": "clear structured markdown explanation, symptoms, root cause, and steps",
            "slug": "optional URL-safe slug (auto-derived from title if omitted)",
            "tags": "optional list of short keyword tags",
        },
    },
    {
        "name": "get_gcp_metrics",
        "description": (
            "Query GCP Cloud Monitoring for 4 Golden Signals (Cloud Run latency p95, "
            "5xx count, CPU/memory, billable time; Cloud SQL CPU/memory/disk/connections; "
            "Redis VM CPU). Read-only, internal DevOps channel only."
        ),
        "args": {
            "service": "optional Cloud Run service name (defaults to configured list)",
            "minutes": "optional lookback window in minutes (5-1440, default 60)",
            "include_sql": "optional bool (default true)",
            "include_vm": "optional bool (default true)",
        },
    },
    {
        "name": "get_gcp_billing_summary",
        "description": (
            "Query monthly GCP billing spend breakdown per service from BigQuery "
            "Cloud Billing Export (with projected month-end spend and budget status). "
            "Read-only, internal DevOps channel only."
        ),
        "args": {
            "month": "optional invoice month in YYYYMM format (defaults to current month)",
            "top_n": "optional number of top services to return (default 8)",
        },
    },
    {
        "name": "check_infra_health",
        "description": (
            "Inspect Database active connections / slow queries and Redis memory / "
            "queue depth (read-only, internal DevOps channel only)."
        ),
        "args": {
            "target": "optional: 'all' (default), 'db', or 'redis'",
            "slow_threshold_seconds": "optional slow query threshold in seconds (default 2)",
        },
    },
    {
        "name": "list_cloud_run_revisions",
        "description": (
            "List Cloud Run revisions, active traffic split, and current scaling "
            "config for a service (read-only, internal DevOps channel only)."
        ),
        "args": {
            "service": "Cloud Run service name (e.g. be-v2)",
            "region": "optional GCP region (defaults to GCP_REGION)",
            "limit": "optional max revisions to return (default 5)",
        },
    },
    {
        "name": "get_ci_status",
        "description": (
            "Check recent Google Cloud Build runs and GitHub commits / Actions "
            "workflow runs for a service or repo (read-only, internal DevOps channel only)."
        ),
        "args": {
            "service": "service or repo key (e.g. be-v2, go-ho)",
            "limit": "optional max items (default 5)",
        },
    },
    {
        "name": "propose_rollback",
        "description": (
            "PROPOSE rolling back a Cloud Run service to a previous healthy revision "
            "(100% traffic shift). Creates a pending approval request; does NOT execute."
        ),
        "args": {
            "service": "Cloud Run service name (e.g. be-v2)",
            "target_revision": "target revision name from list_cloud_run_revisions",
            "region": "optional GCP region",
        },
    },
    {
        "name": "propose_scale",
        "description": (
            "PROPOSE updating Cloud Run min_instances / max_instances within "
            "policies.yaml bounds. Creates a pending approval request; does NOT execute."
        ),
        "args": {
            "service": "Cloud Run service name (e.g. be-v2)",
            "min_instances": "optional integer >= 0",
            "max_instances": "optional integer >= 1",
            "region": "optional GCP region",
        },
    },
    {
        "name": "list_db_tables",
        "description": "List available tables in the read-only database (schema discovery).",
        "args": {"limit": "optional max tables to list (default 50)"},
    },
    {
        "name": "describe_db_table",
        "description": "Show columns and data types for a single database table (read-only).",
        "args": {"table": "exact table name to inspect"},
    },
    {
        "name": "query_readonly_sql",
        "description": (
            "Run a read-only SELECT (or WITH ... SELECT) SQL query against the read replica. "
            "Writes/DDL are blocked, LIMIT is enforced, and PII columns are redacted."
        ),
        "args": {
            "sql": "single SELECT query with a LIMIT clause",
            "limit": "optional max rows to return (1..100, default 50)",
        },
    },
    {
        "name": "web_search",
        "description": "Search the web for external documentation, error messages, or up-to-date info.",
        "args": {
            "query": "search query",
            "max_results": "optional max results (1..10, default 5)",
        },
    },
]
