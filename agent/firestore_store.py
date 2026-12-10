"""Firestore-backed approval store + audit sink (Phase 3).

The SQLite ``approvals.db`` and ``audit.log`` live on the container's
ephemeral disk and are lost when Cloud Run restarts an instance. This
module moves that state to Firestore, which survives restarts.

- ``FirestoreApprovalStore`` has the SAME interface as the SQLite
  ``ApprovalStore`` (propose / get / list_pending / approve / deny /
  mark_executed), so the rest of the code does not care which backend is
  in use. Select it with ``APPROVALS_BACKEND=firestore`` (default
  ``sqlite``).
- ``FirestoreAuditSink`` writes one document per audit event to the
  ``audit_events`` collection. With ``AUDIT_BACKEND=firestore`` the local
  JSONL file is STILL written — Firestore is an additional sink, not a
  replacement for the local record.
- On Cloud Run the runtime service account is used (no key file). It
  needs ``roles/datastore.user`` on the GCP project. Locally, Firestore
  degrades gracefully: constructing the store without credentials raises
  ``FirestoreUnavailableError`` with a clear message (set
  ``GOOGLE_APPLICATION_CREDENTIALS`` or use the emulator) — importing
  this module never crashes the bot.
"""

from __future__ import annotations

import sys
import uuid
from datetime import datetime, timezone

try:  # google-cloud-firestore is optional for local dev without GCP.
    from google.cloud import firestore as _firestore
except ImportError:  # pragma: no cover - exercised when the lib is absent
    _firestore = None

ACTIONS_COLLECTION = "approval_actions"
AUDIT_COLLECTION = "audit_events"

STATUSES = ("pending", "approved", "denied", "executed")


class FirestoreUnavailableError(RuntimeError):
    """Raised when Firestore cannot be used (no library / no credentials)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_firestore_client(project_id: str | None = None, database: str | None = None):
    """Build a Firestore client, or raise FirestoreUnavailableError.

    Uses Application Default Credentials: the Cloud Run runtime service
    account on GCP, or GOOGLE_APPLICATION_CREDENTIALS locally, or the
    Firestore emulator when FIRESTORE_EMULATOR_HOST is set.
    """
    if _firestore is None:
        raise FirestoreUnavailableError(
            "google-cloud-firestore is not installed — run "
            "`pip install -r requirements.txt`"
        )
    try:
        kwargs = {"project": project_id or None}
        if database and database != "(default)":
            kwargs["database"] = database
        return _firestore.Client(**kwargs)
    except Exception as exc:  # noqa: BLE001 - surface as a clear setup error
        raise FirestoreUnavailableError(
            "Firestore is not available: "
            f"{exc}. Set GOOGLE_APPLICATION_CREDENTIALS to a service-account "
            "key, use the Firestore emulator (FIRESTORE_EMULATOR_HOST), or "
            "on Cloud Run grant roles/datastore.user to the runtime service "
            "account."
        ) from exc


def _record_from_doc(doc_id: str, data: dict | None) -> dict | None:
    if data is None:
        return None
    return {
        "id": doc_id,
        "action": data.get("action", ""),
        "target": data.get("target", ""),
        "command": list(data.get("command") or []),
        "summary": data.get("summary", ""),
        "requested_by": data.get("requested_by", ""),
        "channel_id": data.get("channel_id", ""),
        "status": data.get("status", "pending"),
        "created_at": data.get("created_at", ""),
        "decided_by": data.get("decided_by"),
        "decided_at": data.get("decided_at"),
        "result": data.get("result"),
    }


class FirestoreApprovalStore:
    """Firestore-backed approval store (same interface as ApprovalStore)."""

    def __init__(self, client=None, project_id: str | None = None, database: str | None = None):
        if client is not None:
            self._client = client
        elif database and database != "(default)":
            self._client = get_firestore_client(project_id, database=database)
        else:
            self._client = get_firestore_client(project_id)
        self._collection = self._client.collection(ACTIONS_COLLECTION)

    def close(self) -> None:
        """No-op (kept for interface parity with the SQLite store)."""

    def propose(
        self,
        action: str,
        target: str,
        command: list[str],
        summary: str,
        requested_by: str,
        channel_id: str,
    ) -> dict:
        """Create a pending action. Returns the action record."""
        action_id = uuid.uuid4().hex[:12]
        data = {
            "action": action,
            "target": target,
            "command": list(command),
            "summary": summary,
            "requested_by": requested_by,
            "channel_id": channel_id,
            "status": "pending",
            "created_at": _now(),
            "decided_by": None,
            "decided_at": None,
            "result": None,
        }
        self._collection.document(action_id).set(data)
        return self.get(action_id)

    def get(self, action_id: str) -> dict | None:
        snap = self._collection.document(action_id).get()
        if not snap.exists:
            return None
        return _record_from_doc(action_id, snap.to_dict())

    def list_pending(self) -> list[dict]:
        query = self._collection.where("status", "==", "pending").stream()
        records = [
            _record_from_doc(doc.id, doc.to_dict()) for doc in query
        ]
        records.sort(key=lambda r: r.get("created_at", ""))
        return records

    def approve(self, action_id: str, user_id: str) -> dict:
        """Mark a pending action approved. Raises ValueError if not pending."""
        action = self.get(action_id)
        if action is None:
            raise KeyError(f"unknown action: {action_id}")
        if action["status"] != "pending":
            raise ValueError(f"action {action_id} is {action['status']}, not pending")
        self._collection.document(action_id).update(
            {"status": "approved", "decided_by": user_id, "decided_at": _now()}
        )
        return self.get(action_id)

    def deny(self, action_id: str, user_id: str) -> dict:
        """Mark a pending action denied. Raises ValueError if not pending."""
        action = self.get(action_id)
        if action is None:
            raise KeyError(f"unknown action: {action_id}")
        if action["status"] != "pending":
            raise ValueError(f"action {action_id} is {action['status']}, not pending")
        self._collection.document(action_id).update(
            {"status": "denied", "decided_by": user_id, "decided_at": _now()}
        )
        return self.get(action_id)

    def mark_executed(self, action_id: str, result: dict) -> dict:
        """Record an execution result. Only valid from status 'approved'."""
        action = self.get(action_id)
        if action is None:
            raise KeyError(f"unknown action: {action_id}")
        if action["status"] != "approved":
            raise ValueError(f"action {action_id} is {action['status']}, not approved")
        self._collection.document(action_id).update(
            {"status": "executed", "result": dict(result)}
        )
        return self.get(action_id)


class FirestoreAuditSink:
    """Writes audit events to the ``audit_events`` collection (best-effort).

    One document per event, auto-id. ``write`` never raises: the local
    JSONL file is the durable record, Firestore is the searchable mirror.
    """

    def __init__(self, client=None, project_id: str | None = None, database: str | None = None):
        if client is not None:
            self._client = client
        elif database and database != "(default)":
            self._client = get_firestore_client(project_id, database=database)
        else:
            self._client = get_firestore_client(project_id)
        self._collection = self._client.collection(AUDIT_COLLECTION)

    def write(self, entry: dict) -> None:
        try:
            self._collection.add(dict(entry))
        except Exception:  # noqa: BLE001 - audit mirror must never crash
            pass


def make_approval_store(settings):
    """Build the approval store for ``settings.approvals_backend``.

    ``firestore`` and ``redis`` fall back to local SQLite with a clear warning
    when unavailable, so a misconfigured deploy still runs (with ephemeral
    approvals) instead of refusing to start.
    """
    from .approvals import ApprovalStore

    backend = getattr(settings, "approvals_backend", "sqlite") or "sqlite"
    if backend == "firestore":
        try:
            return FirestoreApprovalStore(
                project_id=getattr(settings, "gcp_project_id", "") or None,
                database=getattr(settings, "firestore_database", None) or None,
            )
        except FirestoreUnavailableError as exc:
            print(
                f"WARNING: {exc} — falling back to local SQLite approvals "
                "(pending approvals will be lost on restart).",
                file=sys.stderr,
            )
            return ApprovalStore(settings.approvals_db_path)
    if backend == "redis":
        from .redis_store import RedisApprovalStore, RedisUnavailableError

        try:
            return RedisApprovalStore(
                redis_url=getattr(settings, "redis_url", "") or "",
                default_ttl_seconds=getattr(settings, "approval_ttl_seconds", 3600),
            )
        except RedisUnavailableError as exc:
            print(
                f"WARNING: {exc} — falling back to local SQLite approvals "
                "(pending approvals will be lost on restart).",
                file=sys.stderr,
            )
            return ApprovalStore(settings.approvals_db_path)
    if backend != "sqlite":
        raise ValueError(
            f"unknown APPROVALS_BACKEND: {backend!r} (use sqlite|firestore|redis)"
        )
    return ApprovalStore(settings.approvals_db_path)


def make_audit_sink(settings):
    """Build the Firestore audit sink, or None when not configured.

    Returns None for ``AUDIT_BACKEND=file`` (default) and when Firestore
    is unavailable (a warning is printed; the local file still records
    everything).
    """
    backend = getattr(settings, "audit_backend", "file") or "file"
    if backend != "firestore":
        if backend != "file":
            raise ValueError(f"unknown AUDIT_BACKEND: {backend!r} (use file|firestore)")
        return None
    try:
        return FirestoreAuditSink(
            project_id=getattr(settings, "gcp_project_id", "") or None,
            database=getattr(settings, "firestore_database", None) or None,
        )
    except FirestoreUnavailableError as exc:
        print(
            f"WARNING: {exc} — audit events will only go to the local file.",
            file=sys.stderr,
        )
        return None
