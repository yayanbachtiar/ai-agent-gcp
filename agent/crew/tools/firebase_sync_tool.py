"""Firebase / Firestore read-only POS sync & dead-letter inspection tool.

Inspects POS offline-sync collections in Firestore (strictly read-only;
requires ``roles/datastore.viewer`` on the Firebase GCP project):
- ``outlets/{outletId}/transactions`` (``isDeadLetter``, ``isSynced``, ``lastSyncError``)
- ``outlets/{outletId}/transaction_queue`` (fallback retry queue)

Uses ``FIREBASE_PROJECT_ID`` when set, falling back to
``GCP_LOGGING_PROJECT_ID`` and then ``GCP_PROJECT_ID``.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from ...firestore_store import FirestoreUnavailableError, get_firestore_client

ALLOWED_MODES = frozenset(
    {"all", "dead_letters", "unsynced", "transaction_queue", "order"}
)
_SAFE_OUTLET_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_ORDER_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_MAX_ERROR_CHARS = 600

# Bulky JSON payload blobs omitted from diagnostic summaries to save tokens.
_OMITTED_BLOB_FIELDS = frozenset(
    {
        "transactionDetailsJson",
        "paymentMethodJson",
        "paymentMethodsJson",
        "transactionPaymentJson",
        "transactionVoucherJson",
        "bundled",
    }
)

_DEFAULT_REDACTED = (
    "email",
    "phone",
    "telephone",
    "address",
    "full_name",
    "customer_name",
    "employee_name",
    "customer_email",
    "customer_phone",
)


def resolve_firebase_project_id(settings) -> str:
    """Resolve Firebase GCP project ID with fallback to logging/default project."""
    return (
        getattr(settings, "firebase_project_id", "")
        or getattr(settings, "gcp_logging_project_id", "")
        or getattr(settings, "gcp_project_id", "")
        or ""
    ).strip()


def _normalize_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (key or "").lower())


def _is_redacted_key(key: str, normalized_redacted: set[str]) -> bool:
    norm = _normalize_key(key)
    if not norm:
        return False
    return any(token and token in norm for token in normalized_redacted)


def _serialize_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, str):
        if len(value) > _MAX_ERROR_CHARS:
            return value[: _MAX_ERROR_CHARS - 3] + "..."
        return value
    if isinstance(value, (list, tuple)):
        return [_serialize_value(v) for v in value[:20]]
    if isinstance(value, dict):
        return {str(k): _serialize_value(v) for k, v in list(value.items())[:20]}
    return str(value)


def _extract_outlet_from_path(path: str) -> str:
    parts = [p for p in (path or "").split("/") if p]
    if len(parts) >= 2 and parts[0] == "outlets":
        return parts[1]
    return ""


def _format_doc(
    doc: Any,
    *,
    source_collection: str,
    normalized_redacted: set[str],
) -> dict:
    raw = doc.to_dict() if hasattr(doc, "to_dict") else (doc if isinstance(doc, dict) else {})
    data = raw or {}
    ref = getattr(doc, "reference", None)
    path = str(getattr(ref, "path", "") or "")
    doc_id = str(getattr(doc, "id", "") or data.get("localOrderID") or data.get("orderUuid") or "")

    outlet_id = str(
        data.get("outletID")
        or data.get("outletId")
        or _extract_outlet_from_path(path)
        or ""
    )

    cleaned: dict[str, Any] = {
        "doc_id": doc_id,
        "collection": source_collection,
        "outlet_id": outlet_id,
    }
    if path:
        cleaned["path"] = path

    for key, val in data.items():
        if key in _OMITTED_BLOB_FIELDS:
            continue
        if _is_redacted_key(str(key), normalized_redacted):
            cleaned[str(key)] = "[redacted]"
        else:
            cleaned[str(key)] = _serialize_value(val)

    return cleaned


def _query_collection(
    client,
    *,
    collection_name: str,
    outlet_id: str,
    field_name: str,
    field_value: Any,
    limit: int,
) -> list[Any]:
    if outlet_id:
        base = (
            client.collection("outlets")
            .document(outlet_id)
            .collection(collection_name)
        )
    else:
        base = client.collection_group(collection_name)

    query = base.where(field_name, "==", field_value).limit(limit)
    results: list[Any] = []
    for doc in query.stream():
        results.append(doc)
        if len(results) >= limit:
            break
    return results


def _lookup_order_docs(
    client,
    *,
    order_id: str,
    outlet_id: str,
    limit: int,
) -> list[tuple[str, Any]]:
    found: list[tuple[str, Any]] = []
    seen_ids: set[tuple[str, str]] = set()

    def _add(col: str, doc: Any) -> None:
        doc_id = str(getattr(doc, "id", "") or "")
        ref = getattr(doc, "reference", None)
        key = (col, str(getattr(ref, "path", "") or doc_id))
        if key not in seen_ids:
            seen_ids.add(key)
            found.append((col, doc))

    if outlet_id:
        outlet_ref = client.collection("outlets").document(outlet_id)
        for col in ("transactions", "transaction_queue"):
            snap = outlet_ref.collection(col).document(order_id).get()
            if getattr(snap, "exists", False):
                _add(col, snap)

    if not found:
        for doc in _query_collection(
            client,
            collection_name="transactions",
            outlet_id=outlet_id,
            field_name="localOrderID",
            field_value=order_id,
            limit=limit,
        ):
            _add("transactions", doc)
        for doc in _query_collection(
            client,
            collection_name="transaction_queue",
            outlet_id=outlet_id,
            field_name="orderUuid",
            field_value=order_id,
            limit=limit,
        ):
            _add("transaction_queue", doc)

    return found[:limit]


def fetch_firebase_sync_logs(
    mode: str = "all",
    outlet_id: str = "",
    order_id: str = "",
    limit: int = 25,
    project_id: str = "",
    database: str = "(default)",
    redacted_columns: list[str] | None = None,
    client=None,
) -> str:
    """Query Firestore POS dead-letters and transaction_queue entries (read-only)."""
    clean_mode = (mode or "all").strip().lower()
    if clean_mode not in ALLOWED_MODES:
        return json.dumps(
            {
                "ok": False,
                "error": (
                    f"invalid mode: {mode!r} "
                    f"(allowed: {', '.join(sorted(ALLOWED_MODES))})"
                ),
            }
        )

    clean_outlet = (outlet_id or "").strip()
    if clean_outlet and not _SAFE_OUTLET_RE.match(clean_outlet):
        return json.dumps(
            {"ok": False, "error": f"invalid outlet_id: {clean_outlet!r}"}
        )

    clean_order = (order_id or "").strip()
    if clean_order and not _SAFE_ORDER_RE.match(clean_order):
        return json.dumps(
            {"ok": False, "error": f"invalid order_id: {clean_order!r}"}
        )

    if clean_mode == "order" and not clean_order:
        return json.dumps(
            {"ok": False, "error": "order_id is required when mode='order'"}
        )

    # Auto-switch to order lookup if order_id was provided with default mode.
    if clean_order and clean_mode == "all":
        clean_mode = "order"

    clamped_limit = min(max(1, int(limit)), 50)
    db_name = (database or "(default)").strip() or "(default)"

    if client is None:
        try:
            client = get_firestore_client(project_id=project_id or None, database=db_name)
        except FirestoreUnavailableError as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "project_id": project_id,
                    "database": db_name,
                }
            )

    redacted_list = redacted_columns if redacted_columns is not None else list(_DEFAULT_REDACTED)
    normalized_redacted = {_normalize_key(c) for c in redacted_list if _normalize_key(c)}

    try:
        entries: list[dict] = []
        counts: dict[str, int] = {}

        if clean_mode == "order":
            docs = _lookup_order_docs(
                client,
                order_id=clean_order,
                outlet_id=clean_outlet,
                limit=clamped_limit,
            )
            for col, doc in docs:
                entries.append(
                    _format_doc(
                        doc,
                        source_collection=col,
                        normalized_redacted=normalized_redacted,
                    )
                )
            counts["matched"] = len(entries)

        elif clean_mode == "dead_letters":
            docs = _query_collection(
                client,
                collection_name="transactions",
                outlet_id=clean_outlet,
                field_name="isDeadLetter",
                field_value=True,
                limit=clamped_limit,
            )
            entries = [
                _format_doc(
                    doc,
                    source_collection="transactions",
                    normalized_redacted=normalized_redacted,
                )
                for doc in docs
            ]
            counts["dead_letters"] = len(entries)

        elif clean_mode == "unsynced":
            docs = _query_collection(
                client,
                collection_name="transactions",
                outlet_id=clean_outlet,
                field_name="isSynced",
                field_value=False,
                limit=clamped_limit,
            )
            entries = [
                _format_doc(
                    doc,
                    source_collection="transactions",
                    normalized_redacted=normalized_redacted,
                )
                for doc in docs
            ]
            counts["unsynced_transactions"] = len(entries)

        elif clean_mode == "transaction_queue":
            docs = _query_collection(
                client,
                collection_name="transaction_queue",
                outlet_id=clean_outlet,
                field_name="isSynced",
                field_value=False,
                limit=clamped_limit,
            )
            entries = [
                _format_doc(
                    doc,
                    source_collection="transaction_queue",
                    normalized_redacted=normalized_redacted,
                )
                for doc in docs
            ]
            counts["transaction_queue"] = len(entries)

        else:  # "all" -> dead_letters + unsynced transaction_queue
            dl_docs = _query_collection(
                client,
                collection_name="transactions",
                outlet_id=clean_outlet,
                field_name="isDeadLetter",
                field_value=True,
                limit=clamped_limit,
            )
            q_docs = _query_collection(
                client,
                collection_name="transaction_queue",
                outlet_id=clean_outlet,
                field_name="isSynced",
                field_value=False,
                limit=clamped_limit,
            )
            dl_entries = [
                _format_doc(
                    doc,
                    source_collection="transactions",
                    normalized_redacted=normalized_redacted,
                )
                for doc in dl_docs
            ]
            q_entries = [
                _format_doc(
                    doc,
                    source_collection="transaction_queue",
                    normalized_redacted=normalized_redacted,
                )
                for doc in q_docs
            ]
            counts["dead_letters"] = len(dl_entries)
            counts["transaction_queue"] = len(q_entries)
            entries = (dl_entries + q_entries)[:clamped_limit]

    except Exception as exc:  # noqa: BLE001
        return json.dumps(
            {
                "ok": False,
                "error": f"Firestore sync query failed: {exc}",
                "mode": clean_mode,
                "project_id": project_id,
                "database": db_name,
            }
        )

    return json.dumps(
        {
            "ok": True,
            "mode": clean_mode,
            "project_id": project_id,
            "database": db_name,
            "outlet_id": clean_outlet or None,
            "order_id": clean_order or None,
            "count": len(entries),
            "counts": counts,
            "entries": entries,
        },
        ensure_ascii=False,
    )


class FirebaseSyncToolInput(BaseModel):
    mode: str = Field(
        default="all",
        description=(
            "Query mode: 'all' (dead letters + unsynced transaction_queue), "
            "'dead_letters' (isDeadLetter==true), 'unsynced' (transactions with isSynced==false), "
            "'transaction_queue' (fallback queue with isSynced==false), or 'order' (lookup by order_id)."
        ),
    )
    outlet_id: str = Field(
        default="",
        description="Optional outlet ID to scope the query to outlets/{outlet_id}/...",
    )
    order_id: str = Field(
        default="",
        description="Optional POS order UUID / localOrderID to inspect sync status & error.",
    )
    limit: int = Field(
        default=25,
        description="Maximum documents to return (1 to 50).",
    )


class _FallbackFirebaseSyncTool:
    name: str = "firebase_sync_tool"
    description: str = (
        "Inspect Firebase Firestore POS sync status, dead-letter transactions "
        "(outlets/{outletId}/transactions), and failed fallback queue entries "
        "(outlets/{outletId}/transaction_queue) in strictly read-only mode."
    )
    args_schema: type[BaseModel] = FirebaseSyncToolInput

    def __init__(self, settings, client=None):
        self._settings = settings
        self._client = client

    def _run(
        self,
        mode: str = "all",
        outlet_id: str = "",
        order_id: str = "",
        limit: int | None = None,
    ) -> str:
        project_id = resolve_firebase_project_id(self._settings)
        database = getattr(self._settings, "firebase_firestore_database", "(default)")
        default_limit = getattr(self._settings, "firebase_sync_max_entries", 25)
        redacted = getattr(self._settings, "redacted_columns", None)
        return fetch_firebase_sync_logs(
            mode=mode,
            outlet_id=outlet_id,
            order_id=order_id,
            limit=limit if limit is not None else default_limit,
            project_id=project_id,
            database=database,
            redacted_columns=redacted,
            client=self._client,
        )

    def run(self, **kwargs) -> str:
        return self._run(**kwargs)


def build_firebase_sync_tool(settings, client=None):
    """Build a CrewAI-compatible ``firebase_sync_tool`` instance."""
    try:
        from crewai.tools import BaseTool as CrewBaseTool
    except ImportError:
        return _FallbackFirebaseSyncTool(settings, client=client)

    class CrewFirebaseSyncTool(CrewBaseTool):
        name: str = "firebase_sync_tool"
        description: str = _FallbackFirebaseSyncTool.description
        args_schema: type[BaseModel] = FirebaseSyncToolInput

        def _run(
            self,
            mode: str = "all",
            outlet_id: str = "",
            order_id: str = "",
            limit: int | None = None,
        ) -> str:
            return _FallbackFirebaseSyncTool(settings, client=client)._run(
                mode=mode,
                outlet_id=outlet_id,
                order_id=order_id,
                limit=limit,
            )

    return CrewFirebaseSyncTool()
