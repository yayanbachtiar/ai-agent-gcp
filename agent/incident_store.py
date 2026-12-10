"""Persistent Error Alert & Incident RCA Summary Store (Firestore + Redis + JSONL + Slack history).

Solves the ephemeral-disk problem on Cloud Run (``--min-instances=0``) so the
assistant and CrewAI can always recall, group, and summarize previously sent
error alerts and RCA reports across restarts:

- **Firestore** (collection ``incident_summaries``): durable primary store when
  ``AUDIT_BACKEND=firestore`` or ``APPROVALS_BACKEND=firestore``.
- **Redis** (optional): fast recent-incident cache & fingerprint index.
- **Local JSONL** (``<audit_dir>/incidents.jsonl``): always written as a local
  durable fallback (and used directly by offline unit tests).
- **Slack channel history** (optional read-only ``conversations.history``):
  fallback reader that extracts previously posted error alert / RCA cards from
  Slack channels (e.g. alerts sent before this store was deployed).
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from .firestore_store import FirestoreUnavailableError, get_firestore_client
from .redis_store import RedisUnavailableError, get_redis_client

INCIDENTS_COLLECTION = "incident_summaries"
_REDIS_RETENTION_SECONDS = 7 * 86400
_SLACK_ALERT_HEADER_RE = re.compile(
    r"(?:ERROR|CRITICAL|FATAL|ALERT|EMERGENCY|PANIC)\s+Detected\s+[—\-–]\s+([^\n]+)",
    re.I,
)
_SLACK_RCA_HEADER_RE = re.compile(
    r"(?:Ops Advisory Report|Root Cause|RCA|\[(?:LOW|MEDIUM|HIGH|CRITICAL)\])",
    re.I,
)


_RCA_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "failed", "error",
    "err", "http", "status", "code", "request", "response", "internal",
    "server", "service", "production", "prod", "staging", "info", "warn",
    "warning", "critical", "fatal", "detected", "pada", "untuk", "dengan",
    "yang", "dari", "dan", "atau", "tidak", "gagal",
})
_RCA_TOKEN_RE = re.compile(r"[a-z][a-z0-9_]{2,}")


def _normalize_error_core(text: str) -> str:
    s = (text or "").lower().strip()
    s = re.sub(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", "", s)
    s = re.sub(r"\b0x[0-9a-f]+\b|\b[0-9a-f]{16,}\b", "", s)
    s = re.sub(r"\b\d{4}-\d{2}-\d{2}[t ]\d{2}:\d{2}:\d{2}[^\s]*", "", s)
    s = re.sub(r"\b\d+\b", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _rca_signature_tokens(text: str) -> set[str]:
    core = _normalize_error_core(text)
    return {t for t in _RCA_TOKEN_RE.findall(core) if t not in _RCA_STOPWORDS}


def _now_dt(now: datetime | None = None) -> datetime:
    return now if now is not None else datetime.now(timezone.utc)


def _iso(dt: datetime | None = None) -> str:
    return _now_dt(dt).isoformat()


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _clip(text: str | None, limit: int = 800) -> str:
    clean = (text or "").strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3] + "..."


def _default_jsonl_path(settings) -> str:
    audit_path = getattr(settings, "audit_log_path", "data/audit.log") or "data/audit.log"
    audit_dir = os.path.dirname(os.path.abspath(audit_path)) or "."
    return os.path.join(audit_dir, "incidents.jsonl")


def resolve_time_window(
    *,
    hours: int | None = None,
    period: str = "",
    tz_name: str = "Asia/Jakarta",
    now: datetime | None = None,
) -> tuple[datetime, datetime, str]:
    """Compute ``(since_utc, until_utc, label)`` for a requested recap window.

    Supports ``period`` values: ``"today"``, ``"yesterday"``, ``"week"``, or an
    explicit ``hours`` lookback (1..168). Defaults to today's start in *tz_name*
    when neither is specified.
    """
    anchor_utc = _now_dt(now).astimezone(timezone.utc)
    try:
        tz = ZoneInfo(tz_name or "Asia/Jakarta")
    except Exception:  # noqa: BLE001
        tz = timezone.utc
    local_now = anchor_utc.astimezone(tz)
    p = (period or "").strip().lower()

    if p in {"today", "hari ini", "hari_ini"}:
        start_local = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
        return (
            start_local.astimezone(timezone.utc),
            anchor_utc,
            f"Hari ini ({start_local.strftime('%Y-%m-%d')} {tz_name})",
        )
    if p in {"yesterday", "kemarin"}:
        end_local = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
        start_local = end_local - timedelta(days=1)
        return (
            start_local.astimezone(timezone.utc),
            end_local.astimezone(timezone.utc),
            f"Kemarin ({start_local.strftime('%Y-%m-%d')} {tz_name})",
        )
    if p in {"week", "7d", "minggu ini", "minggu_ini", "7 hari"}:
        since = anchor_utc - timedelta(days=7)
        return since, anchor_utc, "7 hari terakhir"

    if hours is not None:
        clamped = min(max(1, int(hours)), 168)
        return anchor_utc - timedelta(hours=clamped), anchor_utc, f"{clamped} jam terakhir"

    # Default: last 24 hours.
    return anchor_utc - timedelta(hours=24), anchor_utc, "24 jam terakhir"


class IncidentStore:
    """Multi-backend persistent store for error alerts & RCA summaries."""

    def __init__(
        self,
        *,
        jsonl_path: str = "data/incidents.jsonl",
        firestore_client=None,
        redis_client=None,
        key_prefix: str = "ops",
    ):
        self.jsonl_path = jsonl_path
        self._fs = firestore_client
        self._redis = redis_client
        self.key_prefix = (key_prefix or "ops").strip(":")

    def _fs_col(self):
        return self._fs.collection(INCIDENTS_COLLECTION) if self._fs is not None else None

    def _redis_rec_key(self, record_id: str) -> str:
        return f"{self.key_prefix}:incident:{record_id}"

    def _redis_index_key(self) -> str:
        return f"{self.key_prefix}:incidents:recent"

    def _redis_fp_key(self, fingerprint: str) -> str:
        return f"{self.key_prefix}:incident_fp:{fingerprint}"

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _write_record(self, record: dict) -> dict:
        rec_id = str(record["id"])
        # 1. Local JSONL (always written as durable local fallback)
        try:
            parent = os.path.dirname(os.path.abspath(self.jsonl_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(self.jsonl_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except Exception:  # noqa: BLE001 - never crash caller on local IO
            pass

        # 2. Firestore (durable across Cloud Run scale-to-zero)
        col = self._fs_col()
        if col is not None:
            try:
                col.document(rec_id).set(dict(record), merge=True)
            except Exception:  # noqa: BLE001
                pass

        # 3. Redis (fast recent lookup + fingerprint pointer)
        if self._redis is not None:
            try:
                self._redis.set(
                    self._redis_rec_key(rec_id),
                    json.dumps(record, ensure_ascii=False, default=str),
                    ex=_REDIS_RETENTION_SECONDS,
                )
                if hasattr(self._redis, "zadd"):
                    dt = _parse_iso(record.get("last_seen") or record.get("first_seen")) or _now_dt()
                    self._redis.zadd(self._redis_index_key(), {rec_id: dt.timestamp()})
                    self._redis.expire(self._redis_index_key(), _REDIS_RETENTION_SECONDS)
                fp = str(record.get("fingerprint") or "").strip()
                if fp:
                    self._redis.set(
                        self._redis_fp_key(fp),
                        rec_id,
                        ex=_REDIS_RETENTION_SECONDS,
                    )
            except Exception:  # noqa: BLE001
                pass

        return record

    def get(self, record_id: str) -> dict | None:
        rec_id = (record_id or "").strip()
        if not rec_id:
            return None

        if self._redis is not None:
            try:
                raw = self._redis.get(self._redis_rec_key(rec_id))
                if raw:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        return parsed
            except Exception:  # noqa: BLE001
                pass

        col = self._fs_col()
        if col is not None:
            try:
                snap = col.document(rec_id).get()
                if snap.exists:
                    data = snap.to_dict()
                    if isinstance(data, dict):
                        data.setdefault("id", rec_id)
                        return data
            except Exception:  # noqa: BLE001
                pass

        # Fallback: scan local JSONL (last matching line wins).
        records = self._read_jsonl_map()
        return records.get(rec_id)

    def _read_jsonl_map(self) -> dict[str, dict]:
        if not self.jsonl_path or not os.path.exists(self.jsonl_path):
            return {}
        by_id: dict[str, dict] = {}
        try:
            with open(self.jsonl_path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(item, dict) and item.get("id"):
                        existing = by_id.get(item["id"])
                        if existing is not None:
                            merged = {**existing, **{k: v for k, v in item.items() if v not in (None, "")}}
                            merged["occurrence_count"] = max(
                                int(existing.get("occurrence_count") or 1),
                                int(item.get("occurrence_count") or 1),
                            )
                            by_id[item["id"]] = merged
                        else:
                            by_id[item["id"]] = item
        except Exception:  # noqa: BLE001
            return {}
        return by_id

    # ------------------------------------------------------------------
    # Write API (called from webhooks.py and worker.py)
    # ------------------------------------------------------------------

    def record_alert(
        self,
        event,
        *,
        job_id: str,
        fingerprint: str,
        channel_id: str,
        thread_ts: str = "",
        rca_status: str = "pending",
        now: datetime | None = None,
    ) -> dict:
        """Persist a normalized ``LogAlertEvent`` when accepted by ``/webhooks/logs``."""
        ts = _iso(now)
        existing = self.get(job_id) or {}
        level = str(getattr(event, "level", "ERROR") or "ERROR").upper()
        default_sev = (
            "critical"
            if level in ("CRITICAL", "FATAL", "EMERGENCY", "PANIC")
            else "high"
            if (getattr(event, "status_code", None) or 0) >= 500
            else "medium"
        )
        record = {
            **existing,
            "id": job_id,
            "job_id": job_id,
            "fingerprint": fingerprint or existing.get("fingerprint", ""),
            "service": str(getattr(event, "service", "") or existing.get("service", "unknown-service")),
            "level": level,
            "severity": existing.get("severity") or default_sev,
            "environment": str(getattr(event, "environment", "production") or "production"),
            "endpoint": _clip(getattr(event, "endpoint", ""), 200),
            "status_code": getattr(event, "status_code", None),
            "order_id": getattr(event, "order_id", None) or existing.get("order_id"),
            "trace_id": _clip(getattr(event, "trace_id", ""), 80),
            "message": _clip(getattr(event, "message", ""), 1000),
            "error": _clip(getattr(event, "error", ""), 600),
            "source": str(getattr(event, "source", "webhook") or "webhook"),
            "channel_id": channel_id or existing.get("channel_id", ""),
            "thread_ts": thread_ts or existing.get("thread_ts", ""),
            "occurrence_count": int(existing.get("occurrence_count") or 1),
            "first_seen": existing.get("first_seen") or str(getattr(event, "timestamp", "") or ts),
            "last_seen": ts,
            "rca_status": existing.get("rca_status") if existing.get("rca_status") == "completed" else rca_status,
            "summary_and_impact": existing.get("summary_and_impact", ""),
            "suspected_root_cause": existing.get("suspected_root_cause", ""),
            "recommended_fix": existing.get("recommended_fix", ""),
            "total_tokens": int(existing.get("total_tokens") or 0),
            "cost_usd": float(existing.get("cost_usd") or 0.0),
        }
        return self._write_record(record)

    def record_duplicate_hit(
        self,
        fingerprint: str,
        *,
        now: datetime | None = None,
    ) -> dict | None:
        """Increment ``occurrence_count`` on the most recent incident matching *fingerprint*."""
        fp = (fingerprint or "").strip()
        if not fp:
            return None

        target: dict | None = None
        if self._redis is not None:
            try:
                rec_id = self._redis.get(self._redis_fp_key(fp))
                if rec_id:
                    target = self.get(rec_id)
            except Exception:  # noqa: BLE001
                target = None

        if target is None:
            matches = self.query_incidents(hours=24, fingerprint=fp, limit=1, now=now)
            if matches:
                target = matches[0]

        if target is None:
            return None

        target["occurrence_count"] = int(target.get("occurrence_count") or 1) + 1
        target["last_seen"] = _iso(now)
        return self._write_record(target)

    def find_matching_rca(
        self,
        event,
        *,
        fingerprint: str = "",
        lookback_hours: int = 24,
        now: datetime | None = None,
    ) -> dict | None:
        """Find a recent completed RCA matching the same error or affected root cause.

        Matching order:
        1. Exact ``fingerprint`` match with ``rca_status == "completed"``.
        2. Same ``service`` with identical normalized ``error`` detail (len >= 12)
           or high token overlap (>= 0.55 Jaccard, >= 3 shared tokens) against a
           completed incident's error/message signature.
        """
        fp = (fingerprint or "").strip()
        service = str(getattr(event, "service", "") or "").strip()

        def _has_completed_rca(rec: dict | None) -> bool:
            return (
                isinstance(rec, dict)
                and rec.get("rca_status") == "completed"
                and bool(str(rec.get("suspected_root_cause") or "").strip())
            )

        # 1. Fast path: exact fingerprint in Redis
        if fp and self._redis is not None:
            try:
                rec_id = self._redis.get(self._redis_fp_key(fp))
                if rec_id:
                    cand = self.get(rec_id)
                    if _has_completed_rca(cand):
                        return cand
            except Exception:  # noqa: BLE001
                pass

        # 2. Query recent incidents for this service (or exact fingerprint)
        candidates = self.query_incidents(
            hours=max(1, int(lookback_hours)),
            service=service or None,
            limit=50,
            now=now,
        )
        completed = [c for c in candidates if _has_completed_rca(c)]
        if not completed:
            return None

        if fp:
            for rec in completed:
                if rec.get("fingerprint") == fp:
                    return rec

        ev_err_core = _normalize_error_core(str(getattr(event, "error", "") or ""))
        ev_tokens = _rca_signature_tokens(
            f"{getattr(event, 'error', '')} {getattr(event, 'message', '')}"
        )

        best_rec: dict | None = None
        best_score = 0.0
        for rec in completed:
            rec_err_core = _normalize_error_core(str(rec.get("error") or ""))
            if ev_err_core and len(ev_err_core) >= 12 and ev_err_core == rec_err_core:
                return rec
            if not ev_tokens:
                continue
            rec_tokens = _rca_signature_tokens(
                f"{rec.get('error', '')} {rec.get('message', '')}"
            )
            if not rec_tokens:
                continue
            shared = ev_tokens & rec_tokens
            if len(shared) < 3:
                continue
            union = ev_tokens | rec_tokens
            score = len(shared) / len(union) if union else 0.0
            if score >= 0.55 and score > best_score:
                best_score = score
                best_rec = rec

        return best_rec

    def record_rca_result(
        self,
        job_id: str,
        report,
        *,
        service: str = "",
        channel_id: str = "",
        thread_ts: str = "",
        user_query: str = "",
        source: str = "crew_ops",
        now: datetime | None = None,
    ) -> dict:
        """Attach completed RCA / OpsAdvisoryReport details to an incident record."""
        data = report.to_dict() if hasattr(report, "to_dict") else dict(report or {})
        existing = self.get(job_id) or {}
        ts = _iso(now)
        record = {
            **existing,
            "id": job_id,
            "job_id": job_id,
            "fingerprint": existing.get("fingerprint", ""),
            "service": existing.get("service") or service or "general",
            "level": existing.get("level") or str(data.get("severity", "medium")).upper(),
            "severity": str(data.get("severity") or existing.get("severity") or "medium").lower(),
            "environment": existing.get("environment") or "production",
            "endpoint": existing.get("endpoint", ""),
            "status_code": existing.get("status_code"),
            "order_id": existing.get("order_id"),
            "trace_id": existing.get("trace_id", ""),
            "message": existing.get("message") or _clip(user_query, 500),
            "error": existing.get("error", ""),
            "source": existing.get("source") or source,
            "channel_id": channel_id or existing.get("channel_id", ""),
            "thread_ts": thread_ts or existing.get("thread_ts", ""),
            "occurrence_count": int(existing.get("occurrence_count") or 1),
            "first_seen": existing.get("first_seen") or ts,
            "last_seen": ts,
            "rca_status": "completed",
            "summary_and_impact": _clip(data.get("summary_and_impact", ""), 1000),
            "suspected_root_cause": _clip(data.get("suspected_root_cause", ""), 800),
            "recommended_fix": _clip(data.get("recommended_fix", ""), 800),
            "total_tokens": int(data.get("total_tokens") or existing.get("total_tokens") or 0),
            "cost_usd": float(data.get("cost_usd") or existing.get("cost_usd") or 0.0),
        }
        return self._write_record(record)

    # ------------------------------------------------------------------
    # Query & Aggregation API
    # ------------------------------------------------------------------

    def query_incidents(
        self,
        *,
        hours: int | None = 24,
        since: datetime | None = None,
        until: datetime | None = None,
        service: str = "",
        severity: str = "",
        fingerprint: str = "",
        limit: int = 50,
        now: datetime | None = None,
    ) -> list[dict]:
        """Return incident records matching the time window and filters (newest first)."""
        anchor = _now_dt(now)
        if since is None:
            clamped = min(max(1, int(hours if hours is not None else 24)), 168)
            since = anchor - timedelta(hours=clamped)
        if until is None:
            until = anchor

        merged: dict[str, dict] = {}

        # 1. Local JSONL
        for rec_id, item in self._read_jsonl_map().items():
            merged[rec_id] = item

        # 2. Redis recent index
        if self._redis is not None and hasattr(self._redis, "zrangebyscore"):
            try:
                ids = self._redis.zrangebyscore(
                    self._redis_index_key(), since.timestamp(), until.timestamp() + 60
                )
                for rec_id in ids or []:
                    raw = self._redis.get(self._redis_rec_key(str(rec_id)))
                    if raw:
                        item = json.loads(raw)
                        if isinstance(item, dict) and item.get("id"):
                            merged[str(item["id"])] = item
            except Exception:  # noqa: BLE001
                pass

        # 3. Firestore (authoritative durable store on Cloud Run)
        col = self._fs_col()
        if col is not None:
            try:
                since_iso = since.astimezone(timezone.utc).isoformat()
                query = col.where("last_seen", ">=", since_iso)
                for doc in query.stream():
                    data = doc.to_dict()
                    if isinstance(data, dict):
                        data.setdefault("id", doc.id)
                        merged[str(data["id"])] = data
            except Exception:  # noqa: BLE001
                pass

        svc_filter = (service or "").strip().lower()
        sev_filter = (severity or "").strip().lower()
        fp_filter = (fingerprint or "").strip()

        results: list[dict] = []
        for item in merged.values():
            dt = _parse_iso(item.get("last_seen")) or _parse_iso(item.get("first_seen"))
            if dt is None:
                continue
            if dt < since or dt > until + timedelta(seconds=5):
                continue
            if svc_filter and svc_filter not in str(item.get("service", "")).lower():
                continue
            if sev_filter and str(item.get("severity", "")).lower() != sev_filter:
                continue
            if fp_filter and str(item.get("fingerprint", "")) != fp_filter:
                continue
            results.append(item)

        results.sort(
            key=lambda r: _parse_iso(r.get("last_seen"))
            or _parse_iso(r.get("first_seen"))
            or datetime.min.replace(tzinfo=timezone.utc),
            reverse=True,
        )
        return results[: max(1, int(limit))]


def fetch_slack_error_summaries(
    settings,
    *,
    since: datetime,
    until: datetime,
    channel_ids: list[str] | None = None,
    slack_client=None,
    limit: int = 100,
) -> dict:
    """Read-only Slack ``conversations.history`` scan for posted error alerts & RCAs.

    Gracefully returns ``{"ok": False, "items": [], "note": ...}`` when no Slack
    token is configured or the bot lacks ``channels:history`` / ``groups:history``.
    """
    client = slack_client
    if client is None:
        token = getattr(settings, "slack_bot_token", "") or ""
        if not token:
            return {"ok": False, "items": [], "note": "SLACK_BOT_TOKEN not configured"}
        try:
            from slack_sdk import WebClient

            client = WebClient(token=token)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "items": [], "note": f"slack_sdk unavailable: {exc}"}

    targets: list[str] = []
    for cid in channel_ids or [
        getattr(settings, "incident_channel_id", ""),
        getattr(settings, "client_channel_id", ""),
    ]:
        clean = str(cid or "").strip()
        if clean and clean not in targets:
            targets.append(clean)

    if not targets:
        return {"ok": False, "items": [], "note": "no Slack channel configured"}

    items: list[dict] = []
    errors: list[str] = []
    oldest = str(since.timestamp())
    latest = str(until.timestamp())

    for cid in targets:
        try:
            resp = client.conversations_history(
                channel=cid,
                oldest=oldest,
                latest=latest,
                limit=min(max(1, int(limit)), 200),
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{cid}: {exc}")
            continue

        messages = (resp.get("messages") or []) if isinstance(resp, dict) else []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            # Only consider bot-posted alert / RCA cards.
            if not (msg.get("bot_id") or msg.get("subtype") == "bot_message"):
                continue
            text = _extract_slack_message_text(msg)
            if not text:
                continue
            header_match = _SLACK_ALERT_HEADER_RE.search(text)
            rca_match = _SLACK_RCA_HEADER_RE.search(text)
            if not header_match and not rca_match:
                continue

            ts_val = str(msg.get("ts") or "")
            try:
                msg_dt = datetime.fromtimestamp(float(ts_val), tz=timezone.utc).isoformat()
            except (ValueError, TypeError):
                msg_dt = ""

            service = header_match.group(1).strip() if header_match else "slack-alert"
            level = "CRITICAL" if re.search(r"\b(CRITICAL|FATAL|PANIC)\b", text, re.I) else "ERROR"
            items.append(
                {
                    "id": f"slack:{cid}:{ts_val}",
                    "service": service[:80],
                    "level": level,
                    "severity": "critical" if level == "CRITICAL" else "high",
                    "channel_id": cid,
                    "thread_ts": str(msg.get("thread_ts") or ts_val),
                    "last_seen": msg_dt,
                    "message": _clip(text, 600),
                    "source": "slack_history",
                    "occurrence_count": 1,
                }
            )

    return {
        "ok": len(errors) < len(targets),
        "items": items,
        "errors": errors,
    }


def _extract_slack_message_text(msg: dict) -> str:
    parts: list[str] = []
    if msg.get("text"):
        parts.append(str(msg["text"]))
    for block in msg.get("blocks") or []:
        if not isinstance(block, dict):
            continue
        text_obj = block.get("text")
        if isinstance(text_obj, dict) and text_obj.get("text"):
            parts.append(str(text_obj["text"]))
        for field in block.get("fields") or []:
            if isinstance(field, dict) and field.get("text"):
                parts.append(str(field["text"]))
    return "\n".join(parts).strip()


def summarize_incidents(
    records: list[dict],
    *,
    period_label: str = "",
    slack_items: list[dict] | None = None,
) -> dict:
    """Aggregate incident records (plus optional Slack fallback items) into a structured summary."""
    seen_threads = {
        (str(r.get("channel_id") or ""), str(r.get("thread_ts") or ""))
        for r in records
        if r.get("thread_ts")
    }
    combined = list(records)
    slack_added = 0
    for item in slack_items or []:
        key = (str(item.get("channel_id") or ""), str(item.get("thread_ts") or ""))
        if item.get("thread_ts") and key in seen_threads:
            continue
        combined.append(item)
        slack_added += 1

    by_service: Counter[str] = Counter()
    by_severity: Counter[str] = Counter()
    total_occurrences = 0

    for item in combined:
        svc = str(item.get("service") or "unknown-service")
        sev = str(item.get("severity") or "medium").lower()
        count = max(1, int(item.get("occurrence_count") or 1))
        by_service[svc] += count
        by_severity[sev] += 1
        total_occurrences += count

    compact_items = [
        {
            "job_id": r.get("job_id") or r.get("id"),
            "service": r.get("service"),
            "severity": r.get("severity"),
            "level": r.get("level"),
            "endpoint": r.get("endpoint") or "",
            "status_code": r.get("status_code"),
            "occurrence_count": int(r.get("occurrence_count") or 1),
            "first_seen": r.get("first_seen") or r.get("last_seen"),
            "last_seen": r.get("last_seen"),
            "message": _clip(r.get("message") or "", 300),
            "error": _clip(r.get("error") or "", 200),
            "rca_status": r.get("rca_status") or "unknown",
            "summary_and_impact": _clip(r.get("summary_and_impact") or "", 350),
            "suspected_root_cause": _clip(r.get("suspected_root_cause") or "", 300),
            "recommended_fix": _clip(r.get("recommended_fix") or "", 300),
            "source": r.get("source") or "store",
            "channel_id": r.get("channel_id") or "",
            "thread_ts": r.get("thread_ts") or "",
        }
        for r in combined[:30]
    ]

    return {
        "period": period_label,
        "unique_incidents": len(combined),
        "total_occurrences": total_occurrences,
        "from_store": len(records),
        "from_slack_history": slack_added,
        "by_service": dict(by_service.most_common()),
        "by_severity": dict(by_severity),
        "incidents": compact_items,
    }


def make_incident_store(
    settings,
    *,
    firestore_client=None,
    redis_client=None,
) -> IncidentStore:
    """Build an :class:`IncidentStore` wired to Firestore/Redis when configured."""
    fs_client = firestore_client
    if fs_client is None and (
        getattr(settings, "audit_backend", "file") == "firestore"
        or getattr(settings, "approvals_backend", "sqlite") == "firestore"
    ):
        try:
            fs_client = get_firestore_client(
                project_id=getattr(settings, "gcp_project_id", "") or None,
                database=getattr(settings, "firestore_database", None) or None,
            )
        except FirestoreUnavailableError:
            fs_client = None

    r_client = redis_client
    if r_client is None and getattr(settings, "redis_url", ""):
        try:
            r_client = get_redis_client(settings.redis_url)
        except RedisUnavailableError:
            r_client = None

    return IncidentStore(
        jsonl_path=_default_jsonl_path(settings),
        firestore_client=fs_client,
        redis_client=r_client,
    )
