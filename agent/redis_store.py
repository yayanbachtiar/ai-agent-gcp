"""Redis-backed state, investigation session memory, and approval store.

Three cohesive components share one Redis client (lazy-imported so local dev
and offline unit tests never fail when ``redis`` is absent):

1. :class:`RedisStateStore`:
   - Idempotent webhook event deduplication (``claim_event`` via ``SET NX EX``).
   - Background job status tracking (``set_job_status`` / ``get_job_status``).
2. :class:`RedisSessionStore`:
   - Multi-turn investigation continuity across Slack threads (``thread_ts``)
     and Telegram reply chains (``reply_to_message_id`` / private chat).
   - Persists prior log summaries, DB/fraud findings, 4-part advisory reports,
     and follow-up inputs with a configurable TTL (default 24 hours).
3. :class:`RedisApprovalStore`:
   - Same interface as :class:`agent.approvals.ApprovalStore`
     (``propose`` / ``get`` / ``list_pending`` / ``approve`` / ``deny`` /
     ``mark_executed``) with Redis TTL for durable HITL approvals.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

try:  # redis is optional for offline unit tests.
    import redis as _redis
except ImportError:  # pragma: no cover - exercised when redis package absent
    _redis = None


class RedisUnavailableError(RuntimeError):
    """Raised when Redis cannot be used (missing package, URL, or unreachable)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_redis_client(redis_url: str):
    """Build a Redis client from *redis_url*, or raise RedisUnavailableError."""
    if _redis is None:
        raise RedisUnavailableError(
            "redis package is not installed — run `pip install -r requirements.txt`"
        )
    url = (redis_url or "").strip()
    if not url:
        raise RedisUnavailableError("REDIS_URL is not configured")
    try:
        return _redis.Redis.from_url(
            url,
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5,
        )
    except Exception as exc:  # noqa: BLE001 - surface clearly
        raise RedisUnavailableError(f"could not create Redis client: {exc}") from exc


def _resolve_client(client, redis_url: str):
    return client if client is not None else get_redis_client(redis_url)


# ---------------------------------------------------------------------------
# Deduplication & Job Status Store
# ---------------------------------------------------------------------------


class RedisStateStore:
    """Atomic event deduplication and background job status store in Redis."""

    def __init__(self, client=None, redis_url: str = "", key_prefix: str = "ops"):
        self._client = _resolve_client(client, redis_url)
        self.key_prefix = (key_prefix or "ops").strip(":")

    def _dedup_key(self, event_id: str) -> str:
        return f"{self.key_prefix}:dedup:{event_id}"

    def _job_key(self, job_id: str) -> str:
        return f"{self.key_prefix}:job:{job_id}"

    def _log_thread_key(self, group_key: str) -> str:
        return f"{self.key_prefix}:log_thread:{group_key}"

    def _participating_key(self, platform: str, channel_id: str, thread_ts: str) -> str:
        return f"{self.key_prefix}:participating:{platform}:{channel_id}:{thread_ts}"

    def mark_thread_participating(
        self,
        platform: str,
        channel_id: str,
        thread_ts: str,
        ttl_seconds: int = 86400,
    ) -> None:
        """Record that the bot has participated in a thread (survives Cloud Run scale-to-zero)."""
        if not thread_ts or thread_ts == "no-ts":
            return
        self._client.set(
            self._participating_key(platform, channel_id, thread_ts),
            "1",
            ex=max(60, int(ttl_seconds)),
        )

    def is_thread_participating(
        self, platform: str, channel_id: str, thread_ts: str
    ) -> bool:
        """Return True if the bot previously participated in this thread."""
        if not thread_ts or thread_ts == "no-ts":
            return False
        return bool(
            self._client.get(self._participating_key(platform, channel_id, thread_ts))
        )

    def set_log_thread(
        self,
        group_key: str,
        *,
        channel_id: str,
        thread_ts: str,
        job_id: str = "",
        fingerprint: str = "",
        ttl_seconds: int = 1800,
    ) -> dict:
        """Bind a log group key (trace_id or fingerprint) to a Slack parent thread."""
        record = {
            "channel_id": channel_id,
            "thread_ts": thread_ts,
            "job_id": job_id,
            "fingerprint": fingerprint,
            "updated_at": _now(),
        }
        clean = (group_key or "").strip()
        if clean and thread_ts:
            self._client.set(
                self._log_thread_key(clean),
                json.dumps(record, ensure_ascii=False),
                ex=max(30, int(ttl_seconds)),
            )
        return record

    def get_log_thread(self, group_key: str) -> dict | None:
        """Return the active Slack thread binding for *group_key*, or None."""
        clean = (group_key or "").strip()
        if not clean:
            return None
        raw = self._client.get(self._log_thread_key(clean))
        if not raw:
            return None
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) and data.get("thread_ts") else None
        except json.JSONDecodeError:
            return None

    def claim_event(self, event_id: str, ttl_seconds: int = 3600) -> bool:
        """Atomically claim *event_id* so webhook retries are deduplicated.

        Returns True on the first observation, False on duplicate/retry.
        An empty *event_id* is treated as unclaimed (returns True).
        """
        clean = (event_id or "").strip()
        if not clean:
            return True
        ttl = max(1, int(ttl_seconds))
        claimed = self._client.set(self._dedup_key(clean), "1", nx=True, ex=ttl)
        return bool(claimed)

    def set_job_status(
        self,
        job_id: str,
        status: str,
        meta: dict | None = None,
        ttl_seconds: int = 86400,
    ) -> dict:
        """Store job status JSON with a TTL."""
        record = {
            "job_id": job_id,
            "status": status,
            "updated_at": _now(),
            **(meta or {}),
        }
        self._client.set(
            self._job_key(job_id),
            json.dumps(record, ensure_ascii=False),
            ex=max(1, int(ttl_seconds)),
        )
        return record

    def get_job_status(self, job_id: str) -> dict | None:
        raw = self._client.get(self._job_key(job_id))
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    def ping(self) -> bool:
        """Return True when Redis responds to PING."""
        try:
            return bool(self._client.ping())
        except Exception:  # noqa: BLE001
            return False

    def check_and_increment_rate_limit(
        self,
        scope_key: str,
        max_per_window: int,
        window_seconds: int = 3600,
    ) -> tuple[bool, int]:
        """Increment a sliding-window counter in Redis and check against *max_per_window*.

        Returns ``(allowed, current_count)``. Uses ``INCR`` + ``EXPIRE`` on the
        first hit so noisy incident channels cannot trigger unbounded LLM spend.
        """
        limit = max(1, int(max_per_window))
        key = f"{self.key_prefix}:ratelimit:{scope_key}"
        count = int(self._client.incr(key))
        if count == 1:
            self._client.expire(key, max(60, int(window_seconds)))
        return count <= limit, count


# ---------------------------------------------------------------------------
# Investigation Session Store (Interactive Follow-Ups)
# ---------------------------------------------------------------------------


def make_slack_session_id(channel_id: str, thread_ts: str) -> str:
    """Canonical session ID for a Slack thread."""
    return f"slack:{channel_id}:{thread_ts}"


def make_telegram_session_id(chat_id: str, message_id: str | int) -> str:
    """Canonical session ID for a Telegram investigation chain."""
    return f"telegram:{chat_id}:{message_id}"


def format_session_context(session: dict | None, max_chars: int = 6000) -> str:
    """Render prior investigation state as structured text for CrewAI prompts."""
    if not session:
        return ""

    parts: list[str] = [
        f"Active Investigation Session: {session.get('session_id', '')} "
        f"(turn {session.get('turn_count', 0)} completed)",
    ]
    if session.get("service_hint"):
        parts.append(f"Known service: {session['service_hint']}")
    if session.get("order_id"):
        parts.append(f"Known order_id: {session['order_id']}")
    if session.get("original_query"):
        parts.append(f"Original incident report: {session['original_query']}")

    log_summaries = session.get("log_summaries") or []
    if log_summaries:
        parts.append("\nPrior GCP Log Findings:")
        for idx, item in enumerate(log_summaries[-3:], start=1):
            parts.append(f"- Turn {idx}: {item}")

    db_findings = session.get("db_findings") or []
    if db_findings:
        parts.append("\nPrior DB & Fraud Findings:")
        for idx, item in enumerate(db_findings[-3:], start=1):
            parts.append(f"- Turn {idx}: {item}")

    reports = session.get("reports") or []
    if reports:
        latest = reports[-1]
        parts.append("\nLatest Advisory Report:")
        if latest.get("summary_and_impact"):
            parts.append(f"Summary & Impact: {latest['summary_and_impact']}")
        if latest.get("suspected_root_cause"):
            parts.append(f"Suspected Root Cause: {latest['suspected_root_cause']}")
        if latest.get("recommended_fix"):
            parts.append(f"Recommended Fix: {latest['recommended_fix']}")
        if latest.get("clarifying_question"):
            parts.append(f"Last Clarifying Question: {latest['clarifying_question']}")

    history = session.get("history") or []
    if history:
        parts.append("\nRecent Conversation Turns:")
        for entry in history[-6:]:
            role = entry.get("role", "user").upper()
            text = str(entry.get("text", "")).strip()
            if text:
                parts.append(f"- {role}: {text[:500]}")

    rendered = "\n".join(parts).strip()
    if len(rendered) > max_chars:
        return rendered[: max_chars - 3] + "..."
    return rendered


class RedisSessionStore:
    """Redis-backed multi-turn investigation session store."""

    def __init__(
        self,
        client=None,
        redis_url: str = "",
        default_ttl_seconds: int = 86400,
        key_prefix: str = "ops",
        max_turns: int = 10,
    ):
        self._client = _resolve_client(client, redis_url)
        self.default_ttl_seconds = max(60, int(default_ttl_seconds))
        self.key_prefix = (key_prefix or "ops").strip(":")
        self.max_turns = max(1, int(max_turns))

    def _session_key(self, session_id: str) -> str:
        return f"{self.key_prefix}:session:{session_id}"

    def _msg_key(self, platform: str, channel_id: str, message_id: str | int) -> str:
        return f"{self.key_prefix}:msg_session:{platform}:{channel_id}:{message_id}"

    def _active_chat_key(self, platform: str, channel_id: str) -> str:
        return f"{self.key_prefix}:active_session:{platform}:{channel_id}"

    def get_session(self, session_id: str) -> dict | None:
        if not session_id:
            return None
        raw = self._client.get(self._session_key(session_id))
        if not raw:
            return None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, dict) else None

    def init_session(
        self,
        session_id: str,
        *,
        platform: str,
        channel_id: str,
        thread_ts: str,
        user_text: str,
        service_hint: str | None = None,
        order_id: str | None = None,
        ttl_seconds: int | None = None,
    ) -> dict:
        """Create an initial session at enqueue time so context survives even if a job fails."""
        existing = self.get_session(session_id)
        if existing is not None:
            return existing
        ttl = max(60, int(ttl_seconds or self.default_ttl_seconds))
        now = _now()
        session = {
            "session_id": session_id,
            "platform": platform,
            "channel_id": str(channel_id),
            "thread_ts": str(thread_ts),
            "original_query": user_text,
            "service_hint": service_hint or "",
            "order_id": order_id or "",
            "turn_count": 0,
            "created_at": now,
            "updated_at": now,
            "log_summaries": [],
            "db_findings": [],
            "reports": [],
            "history": [{"role": "user", "text": user_text, "ts": now}],
        }
        self._client.set(
            self._session_key(session_id),
            json.dumps(session, ensure_ascii=False),
            ex=ttl,
        )
        return session

    def save_turn(
        self,
        session_id: str,
        *,
        platform: str,
        channel_id: str,
        thread_ts: str,
        user_text: str,
        report: dict,
        log_summary: str = "",
        db_findings: str = "",
        service_hint: str | None = None,
        order_id: str | None = None,
        ttl_seconds: int | None = None,
    ) -> dict:
        """Create or update an investigation session with a new turn and refresh TTL."""
        ttl = max(60, int(ttl_seconds or self.default_ttl_seconds))
        now = _now()
        session = self.get_session(session_id) or {
            "session_id": session_id,
            "platform": platform,
            "channel_id": str(channel_id),
            "thread_ts": str(thread_ts),
            "original_query": user_text,
            "service_hint": service_hint or "",
            "order_id": order_id or "",
            "turn_count": 0,
            "created_at": now,
            "updated_at": now,
            "log_summaries": [],
            "db_findings": [],
            "reports": [],
            "history": [],
        }

        session["turn_count"] = int(session.get("turn_count", 0)) + 1
        session["updated_at"] = now
        if service_hint:
            session["service_hint"] = service_hint
        if order_id:
            session["order_id"] = order_id

        clean_log = (log_summary or "").strip()
        if clean_log:
            session.setdefault("log_summaries", []).append(clean_log)
            session["log_summaries"] = session["log_summaries"][-self.max_turns :]

        clean_db = (db_findings or "").strip()
        if clean_db:
            session.setdefault("db_findings", []).append(clean_db)
            session["db_findings"] = session["db_findings"][-self.max_turns :]

        compact_report = {
            "severity": report.get("severity", "medium"),
            "summary_and_impact": str(report.get("summary_and_impact", "")),
            "suspected_root_cause": str(report.get("suspected_root_cause", "")),
            "recommended_fix": str(report.get("recommended_fix", "")),
            "clarifying_question": str(report.get("clarifying_question", "")),
        }
        session.setdefault("reports", []).append(compact_report)
        session["reports"] = session["reports"][-self.max_turns :]

        history = session.setdefault("history", [])
        if not history or history[-1].get("role") != "user" or history[-1].get("text") != user_text:
            history.append({"role": "user", "text": user_text, "ts": now})
        assistant_summary = (
            f"[{compact_report['severity']}] "
            f"{compact_report['suspected_root_cause'] or compact_report['summary_and_impact']}"
        ).strip()
        history.append({"role": "assistant", "text": assistant_summary, "ts": now})
        session["history"] = history[-(self.max_turns * 2) :]

        self._client.set(
            self._session_key(session_id),
            json.dumps(session, ensure_ascii=False),
            ex=ttl,
        )
        return session

    def bind_message(
        self,
        platform: str,
        channel_id: str,
        message_id: str | int,
        session_id: str,
        *,
        set_active_chat: bool = False,
        ttl_seconds: int | None = None,
    ) -> None:
        """Bind a platform message ID to *session_id* for reply-chain continuity."""
        ttl = max(60, int(ttl_seconds or self.default_ttl_seconds))
        msg_str = str(message_id or "").strip()
        if msg_str and session_id:
            self._client.set(
                self._msg_key(platform, str(channel_id), msg_str),
                session_id,
                ex=ttl,
            )
        if set_active_chat and session_id:
            self._client.set(
                self._active_chat_key(platform, str(channel_id)),
                session_id,
                ex=ttl,
            )

    def resolve_session(
        self,
        platform: str,
        channel_id: str,
        *,
        thread_ts: str | None = None,
        reply_to_message_id: str | int | None = None,
        allow_active_chat_fallback: bool = False,
    ) -> dict | None:
        """Find an active investigation session for a Slack thread or Telegram reply."""
        chan = str(channel_id or "")
        if platform == "slack":
            if not thread_ts:
                return None
            return self.get_session(make_slack_session_id(chan, str(thread_ts)))

        if platform == "telegram":
            if reply_to_message_id is not None and str(reply_to_message_id).strip():
                mapped_id = self._client.get(
                    self._msg_key("telegram", chan, str(reply_to_message_id))
                )
                if mapped_id:
                    session = self.get_session(mapped_id)
                    if session is not None:
                        return session
                direct = self.get_session(
                    make_telegram_session_id(chan, str(reply_to_message_id))
                )
                if direct is not None:
                    return direct
            if allow_active_chat_fallback:
                active_id = self._client.get(self._active_chat_key("telegram", chan))
                if active_id:
                    return self.get_session(active_id)
            return None

        return None

    def close_session(
        self,
        session_id: str,
        *,
        platform: str = "",
        channel_id: str = "",
    ) -> bool:
        """Delete an investigation session and clear active-chat pointer if matching."""
        if not session_id:
            return False
        deleted = bool(self._client.delete(self._session_key(session_id)))
        if platform and channel_id:
            active_key = self._active_chat_key(platform, str(channel_id))
            if self._client.get(active_key) == session_id:
                self._client.delete(active_key)
        return deleted


# ---------------------------------------------------------------------------
# Approval Store (Phase 1-3 operational command approvals with Redis TTL)
# ---------------------------------------------------------------------------


class RedisApprovalStore:
    """Redis-backed approval store (interface parity with ApprovalStore)."""

    def __init__(
        self,
        client=None,
        redis_url: str = "",
        default_ttl_seconds: int = 3600,
        key_prefix: str = "ops",
    ):
        self._client = _resolve_client(client, redis_url)
        self.default_ttl_seconds = max(60, int(default_ttl_seconds))
        self.key_prefix = (key_prefix or "ops").strip(":")

    def _action_key(self, action_id: str) -> str:
        return f"{self.key_prefix}:approval:{action_id}"

    def _pending_set_key(self) -> str:
        return f"{self.key_prefix}:approvals:pending"

    def close(self) -> None:
        """No-op for interface parity with ApprovalStore."""

    def propose(
        self,
        action: str,
        target: str,
        command: list[str],
        summary: str,
        requested_by: str,
        channel_id: str,
        *,
        ttl_seconds: int | None = None,
    ) -> dict:
        action_id = uuid.uuid4().hex[:12]
        ttl = max(60, int(ttl_seconds or self.default_ttl_seconds))
        record = {
            "id": action_id,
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
        self._client.set(
            self._action_key(action_id),
            json.dumps(record, ensure_ascii=False),
            ex=ttl,
        )
        self._client.sadd(self._pending_set_key(), action_id)
        return record

    def get(self, action_id: str) -> dict | None:
        raw = self._client.get(self._action_key(action_id))
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    def list_pending(self) -> list[dict]:
        ids = list(self._client.smembers(self._pending_set_key()) or [])
        pending: list[dict] = []
        for action_id in ids:
            record = self.get(action_id)
            if record is None or record.get("status") != "pending":
                self._client.srem(self._pending_set_key(), action_id)
                continue
            pending.append(record)
        pending.sort(key=lambda item: item.get("created_at", ""))
        return pending

    def _save_updated(self, action_id: str, record: dict) -> dict:
        ttl = self._client.ttl(self._action_key(action_id))
        expiry = ttl if isinstance(ttl, int) and ttl > 0 else self.default_ttl_seconds
        self._client.set(
            self._action_key(action_id),
            json.dumps(record, ensure_ascii=False),
            ex=expiry,
        )
        return record

    def approve(self, action_id: str, user_id: str) -> dict:
        record = self.get(action_id)
        if record is None:
            raise KeyError(f"unknown action: {action_id}")
        if record["status"] != "pending":
            raise ValueError(f"action {action_id} is {record['status']}, not pending")
        record["status"] = "approved"
        record["decided_by"] = user_id
        record["decided_at"] = _now()
        self._save_updated(action_id, record)
        self._client.srem(self._pending_set_key(), action_id)
        return record

    def deny(self, action_id: str, user_id: str) -> dict:
        record = self.get(action_id)
        if record is None:
            raise KeyError(f"unknown action: {action_id}")
        if record["status"] != "pending":
            raise ValueError(f"action {action_id} is {record['status']}, not pending")
        record["status"] = "denied"
        record["decided_by"] = user_id
        record["decided_at"] = _now()
        self._save_updated(action_id, record)
        self._client.srem(self._pending_set_key(), action_id)
        return record

    def mark_executed(self, action_id: str, result: dict) -> dict:
        record = self.get(action_id)
        if record is None:
            raise KeyError(f"unknown action: {action_id}")
        if record["status"] != "approved":
            raise ValueError(f"action {action_id} is {record['status']}, not approved")
        record["status"] = "executed"
        record["result"] = dict(result)
        return self._save_updated(action_id, record)
