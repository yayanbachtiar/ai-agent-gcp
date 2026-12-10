"""RQ job queue producer for offloading CrewAI investigations to the Compute Worker."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

try:  # redis / rq are optional in offline test environments.
    import redis as _redis
    from rq import Queue as _RQQueue
except ImportError:  # pragma: no cover - exercised when queue deps missing
    _redis = None
    _RQQueue = None


class QueueUnavailableError(RuntimeError):
    """Raised when the Redis/RQ queue cannot be initialized or reached."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class OpsJobPayload:
    """Serializable payload passed from Cloud Run webhooks to the CrewAI worker."""

    job_id: str
    event_id: str
    platform: str  # "slack" | "telegram"
    channel_id: str
    thread_ts: str
    user_id: str
    text: str
    intent: str
    lang: str = "en"
    service_hint: str | None = None
    order_id: str | None = None
    session_id: str | None = None
    is_followup: bool = False
    prior_context: str = ""
    reply_to_message_id: str | None = None
    chat_type: str = ""
    created_at: str = field(default_factory=_now)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "OpsJobPayload":
        return cls(
            job_id=str(data["job_id"]),
            event_id=str(data.get("event_id", "")),
            platform=str(data["platform"]),
            channel_id=str(data["channel_id"]),
            thread_ts=str(data.get("thread_ts", "")),
            user_id=str(data.get("user_id", "")),
            text=str(data.get("text", "")),
            intent=str(data.get("intent", "incident_investigation")),
            lang=str(data.get("lang", "en")),
            service_hint=data.get("service_hint"),
            order_id=data.get("order_id"),
            session_id=data.get("session_id"),
            is_followup=bool(data.get("is_followup", False)),
            prior_context=str(data.get("prior_context", "")),
            reply_to_message_id=(
                str(data["reply_to_message_id"])
                if data.get("reply_to_message_id") is not None
                else None
            ),
            chat_type=str(data.get("chat_type", "")),
            created_at=str(data.get("created_at") or _now()),
        )


def build_rq_queue(redis_url: str, queue_name: str = "ops_crew"):
    """Build an RQ Queue connected to *redis_url*."""
    if _redis is None or _RQQueue is None:
        raise QueueUnavailableError(
            "redis and rq packages are required — run `pip install -r requirements.txt`"
        )
    url = (redis_url or "").strip()
    if not url:
        raise QueueUnavailableError("REDIS_URL is not configured")
    try:
        conn = _redis.Redis.from_url(
            url,
            socket_connect_timeout=5,
            socket_timeout=5,
        )
        return _RQQueue(queue_name or "ops_crew", connection=conn)
    except Exception as exc:  # noqa: BLE001
        raise QueueUnavailableError(f"could not connect RQ queue: {exc}") from exc


def enqueue_ops_job(
    payload: OpsJobPayload,
    settings,
    queue=None,
    state_store=None,
) -> dict:
    """Enqueue an investigation job on Redis for the Compute Engine worker."""
    q = queue or build_rq_queue(
        getattr(settings, "redis_url", ""),
        getattr(settings, "redis_queue_name", "ops_crew"),
    )
    job_dict = payload.to_dict()
    if state_store is not None:
        state_store.set_job_status(
            payload.job_id,
            "queued",
            meta={
                "platform": payload.platform,
                "channel_id": payload.channel_id,
                "session_id": payload.session_id,
                "is_followup": payload.is_followup,
            },
        )
    timeout = max(30, int(getattr(settings, "crew_job_timeout_seconds", 300)))
    q.enqueue(
        "worker.process_ops_job",
        job_dict,
        job_id=payload.job_id,
        job_timeout=timeout,
        result_ttl=3600,
        failure_ttl=86400,
    )
    return {
        "job_id": payload.job_id,
        "status": "queued",
        "queue": getattr(settings, "redis_queue_name", "ops_crew"),
        "session_id": payload.session_id,
        "is_followup": payload.is_followup,
    }
