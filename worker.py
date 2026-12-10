"""Compute Engine CrewAI Worker — consumes Redis RQ jobs and posts 4-part reports.

Responsibilities:
1. Run the strictly read-only 3-agent CrewAI workflow (``log_investigator``,
   ``db_fraud_analyst``, ``root_cause_advisor``).
2. Load prior investigation session context from Redis on follow-up turns, and
   save updated findings + bind bot reply message IDs back to the session.
3. Deliver the 4-part advisory report back to Slack or Telegram.
"""

from __future__ import annotations

import os
import sys

# Disable CrewAI telemetry and interactive trace-upload prompts (prevents
# leaking internal logs/DB data and avoids 20s blocking prompt per job).
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_STORAGE_DIR", "/tmp/crewai")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent import audit as audit_mod
from agent.crew.crew import OpsIncidentCrew
from agent.graph import OpsIncidentGraph
from agent.firestore_store import make_approval_store, make_audit_sink
from agent.github_issues import propose_github_issue
from agent.incident_store import make_incident_store
from agent.intent import extract_time_window
from agent.notifier import PlatformNotifier
from agent.queue import OpsJobPayload
from agent.redis_store import (
    RedisSessionStore,
    RedisStateStore,
    RedisUnavailableError,
    format_session_context,
)
from agent.tokens import ApprovalTokens
from agent.tracing import configure_tracing
from config import get_config


def process_ops_job(
    job_data: dict,
    *,
    settings=None,
    state_store: RedisStateStore | None = None,
    session_store: RedisSessionStore | None = None,
    incident_store=None,
    approval_store=None,
    notifier: PlatformNotifier | None = None,
    crew: OpsIncidentCrew | None = None,
    notify_on_error: bool = True,
) -> dict:
    """RQ job entrypoint: run read-only CrewAI investigation and update Redis session."""
    cfg = settings or get_config()
    configure_tracing(cfg)
    payload = OpsJobPayload.from_dict(job_data)

    if state_store is None and getattr(cfg, "redis_url", ""):
        try:
            state_store = RedisStateStore(redis_url=cfg.redis_url)
        except RedisUnavailableError:
            state_store = None

    if session_store is None and getattr(cfg, "redis_url", ""):
        try:
            session_store = RedisSessionStore(
                redis_url=cfg.redis_url,
                default_ttl_seconds=getattr(cfg, "session_ttl_seconds", 86400),
            )
        except RedisUnavailableError:
            session_store = None

    notifier = notifier or PlatformNotifier(cfg)
    audit_sink = make_audit_sink(cfg)

    def _audit(event_type: str, details: dict) -> None:
        audit_mod.log_event(
            event_type,
            details,
            log_path=cfg.audit_log_path,
            firestore_sink=audit_sink,
        )

    if state_store is not None:
        state_store.set_job_status(
            payload.job_id,
            "running",
            meta={
                "platform": payload.platform,
                "channel_id": payload.channel_id,
                "session_id": payload.session_id,
            },
        )

    existing_session = (
        session_store.get_session(payload.session_id)
        if session_store is not None and payload.session_id
        else None
    )
    prior_context = format_session_context(existing_session) or payload.prior_context
    turn_number = (
        int(existing_session.get("turn_count", 0)) + 1
        if existing_session is not None
        else 1
    )

    try:
        inc_store = incident_store or make_incident_store(cfg)
        if crew is not None:
            runner = crew
        elif getattr(cfg, "ops_engine", "crew") == "graph":
            runner = OpsIncidentGraph(
                cfg,
                incident_store=inc_store,
                slack_client=getattr(notifier, "slack", None),
                state_store=state_store,
            )
        else:
            runner = OpsIncidentCrew(
                cfg,
                incident_store=inc_store,
                slack_client=getattr(notifier, "slack", None),
            )
        period, hours = extract_time_window(payload.text)
        time_window = f"{hours} hours" if hours is not None else (period or "today")
        report = runner.run(
            {
                "job_id": payload.job_id,
                "text": payload.text,
                "intent": payload.intent,
                "time_window": time_window,
                "service_hint": payload.service_hint
                or (existing_session or {}).get("service_hint"),
                "order_id": payload.order_id
                or (existing_session or {}).get("order_id"),
                "prior_context": prior_context,
                "lang": payload.lang,
            }
        )

        sent_msg_id = notifier.send_advisory_report(
            payload.platform,
            payload.channel_id,
            report,
            payload.job_id,
            thread_ts=payload.thread_ts or None,
            reply_to_message_id=payload.reply_to_message_id,
            turn_number=turn_number,
        )

        # If the RCA identified a concrete source-code bugfix, propose a
        # Slack-approved GitHub Issue for Approver (bridges Cloud RCA -> Local AI Coding Agent).
        proposed_issue_action_id: str | None = None
        if (
            getattr(cfg, "github_issue_approval_enabled", True)
            and getattr(report, "needs_code_fix", False)
            and payload.intent != "error_summary"
        ):
            try:
                app_store = approval_store or make_approval_store(cfg)
                approval_channel = (
                    getattr(cfg, "github_issue_approval_channel_id", "").strip()
                    or (payload.channel_id if payload.platform == "slack" else "")
                    or getattr(cfg, "incident_channel_id", "").strip()
                    or getattr(cfg, "client_channel_id", "").strip()
                )
                if approval_channel:
                    action_record = propose_github_issue(
                        report,
                        app_store,
                        cfg,
                        requested_by=payload.user_id or "gcp-ai-agent",
                        channel_id=approval_channel,
                        job_id=payload.job_id,
                        source=f"{payload.platform}:{payload.intent or 'ops'}",
                        user_query=payload.text,
                        slack_thread_ts=(
                            payload.thread_ts
                            if approval_channel == payload.channel_id and payload.platform == "slack"
                            else ""
                        ),
                        service_hint=payload.service_hint
                        or (existing_session or {}).get("service_hint")
                        or "",
                    )
                    if action_record is not None:
                        proposed_issue_action_id = action_record["id"]
                        tokens = ApprovalTokens(
                            getattr(cfg, "approval_token_secret", "")
                        )
                        notifier.send_approval_request(
                            "slack",
                            approval_channel,
                            action_record,
                            thread_ts=(
                                (payload.thread_ts or sent_msg_id)
                                if approval_channel == payload.channel_id and payload.platform == "slack"
                                else None
                            ),
                            tokens=tokens,
                        )
                        _audit(
                            "github_issue_proposed",
                            {
                                "job_id": payload.job_id,
                                "action_id": proposed_issue_action_id,
                                "repo": action_record.get("target"),
                                "channel": approval_channel,
                            },
                        )
            except Exception as exc:  # noqa: BLE001 - proposal must not break advisory delivery
                _audit(
                    "github_issue_propose_failed",
                    {"job_id": payload.job_id, "error": str(exc)},
                )

        # Persist completed RCA summaries (skip meta error_summary recaps).
        if inc_store is not None and payload.intent != "error_summary":
            try:
                inc_store.record_rca_result(
                    payload.job_id,
                    report,
                    service=payload.service_hint
                    or (existing_session or {}).get("service_hint")
                    or "",
                    channel_id=payload.channel_id,
                    thread_ts=payload.thread_ts or str(sent_msg_id or ""),
                    user_query=payload.text,
                    source="crew_ops",
                )
            except Exception:  # noqa: BLE001 - persistence must not break job completion
                pass

        if session_store is not None and payload.session_id:
            session_store.save_turn(
                payload.session_id,
                platform=payload.platform,
                channel_id=payload.channel_id,
                thread_ts=payload.thread_ts,
                user_text=payload.text,
                report=report.to_dict(),
                log_summary=report.log_summary,
                db_findings=report.db_findings,
                service_hint=payload.service_hint,
                order_id=payload.order_id,
                ttl_seconds=getattr(cfg, "session_ttl_seconds", 86400),
            )
            if payload.platform == "telegram":
                set_active = payload.chat_type == "private"
                if payload.reply_to_message_id:
                    session_store.bind_message(
                        "telegram",
                        payload.channel_id,
                        payload.reply_to_message_id,
                        payload.session_id,
                        set_active_chat=set_active,
                    )
                if sent_msg_id:
                    session_store.bind_message(
                        "telegram",
                        payload.channel_id,
                        sent_msg_id,
                        payload.session_id,
                        set_active_chat=set_active,
                    )

        if state_store is not None:
            state_store.set_job_status(
                payload.job_id,
                "completed",
                meta={
                    "platform": payload.platform,
                    "channel_id": payload.channel_id,
                    "session_id": payload.session_id,
                    "turn_number": turn_number,
                    "severity": report.severity,
                    "total_tokens": report.total_tokens,
                    "cost_usd": report.cost_usd,
                    "latency_ms": report.latency_ms,
                },
            )

        _audit(
            "crew_job_completed",
            {
                "job_id": payload.job_id,
                "platform": payload.platform,
                "channel": payload.channel_id,
                "session_id": payload.session_id,
                "turn": turn_number,
                "severity": report.severity,
                "total_tokens": report.total_tokens,
                "prompt_tokens": report.prompt_tokens,
                "completion_tokens": report.completion_tokens,
                "cost_usd": report.cost_usd,
                "latency_ms": report.latency_ms,
                "model": report.model,
            },
        )
        return {
            "ok": True,
            "job_id": payload.job_id,
            "session_id": payload.session_id,
            "turn_number": turn_number,
            "severity": report.severity,
            "sent_message_id": sent_msg_id,
            "proposed_issue_action_id": proposed_issue_action_id,
            "total_tokens": report.total_tokens,
            "cost_usd": report.cost_usd,
            "latency_ms": report.latency_ms,
        }
    except Exception as exc:  # noqa: BLE001 - report failure cleanly to channel
        if state_store is not None:
            state_store.set_job_status(
                payload.job_id,
                "failed",
                meta={"error": str(exc)[:300], "session_id": payload.session_id},
            )
        _audit(
            "crew_job_failed",
            {
                "job_id": payload.job_id,
                "platform": payload.platform,
                "channel": payload.channel_id,
                "error": str(exc),
            },
        )
        if notify_on_error:
            err_msg = (
                f"Investigasi gagal untuk job `{payload.job_id}`: {exc}"
                if payload.lang == "id"
                else f"Investigation failed for job `{payload.job_id}`: {exc}"
            )
            notifier.send_text(
                payload.platform,
                payload.channel_id,
                err_msg,
                thread_ts=payload.thread_ts or None,
                reply_to_message_id=payload.reply_to_message_id,
            )
        raise


def main() -> int:
    """Start the persistent RQ worker listening on ``REDIS_QUEUE_NAME``."""
    cfg = get_config()
    if not cfg.redis_url:
        print("REDIS_URL is required to start the CrewAI worker.", file=sys.stderr)
        return 1

    import redis
    from rq import SimpleWorker, Worker

    conn = redis.Redis.from_url(cfg.redis_url)
    queue_name = cfg.redis_queue_name or "ops_crew"
    use_simple = (
        sys.platform == "darwin"
        or os.environ.get("RQ_SIMPLE_WORKER", "").strip().lower() in ("1", "true", "yes")
    )
    worker_cls = SimpleWorker if use_simple else Worker
    print(
        f"Starting CrewAI RQ {worker_cls.__name__} on queue '{queue_name}' ..."
    )
    worker = worker_cls([queue_name], connection=conn)
    worker.work(with_scheduler=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
