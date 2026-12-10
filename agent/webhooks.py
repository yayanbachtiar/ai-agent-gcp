"""Cloud Run fast webhook ingestion & routing for Slack and Telegram.

Every webhook validates authenticity, deduplicates event/update IDs in Redis,
routes simple Q&A to the existing fast RAG/KB turn in a background task, and
offloads deep incident investigations & thread/reply follow-ups to the Redis RQ
queue so HTTP responses return ``200 OK`` well within 3 seconds.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import time
import urllib.parse
import uuid

from . import audit as audit_mod
from .approvals import build_approval_card, build_approved_card, build_decided_card
from .deploy_router import (
    DeployNotifyEvent,
    build_client_reply_text,
    build_watch_tower_blocks,
    enrich_deploy_event_from_github,
    parse_deploy_notify_payload,
    verify_deploy_webhook_secret,
)
from .firestore_store import make_approval_store, make_audit_sink
from .incident_store import IncidentStore, make_incident_store
from .intent import (
    classify_intent,
    detect_language,
    extract_order_id,
    extract_service_hint,
    is_session_close_command,
    should_enqueue_crew,
)
from .llm import GeminiClient
from .log_router import (
    LogAlertEvent,
    attach_deploy_correlation,
    build_log_alert_blocks,
    build_rca_query,
    build_related_log_reply,
    build_reused_rca_reply,
    compute_error_fingerprint,
    generate_fallback_rca,
    is_actionable_error,
    parse_log_alert_payload,
    verify_log_webhook_secret,
)
from .memory import ThreadMemory
from .notifier import PlatformNotifier, fetch_slack_thread_context
from .queue import OpsJobPayload, enqueue_ops_job
from .redis_store import (
    RedisSessionStore,
    RedisStateStore,
    RedisUnavailableError,
    format_session_context,
    make_slack_session_id,
    make_telegram_session_id,
)
from .telegram import (
    build_telegram_approval_keyboard,
    parse_telegram_callback_data,
)
from .tokens import ApprovalTokens, TokenError
from .tools import execute_action

_MENTION_RE = re.compile(r"<@[A-Z0-9]+>", re.I)
_ANY_MENTION_RE = re.compile(r"<@([A-Z0-9]+)>", re.I)
_ACK_WORD = (
    r"(?:ok+|oke+|okay|sip+|siap(?:\s+bos)?|noted|thanks?|thx|ty|thank\s+you|"
    r"makasih|terima\s+kasih|baik|mantap|cool|nice|done|aman|roger|got\s+it|"
    r"haha+|wkwk+|👍|👌|🙏|✅)"
)
_NO_REPLY_CHATTER_RE = re.compile(
    rf"^{_ACK_WORD}(?:[\s,!.]*{_ACK_WORD})*[\s!.,]*$",
    re.I,
)


def _get_header(headers: dict, name: str) -> str:
    target = name.lower()
    for key, value in (headers or {}).items():
        if str(key).lower() == target:
            return str(value)
    return ""


def verify_slack_signature(
    signing_secret: str,
    timestamp: str,
    signature: str,
    raw_body: bytes,
    *,
    now: float | None = None,
    tolerance_seconds: int = 300,
) -> bool:
    """Verify Slack ``X-Slack-Signature`` (v0 HMAC-SHA256 + anti-replay timestamp)."""
    if not signing_secret:
        return True
    if not timestamp or not signature:
        return False
    try:
        ts_val = int(timestamp)
    except ValueError:
        return False
    current = now if now is not None else time.time()
    if abs(current - ts_val) > tolerance_seconds:
        return False
    body_text = raw_body.decode("utf-8", errors="replace")
    basestring = f"v0:{timestamp}:{body_text}".encode("utf-8")
    expected = "v0=" + hmac.new(
        signing_secret.encode("utf-8"), basestring, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature)


def verify_telegram_secret(expected_secret: str, header_token: str) -> bool:
    """Verify Telegram ``X-Telegram-Bot-Api-Secret-Token`` header."""
    if not expected_secret:
        return True
    return hmac.compare_digest(expected_secret, header_token or "")


class WebhookRouter:
    """Stateless-friendly HTTP webhook handler for Cloud Run."""

    def __init__(
        self,
        settings,
        *,
        state_store=None,
        session_store=None,
        approval_store=None,
        incident_store: IncidentStore | None = None,
        queue=None,
        notifier: PlatformNotifier | None = None,
        llm=None,
        memory: ThreadMemory | None = None,
        audit_sink=None,
    ):
        self.settings = settings
        self._state_store = state_store
        self._session_store = session_store
        self._approval_store = approval_store
        self._incident_store = incident_store
        self._queue = queue
        self._notifier = notifier or PlatformNotifier(settings)
        self._llm = llm
        self.memory = memory or ThreadMemory()
        self._audit_sink = audit_sink
        self.tokens = ApprovalTokens(getattr(settings, "approval_token_secret", ""))
        self._local_log_threads: dict[str, dict] = {}
        self._local_log_claims: set[str] = set()
        self._local_participating_threads: set[tuple[str, str, str]] = set()

    @property
    def state_store(self) -> RedisStateStore | None:
        if self._state_store is not None:
            return self._state_store
        if getattr(self.settings, "redis_url", ""):
            try:
                self._state_store = RedisStateStore(redis_url=self.settings.redis_url)
            except RedisUnavailableError:
                return None
        return self._state_store

    @property
    def session_store(self) -> RedisSessionStore | None:
        if self._session_store is not None:
            return self._session_store
        if getattr(self.settings, "redis_url", ""):
            try:
                self._session_store = RedisSessionStore(
                    redis_url=self.settings.redis_url,
                    default_ttl_seconds=getattr(self.settings, "session_ttl_seconds", 86400),
                )
            except RedisUnavailableError:
                return None
        return self._session_store

    @property
    def approval_store(self):
        if self._approval_store is None:
            self._approval_store = make_approval_store(self.settings)
        return self._approval_store

    @property
    def audit_sink(self):
        if self._audit_sink is None:
            self._audit_sink = make_audit_sink(self.settings)
        return self._audit_sink

    @property
    def incident_store(self) -> IncidentStore:
        if self._incident_store is None:
            self._incident_store = make_incident_store(self.settings)
        return self._incident_store

    def _get_llm(self):
        if self._llm is None:
            self._llm = GeminiClient(
                self.settings.gemini_api_key, self.settings.gemini_model
            )
        return self._llm

    def _get_tool_registry(self):
        reg = getattr(self, "_tool_registry", None)
        if reg is None:
            from app import build_tool_registry

            reg = build_tool_registry(self.settings)
            self._tool_registry = reg
        return reg

    def _get_actors_config(self):
        cfg = getattr(self, "_actors_config", None)
        if cfg is None:
            from .actor import load_actors_config

            cfg = load_actors_config(
                getattr(self.settings, "actors_config_path", "actors.yaml")
            )
            self._actors_config = cfg
        return cfg

    def _audit(self, event_type: str, details: dict) -> None:
        audit_mod.log_event(
            event_type,
            details,
            log_path=self.settings.audit_log_path,
            firestore_sink=self.audit_sink,
        )

    def _claim_event(self, event_id: str) -> bool:
        store = self.state_store
        if store is None:
            return True
        return store.claim_event(
            event_id,
            ttl_seconds=getattr(self.settings, "dedup_ttl_seconds", 3600),
        )

    def _mark_thread_participating(
        self, platform: str, channel_id: str, thread_ts: str
    ) -> None:
        if not thread_ts or thread_ts == "no-ts":
            return
        self._local_participating_threads.add((platform, channel_id, thread_ts))
        if self.state_store is not None:
            try:
                self.state_store.mark_thread_participating(
                    platform,
                    channel_id,
                    thread_ts,
                    ttl_seconds=getattr(self.settings, "session_ttl_seconds", 86400),
                )
            except Exception:  # noqa: BLE001 - best-effort persistence
                pass

    def _is_thread_participating(
        self, platform: str, channel_id: str, thread_ts: str
    ) -> bool:
        if not thread_ts or thread_ts == "no-ts":
            return False
        if (platform, channel_id, thread_ts) in self._local_participating_threads:
            return True
        if self.state_store is not None:
            try:
                return self.state_store.is_thread_participating(
                    platform, channel_id, thread_ts
                )
            except Exception:  # noqa: BLE001
                return False
        return False

    def _check_crew_rate_limit(self, platform: str, channel_id: str) -> tuple[bool, int, int]:
        limit = max(1, int(getattr(self.settings, "crew_max_jobs_per_hour", 20)))
        store = self.state_store
        if store is None:
            return True, 0, limit
        allowed, count = store.check_and_increment_rate_limit(
            f"crew:{platform}:{channel_id}", limit, window_seconds=3600
        )
        return allowed, count, limit

    def _rate_limit_text(self, lang: str, limit: int) -> str:
        if lang == "id":
            return (
                f"Batas investigasi CrewAI ({limit} job/jam untuk channel ini) "
                "sudah tercapai untuk menjaga stabilitas & biaya. Silakan coba lagi beberapa saat lagi."
            )
        return (
            f"Hourly CrewAI investigation limit ({limit} jobs/hour for this channel) "
            "has been reached. Please try again shortly."
        )

    def _run_rag_turn_and_reply(
        self,
        *,
        platform: str,
        channel_id: str,
        thread_ts: str,
        user_id: str,
        text: str,
        reply_to_message_id: str | int | None = None,
        message_context: str = "",
        message_ts: str = "",
        is_thread_reply: bool = False,
        is_unmentioned_followup: bool = False,
    ) -> None:
        """Execute existing Phase 1-3 fast RAG/KB turn and reply asynchronously."""
        from app import run_agent_turn

        def _post_card(action: dict) -> None:
            self._notifier.send_approval_request(
                platform,
                channel_id,
                action,
                thread_ts=thread_ts,
                tokens=self.tokens,
            )

        def _notify_handoff(msg: str) -> bool:
            if self._notifier.telegram is not None:
                try:
                    self._notifier.telegram.send_message(msg)
                    return True
                except Exception:  # noqa: BLE001
                    return False
            return False

        thread_ctx = ""
        if platform == "slack" and is_thread_reply and thread_ts and thread_ts != "no-ts":
            thread_ctx = fetch_slack_thread_context(
                self._notifier.slack,
                channel_id,
                thread_ts,
                current_ts=message_ts,
            )

        from .actor import resolve_actor_for_event

        actor = resolve_actor_for_event(
            user_id,
            channel_id,
            self.settings,
            actors_config=self._get_actors_config(),
            channel=platform,
        )
        effective_msg_ctx = message_context
        if is_unmentioned_followup:
            followup_note = (
                "unmentioned_thread_followup=true (you were NOT @mentioned in this "
                "thread reply; read thread_context like a human teammate and reply ONLY "
                "if the message is a question, issue, or needs your help — if it is "
                "casual human-to-human chatter or does not need a reply, output "
                "exactly NO_REPLY)"
            )
            effective_msg_ctx = (
                f"{effective_msg_ctx}; {followup_note}"
                if effective_msg_ctx
                else followup_note
            )

        try:
            reply = run_agent_turn(
                text,
                thread_ts or f"{platform}:{channel_id}",
                user_id,
                channel_id,
                self._get_llm(),
                self.approval_store,
                self.memory,
                self.settings,
                notify=_notify_handoff,
                post_card=_post_card,
                audit_sink=self.audit_sink,
                message_context=effective_msg_ctx,
                thread_context=thread_ctx,
                actor=actor,
                tool_registry=self._get_tool_registry(),
            )
        except Exception as exc:  # noqa: BLE001
            self._audit(
                "rag_turn_error",
                {"platform": platform, "channel": channel_id, "error": str(exc)},
            )
            reply = (
                "Something went wrong while answering your question — "
                "it has been logged for review."
            )
        if is_unmentioned_followup and str(reply or "").strip().upper() == "NO_REPLY":
            self._audit(
                "thread_followup_skipped",
                {"platform": platform, "channel": channel_id, "thread": thread_ts},
            )
            return
        self._notifier.send_text(
            platform,
            channel_id,
            reply,
            thread_ts=thread_ts if platform == "slack" else None,
            reply_to_message_id=reply_to_message_id if platform == "telegram" else None,
        )

    def _dispatch_crew_job(self, payload: OpsJobPayload, schedule_bg) -> None:
        """Dispatch a CrewAI job either via Redis RQ or inline BackgroundTasks."""
        mode = getattr(self.settings, "crew_execution_mode", "rq") or "rq"
        if mode == "inline" and self._queue is None:
            from worker import process_ops_job

            if self.state_store is not None:
                self.state_store.set_job_status(
                    payload.job_id,
                    "queued",
                    meta={
                        "platform": payload.platform,
                        "channel_id": payload.channel_id,
                        "session_id": payload.session_id,
                        "is_followup": payload.is_followup,
                        "mode": "inline",
                    },
                )
            schedule_bg(
                process_ops_job,
                payload.to_dict(),
                settings=self.settings,
                state_store=self.state_store,
                session_store=self.session_store,
                incident_store=self.incident_store,
                notifier=self._notifier,
            )
            return

        enqueue_ops_job(
            payload,
            self.settings,
            queue=self._queue,
            state_store=self.state_store,
        )

    def _ack_text(self, lang: str, is_followup: bool, job_id: str, *, intent: str = "") -> str:
        if intent == "error_summary" and not is_followup:
            if lang == "id":
                return f"Mengumpulkan & merangkum error summary (Incident History + Slack + GCP Logs, job `{job_id}`). Laporan akan dikirim sebentar lagi..."
            return f"Collecting & summarizing error history (Incident Store + Slack + GCP Logs, job `{job_id}`). Report incoming..."
        if lang == "id":
            if is_followup:
                return f"Meneruskan investigasi dengan konteks tambahan Anda (job `{job_id}`)..."
            return f"Investigasi dimulai (GCP Logs + DB + Kode Read-Only, job `{job_id}`). Laporan akan dikirim sebentar lagi..."
        if is_followup:
            return f"Continuing investigation with your added context (job `{job_id}`)..."
        return f"Starting investigation (GCP Logs + Read-Only DB + Code Advisor, job `{job_id}`). Report incoming..."

    # ------------------------------------------------------------------
    # Slack Events API
    # ------------------------------------------------------------------

    def handle_slack_event(
        self, headers: dict, raw_body: bytes, schedule_bg
    ) -> tuple[int, dict]:
        """Handle Slack Events API webhooks (url_verification, app_mention, thread follow-ups)."""
        sig = _get_header(headers, "X-Slack-Signature")
        ts = _get_header(headers, "X-Slack-Request-Timestamp")
        if not verify_slack_signature(
            getattr(self.settings, "slack_signing_secret", ""),
            ts,
            sig,
            raw_body,
        ):
            return 401, {"ok": False, "error": "invalid slack signature"}

        try:
            data = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return 400, {"ok": False, "error": "invalid JSON body"}

        if data.get("type") == "url_verification":
            return 200, {"challenge": data.get("challenge", "")}

        event = data.get("event") or {}
        if event.get("bot_id") or event.get("subtype") == "bot_message":
            return 200, {"ok": True, "ignored": "bot_message"}

        event_type = event.get("type", "")
        if event_type not in ("app_mention", "message"):
            return 200, {"ok": True, "ignored": event_type}

        channel_id = str(event.get("channel") or "")
        message_ts = str(event.get("ts") or "")
        is_thread_reply = bool(event.get("thread_ts"))
        thread_ts = str(event.get("thread_ts") or message_ts or "no-ts")
        user_id = str(event.get("user") or "?")
        raw_text = str(event.get("text") or "")
        clean_text = _MENTION_RE.sub("", raw_text).strip()
        if not clean_text:
            return 200, {"ok": True, "ignored": "empty_text"}

        sessions = self.session_store
        active_session = (
            sessions.resolve_session("slack", channel_id, thread_ts=thread_ts)
            if sessions is not None and thread_ts != "no-ts"
            else None
        )

        bot_user_id = ""
        auths = data.get("authorizations") or []
        if isinstance(auths, list) and auths and isinstance(auths[0], dict):
            bot_user_id = str(auths[0].get("user_id") or "")

        if event_type == "app_mention" and thread_ts != "no-ts":
            self._mark_thread_participating("slack", channel_id, thread_ts)

        is_unmentioned_followup = False
        if event_type == "message":
            if not is_thread_reply:
                if active_session is None:
                    return 200, {"ok": True, "ignored": "no_active_session"}
            else:
                mentioned_users = _ANY_MENTION_RE.findall(raw_text)
                if bot_user_id and bot_user_id in mentioned_users:
                    return 200, {"ok": True, "ignored": "handled_by_app_mention"}
                in_participating = (
                    active_session is not None
                    or self._is_thread_participating("slack", channel_id, thread_ts)
                )
                if not in_participating:
                    return 200, {"ok": True, "ignored": "no_active_session"}
                if active_session is None:
                    is_unmentioned_followup = True
                    if mentioned_users:
                        return 200, {"ok": True, "ignored": "human_to_human_mention"}
                    if _NO_REPLY_CHATTER_RE.match(clean_text):
                        return 200, {"ok": True, "ignored": "chatter_no_reply"}

        event_id = str(data.get("event_id") or f"{channel_id}:{event.get('ts', '')}")
        if not self._claim_event(f"slack:{event_id}"):
            return 200, {"ok": True, "duplicate": True, "event_id": event_id}

        lang = detect_language(clean_text)
        if active_session is not None and is_session_close_command(clean_text):
            sessions.close_session(
                active_session["session_id"], platform="slack", channel_id=channel_id
            )
            closed_msg = (
                "Sesi investigasi ditutup."
                if lang == "id"
                else "Investigation session closed."
            )
            schedule_bg(
                self._notifier.send_text,
                "slack",
                channel_id,
                closed_msg,
                thread_ts=thread_ts,
            )
            return 200, {
                "ok": True,
                "session_closed": True,
                "session_id": active_session["session_id"],
            }

        intent = classify_intent(clean_text)
        enqueue, reason = should_enqueue_crew(
            clean_text,
            intent,
            crew_enabled=bool(getattr(self.settings, "crew_enabled", False)),
            has_active_session=(active_session is not None),
        )

        if enqueue:
            allowed, count, limit = self._check_crew_rate_limit("slack", channel_id)
            if not allowed:
                self._audit(
                    "crew_rate_limited",
                    {"platform": "slack", "channel": channel_id, "count": count, "limit": limit},
                )
                schedule_bg(
                    self._notifier.send_text,
                    "slack",
                    channel_id,
                    self._rate_limit_text(lang, limit),
                    thread_ts=thread_ts,
                )
                return 200, {"ok": True, "rate_limited": True, "count": count, "limit": limit}

            session_id = (
                active_session["session_id"]
                if active_session is not None
                else make_slack_session_id(channel_id, thread_ts)
            )
            is_followup = active_session is not None
            if sessions is not None and not is_followup:
                sessions.init_session(
                    session_id,
                    platform="slack",
                    channel_id=channel_id,
                    thread_ts=thread_ts,
                    user_text=clean_text,
                    service_hint=extract_service_hint(clean_text),
                    order_id=extract_order_id(clean_text),
                    ttl_seconds=getattr(self.settings, "session_ttl_seconds", 86400),
                )
            prior_ctx = format_session_context(active_session)
            if not prior_ctx and is_thread_reply and thread_ts != "no-ts":
                prior_ctx = fetch_slack_thread_context(
                    self._notifier.slack,
                    channel_id,
                    thread_ts,
                    current_ts=message_ts,
                )
            payload = OpsJobPayload(
                job_id=uuid.uuid4().hex[:16],
                event_id=f"slack:{event_id}",
                platform="slack",
                channel_id=channel_id,
                thread_ts=thread_ts,
                user_id=user_id,
                text=clean_text,
                intent=intent,
                lang=lang,
                service_hint=extract_service_hint(clean_text),
                order_id=extract_order_id(clean_text),
                session_id=session_id,
                is_followup=is_followup,
                prior_context=prior_ctx,
            )
            self._dispatch_crew_job(payload, schedule_bg)
            self._audit(
                "crew_job_queued",
                {
                    "platform": "slack",
                    "channel": channel_id,
                    "thread": thread_ts,
                    "job_id": payload.job_id,
                    "session_id": session_id,
                    "followup": is_followup,
                    "reason": reason,
                },
            )
            schedule_bg(
                self._notifier.send_text,
                "slack",
                channel_id,
                self._ack_text(lang, is_followup, payload.job_id, intent=intent),
                thread_ts=thread_ts,
            )
            return 200, {
                "ok": True,
                "queued": True,
                "job_id": payload.job_id,
                "session_id": session_id,
                "followup": is_followup,
            }

        from app import _build_slack_message_context

        msg_ctx = _build_slack_message_context(
            raw_text,
            user_id,
            approver_user_id=getattr(self.settings, "approver_slack_user_id", ""),
        )
        schedule_bg(
            self._run_rag_turn_and_reply,
            platform="slack",
            channel_id=channel_id,
            thread_ts=thread_ts,
            user_id=user_id,
            text=clean_text,
            message_context=msg_ctx,
            message_ts=message_ts,
            is_thread_reply=is_thread_reply,
            is_unmentioned_followup=is_unmentioned_followup,
        )
        return 200, {"ok": True, "routed": "rag_fast_path"}

    # ------------------------------------------------------------------
    # Slack Slash Commands (e.g. /ops)
    # ------------------------------------------------------------------

    def _run_devops_slash_command_and_reply(
        self,
        *,
        parsed: dict,
        channel_id: str,
        user_id: str,
        response_url: str = "",
    ) -> None:
        """Execute a direct zero-LLM FinOps/DevOps slash command and post Block Kit reply."""
        from .slash_commands import execute_devops_slash_command, post_slack_response_url

        try:
            payload = execute_devops_slash_command(parsed, self.settings)
        except Exception as exc:  # noqa: BLE001
            self._audit(
                "slash_devops_error",
                {"command": parsed.get("command"), "channel": channel_id, "error": str(exc)[:300]},
            )
            payload = {
                "response_type": "ephemeral",
                "text": f"Gagal mengambil data `{parsed.get('command')}`: {exc}",
            }

        posted = False
        if response_url:
            posted = post_slack_response_url(response_url, payload)
        if not posted and channel_id:
            if payload.get("blocks"):
                self._notifier.send_blocks(
                    "slack",
                    channel_id,
                    str(payload.get("text") or ""),
                    payload["blocks"],
                )
            else:
                self._notifier.send_text("slack", channel_id, str(payload.get("text") or ""))

        self._audit(
            "slash_devops_completed",
            {
                "command": parsed.get("command"),
                "channel": channel_id,
                "user": user_id,
                "in_channel": bool(parsed.get("in_channel")),
                "via_response_url": posted,
            },
        )

    def handle_slack_command(
        self, headers: dict, raw_body: bytes, schedule_bg
    ) -> tuple[int, dict]:
        """Handle Slack Slash Commands (e.g. ``/ops``, ``/ops help``, ``/ops billing``)."""
        sig = _get_header(headers, "X-Slack-Signature")
        ts = _get_header(headers, "X-Slack-Request-Timestamp")
        if not verify_slack_signature(
            getattr(self.settings, "slack_signing_secret", ""),
            ts,
            sig,
            raw_body,
        ):
            return 401, {"ok": False, "error": "invalid slack signature"}

        form = urllib.parse.parse_qs(raw_body.decode("utf-8", errors="replace"))
        command_name = (form.get("command") or [getattr(self.settings, "slack_slash_command", "/ops")])[0]
        raw_text = (form.get("text") or [""])[0].strip()
        user_id = (form.get("user_id") or ["?"])[0]
        channel_id = (form.get("channel_id") or [""])[0]
        response_url = (form.get("response_url") or [""])[0].strip()

        from app import (
            _build_slack_message_context,
            build_rudi_help_payload,
            parse_slash_command_mode,
        )
        from .slash_commands import build_ack_message, parse_devops_slash_command

        mode, in_channel = parse_slash_command_mode(raw_text)
        if mode == "help":
            return 200, build_rudi_help_payload(
                getattr(self.settings, "bot_name", "Support Agent"),
                command_name,
                in_channel=in_channel,
            )
        if mode == "incidents":
            from agent.digest import build_incidents_payload

            return 200, build_incidents_payload(self.settings, in_channel=in_channel)
        if mode == "digest":
            from agent.digest import build_executive_digest_payload

            return 200, build_executive_digest_payload(self.settings, in_channel=in_channel)

        # Direct zero-LLM FinOps & DevOps subcommands (/ops billing, metrics, p95, p99, infra, finops).
        devops_cmd = parse_devops_slash_command(raw_text)
        if devops_cmd is not None:
            from . import guardrails as _guardrails

            if not _guardrails.is_devops_channel(channel_id, self.settings):
                return 200, {
                    "response_type": "ephemeral",
                    "text": (
                        f":lock: Perintah `{command_name} {devops_cmd['command']}` hanya dapat "
                        "digunakan di channel internal DevOps/Incident."
                    ),
                }
            schedule_bg(
                self._run_devops_slash_command_and_reply,
                parsed=devops_cmd,
                channel_id=channel_id,
                user_id=user_id,
                response_url=response_url,
            )
            return 200, {
                "response_type": "ephemeral",
                "text": build_ack_message(devops_cmd),
            }

        msg_ctx = _build_slack_message_context(
            raw_text,
            user_id,
            approver_user_id=getattr(self.settings, "approver_slack_user_id", ""),
        )
        schedule_bg(
            self._run_rag_turn_and_reply,
            platform="slack",
            channel_id=channel_id,
            thread_ts="",
            user_id=user_id,
            text=raw_text,
            message_context=msg_ctx,
        )
        lang = detect_language(raw_text)
        ack_text = (
            "Siap, sebentar ya — sedang saya proses..."
            if lang == "id"
            else "Got it, working on that..."
        )
        return 200, {"response_type": "ephemeral", "text": ack_text}

    # ------------------------------------------------------------------
    # Slack Interactive Components (Phase 1-3 operational approvals)
    # ------------------------------------------------------------------

    def handle_slack_interaction(
        self, headers: dict, raw_body: bytes, schedule_bg
    ) -> tuple[int, dict]:
        """Handle Slack Block Kit Approve / Deny / Execute button taps."""
        sig = _get_header(headers, "X-Slack-Signature")
        ts = _get_header(headers, "X-Slack-Request-Timestamp")
        if not verify_slack_signature(
            getattr(self.settings, "slack_signing_secret", ""),
            ts,
            sig,
            raw_body,
        ):
            return 401, {"ok": False, "error": "invalid slack signature"}

        form = urllib.parse.parse_qs(raw_body.decode("utf-8", errors="replace"))
        payload_raw = (form.get("payload") or [""])[0]
        if not payload_raw:
            return 400, {"ok": False, "error": "missing payload"}
        try:
            payload = json.loads(payload_raw)
        except json.JSONDecodeError:
            return 400, {"ok": False, "error": "invalid interaction payload"}

        user_id = str((payload.get("user") or {}).get("id") or "")
        approver = getattr(self.settings, "approver_slack_user_id", "")
        channel_id = str((payload.get("channel") or {}).get("id") or "")
        message_ts = str((payload.get("message") or {}).get("ts") or "")
        actions = payload.get("actions") or []
        if not actions:
            return 200, {"ok": True}

        action_item = actions[0]
        action_name = action_item.get("action_id", "")
        raw_val = str(action_item.get("value") or "")

        if approver and user_id != approver:
            schedule_bg(
                self._notifier.send_text,
                "slack",
                channel_id,
                f"Only the approver (<@{approver}>) can decide on this action.",
                thread_ts=message_ts or None,
            )
            return 200, {"ok": True, "denied_user": user_id}

        try:
            action_id = self.tokens.resolve(raw_val)
        except TokenError as exc:
            self._audit("token_refused", {"user": user_id, "error": str(exc)})
            if "expired" in str(exc).lower():
                try:
                    expired_action_id = self.tokens.resolve_ignore_expiry(raw_val)
                    expired_rec = self.approval_store.get(expired_action_id)
                except Exception:  # noqa: BLE001
                    expired_action_id = ""
                    expired_rec = None

                if (
                    expired_rec
                    and expired_rec.get("action") == "create_github_issue"
                    and expired_rec.get("status") == "pending"
                ):
                    issue_ttl = getattr(
                        self.settings, "github_issue_approval_ttl_seconds", 604800
                    )
                    fresh_tok = (
                        self.tokens.create(expired_action_id, ttl_seconds=issue_ttl)
                        if self.tokens.enabled
                        else None
                    )
                    self._audit(
                        "approval_token_refreshed",
                        {"user": user_id, "action_id": expired_action_id},
                    )
                    if self._notifier.slack is not None and channel_id:
                        if message_ts:
                            schedule_bg(
                                self._notifier.slack.chat_update,
                                channel=channel_id,
                                ts=message_ts,
                                blocks=build_approval_card(expired_rec, token=fresh_tok),
                                text=f"Approval requested (refreshed): {expired_rec.get('summary', '')}",
                            )
                        schedule_bg(
                            self._notifier.send_text,
                            "slack",
                            channel_id,
                            ":arrows_counterclockwise: Token approval sempat expired — tombol sudah di-refresh. Silakan klik *Approve & Buat Issue* sekali lagi.",
                            thread_ts=message_ts or None,
                        )
                    return 200, {
                        "ok": True,
                        "status": "token_refreshed",
                        "action_id": expired_action_id,
                    }

                if expired_rec and expired_rec.get("status") in ("executed", "denied"):
                    if self._notifier.slack is not None and channel_id and message_ts:
                        schedule_bg(
                            self._notifier.slack.chat_update,
                            channel=channel_id,
                            ts=message_ts,
                            blocks=build_decided_card(expired_rec),
                            text=f"Status: {expired_rec.get('status')}",
                        )
                    return 200, {"ok": False, "error": str(exc)}

            if self._notifier.slack is not None and channel_id:
                schedule_bg(
                    self._notifier.send_text,
                    "slack",
                    channel_id,
                    f":hourglass: Approval tidak bisa diproses (`{exc}`).",
                    thread_ts=message_ts or None,
                )
            return 200, {"ok": False, "error": str(exc)}

        if action_name == "approve_action":
            try:
                record = self.approval_store.approve(action_id, user_id)
            except Exception as exc:  # noqa: BLE001
                if self._notifier.slack is not None and channel_id:
                    schedule_bg(
                        self._notifier.send_text,
                        "slack",
                        channel_id,
                        f":warning: Gagal approve `{action_id}`: `{exc}`",
                        thread_ts=message_ts or None,
                    )
                return 200, {"ok": False, "error": str(exc)}
            self._audit("approval_granted", {"user": user_id, "action_id": action_id})
            tok_ttl = (
                getattr(self.settings, "github_issue_approval_ttl_seconds", 604800)
                if record.get("action") == "create_github_issue"
                else getattr(self.settings, "approval_ttl_seconds", 3600)
            )
            tok = (
                self.tokens.create(action_id, ttl_seconds=tok_ttl)
                if self.tokens.enabled
                else None
            )

            if record.get("action") == "create_github_issue":
                def _exec_issue():
                    try:
                        res = execute_action(
                            action_id,
                            self.approval_store,
                            allowed_binaries=self.settings.allowed_binaries,
                            settings=self.settings,
                        )
                        self._audit(
                            "github_issue_created",
                            {
                                "user": user_id,
                                "action_id": action_id,
                                "repo": res.get("repo"),
                                "issue_number": res.get("issue_number"),
                                "issue_url": res.get("issue_url"),
                            },
                        )
                        updated = self.approval_store.get(action_id)
                        if self._notifier.slack is not None and channel_id and message_ts and updated:
                            self._notifier.slack.chat_update(
                                channel=channel_id,
                                ts=message_ts,
                                blocks=build_decided_card(updated),
                                text=f"GitHub Issue created: {res.get('issue_url', '')}",
                            )
                    except Exception as exc:  # noqa: BLE001
                        self._audit(
                            "github_issue_failed",
                            {"user": user_id, "action_id": action_id, "error": str(exc)},
                        )
                        if self._notifier.slack is not None and channel_id and message_ts:
                            self._notifier.slack.chat_update(
                                channel=channel_id,
                                ts=message_ts,
                                blocks=build_approved_card(record, token=tok),
                                text=f"Approved (issue creation failed, tap Execute now to retry): {exc}",
                            )
                            self._notifier.send_text(
                                "slack",
                                channel_id,
                                f":warning: Gagal membuat GitHub Issue untuk `{action_id}`: `{exc}`. Periksa token lalu klik *Execute now* untuk coba lagi.",
                                thread_ts=message_ts,
                            )

                schedule_bg(_exec_issue)
                return 200, {"ok": True, "status": "approved_executing_issue", "action_id": action_id}

            if self._notifier.slack is not None and channel_id and message_ts:
                schedule_bg(
                    self._notifier.slack.chat_update,
                    channel=channel_id,
                    ts=message_ts,
                    blocks=build_approved_card(record, token=tok),
                    text=f"Approved: {record['summary']}",
                )
            return 200, {"ok": True, "status": "approved", "action_id": action_id}

        if action_name == "deny_action":
            record = self.approval_store.deny(action_id, user_id)
            self._audit("approval_denied", {"user": user_id, "action_id": action_id})
            if self._notifier.slack is not None and channel_id and message_ts:
                schedule_bg(
                    self._notifier.slack.chat_update,
                    channel=channel_id,
                    ts=message_ts,
                    blocks=build_decided_card(record),
                    text=f"Denied: {record['summary']}",
                )
            return 200, {"ok": True, "status": "denied", "action_id": action_id}

        if action_name == "execute_action":
            def _exec():
                execute_action(
                    action_id,
                    self.approval_store,
                    allowed_binaries=self.settings.allowed_binaries,
                    settings=self.settings,
                )
                updated = self.approval_store.get(action_id)
                if self._notifier.slack is not None and channel_id and message_ts and updated:
                    self._notifier.slack.chat_update(
                        channel=channel_id,
                        ts=message_ts,
                        blocks=build_decided_card(updated),
                        text=f"Executed: {updated['summary']}",
                    )

            schedule_bg(_exec)
            return 200, {"ok": True, "status": "executing", "action_id": action_id}

        return 200, {"ok": True}

    # ------------------------------------------------------------------
    # Telegram Bot Webhook
    # ------------------------------------------------------------------

    def _handle_telegram_callback(self, callback: dict, schedule_bg) -> tuple[int, dict]:
        cb_id = str(callback.get("id") or "")
        from_user = str((callback.get("from") or {}).get("id") or "")
        message = callback.get("message") or {}
        chat_id = str((message.get("chat") or {}).get("id") or "")
        message_id = message.get("message_id")

        expected_approver = str(
            getattr(self.settings, "approver_telegram_user_id", "")
            or getattr(self.settings, "telegram_chat_id", "")
            or ""
        ).strip()
        if expected_approver and from_user != expected_approver:
            if self._notifier.telegram is not None and cb_id:
                schedule_bg(
                    self._notifier.telegram.answer_callback_query,
                    cb_id,
                    text="Only the configured approver can decide on this action.",
                    show_alert=True,
                )
            return 200, {"ok": True, "denied_user": from_user}

        try:
            decision, raw_token = parse_telegram_callback_data(callback.get("data", ""))
            action_id = self.tokens.resolve_compact(raw_token)
        except (ValueError, TokenError) as exc:
            self._audit("telegram_token_refused", {"user": from_user, "error": str(exc)})
            if self._notifier.telegram is not None and cb_id:
                schedule_bg(
                    self._notifier.telegram.answer_callback_query,
                    cb_id,
                    text=f"Refused: {exc}",
                    show_alert=True,
                )
            return 200, {"ok": False, "error": str(exc)}

        if decision == "approve":
            record = self.approval_store.approve(action_id, from_user)
            self._audit("approval_granted", {"user": from_user, "action_id": action_id})
            compact = self.tokens.create_compact(action_id) if self.tokens.enabled else None
            kb = build_telegram_approval_keyboard(
                record, compact_token=compact, stage="approved"
            )
            if self._notifier.telegram is not None:
                if cb_id:
                    schedule_bg(
                        self._notifier.telegram.answer_callback_query,
                        cb_id,
                        text="Approved",
                    )
                if chat_id and message_id:
                    schedule_bg(
                        self._notifier.telegram.edit_message_text,
                        chat_id,
                        message_id,
                        f"Approved by {from_user}: {record['summary']}",
                        reply_markup=kb,
                    )
            return 200, {"ok": True, "status": "approved", "action_id": action_id}

        if decision == "deny":
            record = self.approval_store.deny(action_id, from_user)
            self._audit("approval_denied", {"user": from_user, "action_id": action_id})
            if self._notifier.telegram is not None:
                if cb_id:
                    schedule_bg(
                        self._notifier.telegram.answer_callback_query,
                        cb_id,
                        text="Denied",
                    )
                if chat_id and message_id:
                    schedule_bg(
                        self._notifier.telegram.edit_message_text,
                        chat_id,
                        message_id,
                        f"Denied by {from_user}: {record['summary']}",
                    )
            return 200, {"ok": True, "status": "denied", "action_id": action_id}

        # execute
        def _exec():
            res = execute_action(
                action_id,
                self.approval_store,
                allowed_binaries=self.settings.allowed_binaries,
            )
            if self._notifier.telegram is not None and chat_id and message_id:
                self._notifier.telegram.edit_message_text(
                    chat_id,
                    message_id,
                    f"Executed action {action_id} (rc={res.get('returncode')}).",
                )

        if self._notifier.telegram is not None and cb_id:
            schedule_bg(
                self._notifier.telegram.answer_callback_query,
                cb_id,
                text="Executing...",
            )
        schedule_bg(_exec)
        return 200, {"ok": True, "status": "executing", "action_id": action_id}

    def handle_telegram_update(
        self, headers: dict, update: dict, schedule_bg
    ) -> tuple[int, dict]:
        """Handle incoming Telegram Bot webhook updates."""
        secret_hdr = _get_header(headers, "X-Telegram-Bot-Api-Secret-Token")
        if not verify_telegram_secret(
            getattr(self.settings, "telegram_webhook_secret", ""), secret_hdr
        ):
            return 401, {"ok": False, "error": "invalid telegram secret token"}

        update_id = update.get("update_id")
        if update_id is not None and not self._claim_event(f"tg:{update_id}"):
            return 200, {"ok": True, "duplicate": True, "update_id": update_id}

        if "callback_query" in update and update["callback_query"]:
            return self._handle_telegram_callback(update["callback_query"], schedule_bg)

        message = update.get("message") or update.get("edited_message") or {}
        text = str(message.get("text") or "").strip()
        if not text:
            return 200, {"ok": True, "ignored": "no_text"}

        chat = message.get("chat") or {}
        chat_id = str(chat.get("id") or "")
        chat_type = str(chat.get("type") or "")
        message_id = message.get("message_id")
        user_id = str((message.get("from") or {}).get("id") or chat_id)
        reply_to = (message.get("reply_to_message") or {}).get("message_id")

        allowed_chats = getattr(self.settings, "allowed_telegram_chat_ids", []) or []
        if allowed_chats and chat_id not in {str(c) for c in allowed_chats}:
            return 200, {"ok": True, "ignored": "chat_not_allowed"}

        sessions = self.session_store
        active_session = (
            sessions.resolve_session(
                "telegram",
                chat_id,
                reply_to_message_id=reply_to,
                allow_active_chat_fallback=(chat_type == "private"),
            )
            if sessions is not None
            else None
        )

        lang = detect_language(text)
        if active_session is not None and is_session_close_command(text):
            sessions.close_session(
                active_session["session_id"], platform="telegram", channel_id=chat_id
            )
            closed_msg = (
                "Sesi investigasi ditutup."
                if lang == "id"
                else "Investigation session closed."
            )
            schedule_bg(
                self._notifier.send_text,
                "telegram",
                chat_id,
                closed_msg,
                reply_to_message_id=message_id,
            )
            return 200, {
                "ok": True,
                "session_closed": True,
                "session_id": active_session["session_id"],
            }

        intent = classify_intent(text)
        # Don't pull bare greetings or /start into an unrelated active session unless
        # the user explicitly replied to an investigation message.
        has_active_session = (
            active_session is not None
            and (
                reply_to is not None
                or (
                    intent != "greeting"
                    and text.lower() not in {"/start", "help", "bantuan"}
                )
            )
        )

        enqueue, reason = should_enqueue_crew(
            text,
            intent,
            crew_enabled=bool(getattr(self.settings, "crew_enabled", False)),
            has_active_session=has_active_session,
        )

        if enqueue:
            allowed, count, limit = self._check_crew_rate_limit("telegram", chat_id)
            if not allowed:
                self._audit(
                    "crew_rate_limited",
                    {"platform": "telegram", "channel": chat_id, "count": count, "limit": limit},
                )
                schedule_bg(
                    self._notifier.send_text,
                    "telegram",
                    chat_id,
                    self._rate_limit_text(lang, limit),
                    reply_to_message_id=message_id,
                )
                return 200, {"ok": True, "rate_limited": True, "count": count, "limit": limit}

            session_id = (
                active_session["session_id"]
                if has_active_session and active_session is not None
                else make_telegram_session_id(chat_id, message_id or uuid.uuid4().hex[:8])
            )
            is_followup = has_active_session and active_session is not None
            if sessions is not None and message_id is not None:
                sessions.bind_message(
                    "telegram",
                    chat_id,
                    message_id,
                    session_id,
                    set_active_chat=(chat_type == "private"),
                    ttl_seconds=getattr(self.settings, "session_ttl_seconds", 86400),
                )
            payload = OpsJobPayload(
                job_id=uuid.uuid4().hex[:16],
                event_id=f"tg:{update_id if update_id is not None else message_id}",
                platform="telegram",
                channel_id=chat_id,
                thread_ts=str(reply_to or message_id or ""),
                user_id=user_id,
                text=text,
                intent=intent,
                lang=lang,
                service_hint=extract_service_hint(text),
                order_id=extract_order_id(text),
                session_id=session_id,
                is_followup=is_followup,
                prior_context=format_session_context(active_session if is_followup else None),
                reply_to_message_id=str(message_id) if message_id is not None else None,
                chat_type=chat_type,
            )
            self._dispatch_crew_job(payload, schedule_bg)
            self._audit(
                "crew_job_queued",
                {
                    "platform": "telegram",
                    "channel": chat_id,
                    "job_id": payload.job_id,
                    "session_id": session_id,
                    "followup": is_followup,
                    "reason": reason,
                },
            )
            schedule_bg(
                self._notifier.send_text,
                "telegram",
                chat_id,
                self._ack_text(lang, is_followup, payload.job_id, intent=intent),
                reply_to_message_id=message_id,
            )
            return 200, {
                "ok": True,
                "queued": True,
                "job_id": payload.job_id,
                "session_id": session_id,
                "followup": is_followup,
            }

        schedule_bg(
            self._run_rag_turn_and_reply,
            platform="telegram",
            channel_id=chat_id,
            thread_ts=f"tg:{chat_id}:{reply_to or message_id or 'root'}",
            user_id=user_id,
            text=text,
            reply_to_message_id=message_id,
        )
        return 200, {"ok": True, "routed": "rag_fast_path"}

    # ------------------------------------------------------------------
    # Inbound Error Log Router & Automatic RCA
    # ------------------------------------------------------------------

    def _set_log_thread(
        self,
        group_key: str,
        *,
        channel_id: str,
        thread_ts: str,
        job_id: str = "",
        fingerprint: str = "",
        ttl_seconds: int = 1800,
    ) -> None:
        if not group_key or not thread_ts:
            return
        record = {
            "channel_id": channel_id,
            "thread_ts": thread_ts,
            "job_id": job_id,
            "fingerprint": fingerprint,
        }
        self._local_log_threads[group_key] = record
        store = self.state_store
        if store is not None and hasattr(store, "set_log_thread"):
            try:
                store.set_log_thread(
                    group_key,
                    channel_id=channel_id,
                    thread_ts=thread_ts,
                    job_id=job_id,
                    fingerprint=fingerprint,
                    ttl_seconds=ttl_seconds,
                )
            except Exception:  # noqa: BLE001
                pass

    def _get_log_thread(self, group_key: str) -> dict | None:
        if not group_key:
            return None
        store = self.state_store
        if store is not None and hasattr(store, "get_log_thread"):
            try:
                found = store.get_log_thread(group_key)
                if found:
                    return found
            except Exception:  # noqa: BLE001
                pass
        return self._local_log_threads.get(group_key)

    def _append_log_to_thread(
        self,
        *,
        event: LogAlertEvent,
        channel_id: str,
        trace_group_key: str,
        fingerprint: str,
        max_wait_seconds: float = 2.0,
    ) -> None:
        """Post additional log entries for the same error trace inside the parent thread."""
        fp_group_key = f"fp:{channel_id}:{fingerprint}"
        binding = self._get_log_thread(trace_group_key) or self._get_log_thread(fp_group_key)
        deadline = time.monotonic() + max(0.0, max_wait_seconds)
        while binding is None and time.monotonic() < deadline:
            time.sleep(0.15)
            binding = self._get_log_thread(trace_group_key) or self._get_log_thread(fp_group_key)

        if not binding or not binding.get("thread_ts"):
            self._audit(
                "log_alert_grouped_no_parent_thread",
                {
                    "service": event.service,
                    "channel": channel_id,
                    "trace_id": event.trace_id,
                    "fingerprint": fingerprint,
                },
            )
            return

        parent_ts = str(binding["thread_ts"])
        parent_channel = str(binding.get("channel_id") or channel_id)
        reply_text = build_related_log_reply(event)
        self._notifier.send_text(
            "slack",
            parent_channel,
            reply_text,
            thread_ts=parent_ts,
        )
        self._audit(
            "log_alert_grouped_in_thread",
            {
                "service": event.service,
                "channel": parent_channel,
                "thread": parent_ts,
                "trace_id": event.trace_id,
                "fingerprint": fingerprint,
            },
        )

    def _process_log_alert(
        self,
        *,
        event: LogAlertEvent,
        channel_id: str,
        job_id: str,
        fingerprint: str,
        run_rca: bool = True,
    ) -> None:
        """Post error alert to Slack, then investigate root cause & post RCA in-thread."""
        if getattr(self.settings, "gcp_project_id", "") or getattr(self.settings, "git_token", ""):
            attach_deploy_correlation(event, self.settings)

        matched_rca: dict | None = None
        if run_rca and not event.force and hasattr(self.incident_store, "find_matching_rca"):
            try:
                lookback_hours = max(1, int(getattr(self.settings, "rca_memory_hours", 24)))
                matched_rca = self.incident_store.find_matching_rca(
                    event,
                    fingerprint=fingerprint,
                    lookback_hours=lookback_hours,
                )
            except Exception:  # noqa: BLE001 - memory lookup must never block alerting
                matched_rca = None

        will_generate_rca = bool(run_rca and matched_rca is None)
        blocks = build_log_alert_blocks(event, job_id, auto_rca=will_generate_rca)
        fallback = f"[{event.level}] {event.service}: {event.message[:200]}"
        alert_ts = self._notifier.send_blocks(
            "slack",
            channel_id,
            fallback,
            blocks,
        )
        thread_ts = str(alert_ts or "")
        if thread_ts:
            thread_ttl = max(
                1800,
                int(getattr(self.settings, "log_alert_dedup_seconds", 300)),
            )
            if event.trace_id:
                self._set_log_thread(
                    f"trace:{channel_id}:{event.service}:{event.trace_id}",
                    channel_id=channel_id,
                    thread_ts=thread_ts,
                    job_id=job_id,
                    fingerprint=fingerprint,
                    ttl_seconds=thread_ttl,
                )
            self._set_log_thread(
                f"fp:{channel_id}:{fingerprint}",
                channel_id=channel_id,
                thread_ts=thread_ts,
                job_id=job_id,
                fingerprint=fingerprint,
                ttl_seconds=thread_ttl,
            )
        session_id = (
            make_slack_session_id(channel_id, thread_ts)
            if thread_ts
            else f"log:{channel_id}:{job_id}"
        )
        try:
            self.incident_store.record_alert(
                event,
                job_id=job_id,
                fingerprint=fingerprint,
                channel_id=channel_id,
                thread_ts=thread_ts,
                rca_status=(
                    "reused"
                    if matched_rca is not None
                    else ("pending" if run_rca else "skipped")
                ),
            )
        except Exception:  # noqa: BLE001 - alert persistence must not block RCA
            pass

        if matched_rca is not None:
            updated_match = matched_rca
            try:
                matched_fp = str(matched_rca.get("fingerprint") or "").strip()
                if matched_fp and hasattr(self.incident_store, "record_duplicate_hit"):
                    hit = self.incident_store.record_duplicate_hit(matched_fp)
                    if isinstance(hit, dict):
                        updated_match = hit
            except Exception:  # noqa: BLE001
                pass
            reused_reply = build_reused_rca_reply(updated_match, event)
            self._notifier.send_text(
                "slack",
                channel_id,
                reused_reply,
                thread_ts=thread_ts or None,
            )
            self._audit(
                "log_alert_rca_reused",
                {
                    "job_id": job_id,
                    "matched_job_id": updated_match.get("job_id") or updated_match.get("id"),
                    "service": event.service,
                    "channel": channel_id,
                    "thread": thread_ts,
                    "fingerprint": fingerprint,
                },
            )
            return

        if not run_rca:
            self._audit(
                "log_alert_rca_skipped",
                {
                    "job_id": job_id,
                    "service": event.service,
                    "channel": channel_id,
                    "fingerprint": fingerprint,
                    "reason": "rate_limit",
                },
            )
            return

        if getattr(self.settings, "crew_enabled", False):
            payload = OpsJobPayload(
                job_id=job_id,
                event_id=event.event_id or f"log:{fingerprint}",
                platform="slack",
                channel_id=channel_id,
                thread_ts=thread_ts,
                user_id="log-router",
                text=build_rca_query(event),
                intent="incident_investigation",
                lang="id",
                service_hint=event.service,
                order_id=event.order_id,
                session_id=session_id,
                is_followup=False,
            )
            mode = getattr(self.settings, "crew_execution_mode", "rq") or "rq"
            if mode == "inline" and self._queue is None:
                from worker import process_ops_job

                try:
                    process_ops_job(
                        payload.to_dict(),
                        settings=self.settings,
                        state_store=self.state_store,
                        session_store=self.session_store,
                        incident_store=self.incident_store,
                        notifier=self._notifier,
                        notify_on_error=False,
                    )
                    return
                except Exception as exc:  # noqa: BLE001 - fall back to fast Gemini RCA
                    self._audit(
                        "log_alert_crew_fallback",
                        {
                            "job_id": job_id,
                            "service": event.service,
                            "error": str(exc)[:300],
                        },
                    )
            else:
                enqueue_ops_job(
                    payload,
                    self.settings,
                    queue=self._queue,
                    state_store=self.state_store,
                )
                return

        # Fast-path Gemini + KB RCA fallback when CrewAI is disabled or failed.
        try:
            report = generate_fallback_rca(event, self._get_llm(), self.settings)
            self._notifier.send_advisory_report(
                "slack",
                channel_id,
                report,
                job_id,
                thread_ts=thread_ts or None,
                turn_number=1,
            )
            try:
                self.incident_store.record_rca_result(
                    job_id,
                    report,
                    service=event.service,
                    channel_id=channel_id,
                    thread_ts=thread_ts,
                    source="log_router_fallback",
                )
            except Exception:  # noqa: BLE001
                pass
            self._audit(
                "crew_job_completed",
                {
                    "job_id": job_id,
                    "platform": "slack",
                    "channel": channel_id,
                    "session_id": session_id,
                    "turn": 1,
                    "severity": report.severity,
                    "total_tokens": report.total_tokens,
                    "prompt_tokens": report.prompt_tokens,
                    "completion_tokens": report.completion_tokens,
                    "cost_usd": report.cost_usd,
                    "latency_ms": report.latency_ms,
                    "model": report.model,
                    "source": "log_router_fallback",
                },
            )
        except Exception as exc:  # noqa: BLE001
            self._audit(
                "log_alert_rca_failed",
                {
                    "job_id": job_id,
                    "service": event.service,
                    "channel": channel_id,
                    "error": str(exc)[:300],
                },
            )
            self._notifier.send_text(
                "slack",
                channel_id,
                f"Gagal menyusun RCA otomatis untuk job `{job_id}`: {exc}",
                thread_ts=thread_ts or None,
            )

    def handle_log_alert(
        self,
        headers: dict,
        payload_data: dict,
        schedule_bg,
        *,
        query_token: str = "",
    ) -> tuple[int, dict]:
        """Handle ``POST /webhooks/logs`` error ingestion, Slack alert, and auto-RCA."""
        if not verify_log_webhook_secret(
            getattr(self.settings, "log_webhook_secret", ""),
            headers,
            query_token=query_token,
        ):
            return 401, {"ok": False, "error": "invalid log webhook secret"}

        try:
            event = parse_log_alert_payload(payload_data)
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}

        if not is_actionable_error(event):
            return 200, {
                "ok": True,
                "ignored": "below_severity_threshold",
                "level": event.level,
            }

        target_channel = (
            event.channel_id
            or getattr(self.settings, "incident_channel_id", "")
            or getattr(self.settings, "client_channel_id", "")
        )
        if not target_channel:
            return 400, {"ok": False, "error": "no target Slack channel configured"}

        if event.event_id and not self._claim_event(f"log_evt:{event.event_id}"):
            return 200, {
                "ok": True,
                "duplicate": True,
                "reason": "event_id",
                "event_id": event.event_id,
            }

        fingerprint = compute_error_fingerprint(event)
        dedup_ttl = max(
            10, int(getattr(self.settings, "log_alert_dedup_seconds", 300))
        )

        # Group multiple log entries from the same request/error trace into 1 Slack thread.
        if event.trace_id and not event.force:
            trace_group_key = f"trace:{target_channel}:{event.service}:{event.trace_id}"
            trace_claim_key = f"log_trace:{trace_group_key}"
            if self.state_store is not None:
                is_first_in_trace = self.state_store.claim_event(
                    trace_claim_key, ttl_seconds=max(dedup_ttl, 1800)
                )
            else:
                is_first_in_trace = trace_claim_key not in self._local_log_claims
                self._local_log_claims.add(trace_claim_key)

            if not is_first_in_trace:
                schedule_bg(
                    self._append_log_to_thread,
                    event=event,
                    channel_id=target_channel,
                    trace_group_key=trace_group_key,
                    fingerprint=fingerprint,
                )
                return 202, {
                    "ok": True,
                    "grouped": True,
                    "reason": "trace_id_thread",
                    "trace_id": event.trace_id,
                    "fingerprint": fingerprint,
                }

        if not event.force and self.state_store is not None:
            if not self.state_store.claim_event(
                f"log_fp:{fingerprint}", ttl_seconds=dedup_ttl
            ):
                try:
                    self.incident_store.record_duplicate_hit(fingerprint)
                except Exception:  # noqa: BLE001
                    pass
                self._audit(
                    "log_alert_deduplicated",
                    {
                        "service": event.service,
                        "level": event.level,
                        "fingerprint": fingerprint,
                    },
                )
                return 200, {
                    "ok": True,
                    "duplicate": True,
                    "reason": "fingerprint_cooldown",
                    "fingerprint": fingerprint,
                }

        allowed, count, limit = self._check_crew_rate_limit("log_alert", target_channel)
        job_id = f"rca-{uuid.uuid4().hex[:10]}"

        try:
            self.incident_store.record_alert(
                event,
                job_id=job_id,
                fingerprint=fingerprint,
                channel_id=target_channel,
                rca_status="pending" if allowed else "skipped",
            )
        except Exception:  # noqa: BLE001
            pass

        self._audit(
            "log_alert_received",
            {
                "job_id": job_id,
                "service": event.service,
                "level": event.level,
                "endpoint": event.endpoint,
                "status_code": event.status_code,
                "source": event.source,
                "channel": target_channel,
                "fingerprint": fingerprint,
                "auto_rca": allowed,
                "hourly_count": count,
                "hourly_limit": limit,
            },
        )

        schedule_bg(
            self._process_log_alert,
            event=event,
            channel_id=target_channel,
            job_id=job_id,
            fingerprint=fingerprint,
            run_rca=allowed,
        )
        return 202, {
            "ok": True,
            "accepted": True,
            "job_id": job_id,
            "channel_id": target_channel,
            "service": event.service,
            "level": event.level,
            "fingerprint": fingerprint,
            "auto_rca": allowed,
        }

    # ------------------------------------------------------------------
    # Cloud Build post-deploy notifications (Watch Tower + client threads)
    # ------------------------------------------------------------------

    def _allowed_deploy_channels(self, watch_tower_channel: str) -> set[str]:
        allowed: set[str] = set()
        for attr in (
            "client_channel_id",
            "watch_tower_channel_id",
            "devops_channel_id",
            "audit_channel_id",
            "incident_channel_id",
        ):
            val = str(getattr(self.settings, attr, "") or "").strip()
            if val:
                allowed.add(val)
        if watch_tower_channel:
            allowed.add(watch_tower_channel)
        return allowed

    def _deliver_deploy_notify(
        self,
        *,
        event: DeployNotifyEvent,
        watch_tower_channel: str,
        client_threads: list[tuple[str, str]],
    ) -> None:
        if not event.commit_message or not event.version or not event.changelog:
            try:
                enrich_deploy_event_from_github(event, settings=self.settings)
            except Exception:  # noqa: BLE001
                pass

        # Re-evaluate client threads in case GitHub commit enrichment uncovered Slack-Thread trailers.
        allowed_channels = self._allowed_deploy_channels(watch_tower_channel)
        resolved_threads = list(client_threads)
        if event.status == "success":
            seen = set(resolved_threads)
            for ch, ts in event.slack_threads:
                if (ch, ts) not in seen and (not allowed_channels or ch in allowed_channels):
                    seen.add((ch, ts))
                    resolved_threads.append((ch, ts))

        replied: list[tuple[str, str]] = []
        if event.status == "success" and resolved_threads:
            client_text = build_client_reply_text(event)
            for ch, ts in resolved_threads:
                try:
                    self._notifier.send_text("slack", ch, client_text, thread_ts=ts)
                    replied.append((ch, ts))
                except Exception:  # noqa: BLE001
                    pass

        if watch_tower_channel:
            fallback, blocks = build_watch_tower_blocks(event, replied_threads=replied)
            try:
                self._notifier.send_blocks("slack", watch_tower_channel, fallback, blocks)
            except Exception:  # noqa: BLE001
                pass

    def handle_deploy_notify(
        self,
        headers: dict,
        payload: dict,
        schedule_bg,
        *,
        query_token: str = "",
    ) -> tuple[int, dict]:
        """Handle Cloud Build post-deploy notification webhook (``POST /webhooks/deploy-notify``)."""
        expected_secret = (
            getattr(self.settings, "deploy_webhook_secret", "")
            or getattr(self.settings, "log_webhook_secret", "")
        )
        if not verify_deploy_webhook_secret(
            expected_secret, headers, query_token=query_token
        ):
            return 401, {"ok": False, "error": "invalid deploy webhook secret"}

        event = parse_deploy_notify_payload(payload)
        watch_tower_channel = (
            getattr(self.settings, "watch_tower_channel_id", "")
            or getattr(self.settings, "devops_channel_id", "")
            or getattr(self.settings, "audit_channel_id", "")
            or getattr(self.settings, "incident_channel_id", "")
        )

        allowed_channels = self._allowed_deploy_channels(watch_tower_channel)
        client_threads: list[tuple[str, str]] = []
        skipped_threads: list[str] = []
        if event.status == "success":
            for ch, ts in event.slack_threads:
                if not allowed_channels or ch in allowed_channels:
                    client_threads.append((ch, ts))
                else:
                    skipped_threads.append(f"{ch}/{ts}")

        if not watch_tower_channel and not client_threads:
            return 400, {"ok": False, "error": "no target Slack channel configured"}

        if event.build_id and not self._claim_event(f"deploy_notify:{event.build_id}:{event.status}"):
            return 200, {
                "ok": True,
                "duplicate": True,
                "build_id": event.build_id,
            }

        self._audit(
            "deploy_notify_received",
            {
                "service": event.service,
                "repo": event.repo,
                "branch": event.branch,
                "version": event.version,
                "bump": event.bump,
                "status": event.status,
                "commit_sha": event.commit_sha,
                "build_id": event.build_id,
                "watch_tower_channel": watch_tower_channel,
                "client_threads": [f"{c}/{t}" for c, t in client_threads],
                "skipped_threads": skipped_threads,
            },
        )

        schedule_bg(
            self._deliver_deploy_notify,
            event=event,
            watch_tower_channel=watch_tower_channel,
            client_threads=client_threads,
        )

        return 202, {
            "ok": True,
            "accepted": True,
            "service": event.service,
            "version": event.version,
            "status": event.status,
            "watch_tower_channel": watch_tower_channel,
            "client_threads": [f"{c}/{t}" for c, t in client_threads],
            "skipped_threads": skipped_threads,
        }
