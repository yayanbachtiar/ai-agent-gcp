"""Unified Slack & Telegram outbound notifier for Cloud Run and the Worker."""

from __future__ import annotations

import re

from .approvals import build_advisory_report_blocks, build_approval_card
from .telegram import (
    TelegramError,
    build_telegram_approval_keyboard,
    build_telegram_approval_message,
    format_telegram_advisory_report,
    notifier_from_settings,
)


def _extract_slack_ts(resp) -> str | None:
    """Extract message ``ts`` from a dict or ``slack_sdk`` ``SlackResponse``."""
    if resp is None:
        return None
    if hasattr(resp, "get"):
        ts = resp.get("ts")
        if ts:
            return str(ts)
    data = getattr(resp, "data", None)
    if isinstance(data, dict) and data.get("ts"):
        return str(data["ts"])
    return None


def _extract_slack_message_text(msg: dict) -> str:
    """Extract readable text from a Slack message including Block Kit & attachments."""
    parts: list[str] = []
    blocks = msg.get("blocks") or []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        btype = block.get("type", "")
        if btype in ("header", "section"):
            text_obj = block.get("text")
            if isinstance(text_obj, dict) and text_obj.get("text"):
                parts.append(str(text_obj["text"]).strip())
            for field in block.get("fields") or []:
                if isinstance(field, dict) and field.get("text"):
                    parts.append(str(field["text"]).strip())
        elif btype == "context":
            ctx_bits = [
                str(el["text"]).strip()
                for el in (block.get("elements") or [])
                if isinstance(el, dict) and el.get("text")
            ]
            if ctx_bits:
                parts.append(" | ".join(ctx_bits))

    for att in msg.get("attachments") or []:
        if not isinstance(att, dict):
            continue
        for key in ("pretext", "title", "text", "fallback"):
            val = str(att.get(key) or "").strip()
            if val and val not in parts:
                parts.append(val)

    raw_text = str(msg.get("text") or "").strip()
    if raw_text and not parts:
        parts.append(raw_text)
    return "\n".join(p for p in parts if p).strip()


def fetch_slack_thread_context(
    slack_client,
    channel_id: str,
    thread_ts: str,
    *,
    current_ts: str | None = None,
    limit: int = 15,
    max_chars: int = 4000,
) -> str:
    """Fetch and format prior messages in a Slack thread for LLM context.

    Returns an empty string when *slack_client* is unavailable, the thread has
    no prior messages, or Slack returns an error (never raises).
    """
    if slack_client is None or not channel_id or not thread_ts or thread_ts == "no-ts":
        return ""
    if not hasattr(slack_client, "conversations_replies"):
        return ""
    try:
        resp = slack_client.conversations_replies(
            channel=channel_id,
            ts=thread_ts,
            limit=max(2, min(50, int(limit))),
        )
    except Exception:  # noqa: BLE001 - best-effort context enrichment
        return ""

    messages = None
    if hasattr(resp, "get"):
        messages = resp.get("messages")
    if messages is None:
        data = getattr(resp, "data", None)
        if isinstance(data, dict):
            messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        return ""

    entries: list[str] = []
    cur_ts = str(current_ts or "").strip()
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        ts = str(msg.get("ts") or "").strip()
        if cur_ts and ts == cur_ts:
            continue
        body = _extract_slack_message_text(msg)
        if not body:
            continue
        is_bot = bool(msg.get("bot_id") or msg.get("subtype") == "bot_message")
        speaker = "Bot/Alert" if is_bot else f"User {msg.get('user', '?')}"
        label = f"{speaker} (parent)" if idx == 0 else speaker
        entries.append(f"[{label}]\n{body}")

    if not entries:
        return ""

    header = "Slack thread context (messages earlier in this thread):"
    body_text = "\n\n".join(entries)
    if len(body_text) > max_chars:
        # Preserve the parent message (usually the error alert) + latest replies.
        parent = entries[0]
        if len(parent) >= max_chars - 100:
            body_text = parent[: max_chars - 3] + "..."
        else:
            remaining = max_chars - len(parent) - 24
            tail = "\n\n".join(entries[1:])
            if len(tail) > remaining:
                tail = "...\n" + tail[-remaining:]
            body_text = f"{parent}\n\n{tail}"
    return f"{header}\n{body_text}"


class PlatformNotifier:
    """Delivers text, 4-part advisory reports, and approval cards to Slack or Telegram."""

    def __init__(self, settings, slack_client=None, telegram_notifier=None):
        self.settings = settings
        self._slack_client = slack_client
        self._telegram = telegram_notifier

    @property
    def slack(self):
        if self._slack_client is not None:
            return self._slack_client
        token = getattr(self.settings, "slack_bot_token", "")
        if not token:
            return None
        from slack_sdk import WebClient

        self._slack_client = WebClient(token=token)
        return self._slack_client

    @property
    def telegram(self):
        if self._telegram is not None:
            return self._telegram
        self._telegram = notifier_from_settings(self.settings)
        return self._telegram

    def send_text(
        self,
        platform: str,
        channel_id: str,
        text: str,
        *,
        thread_ts: str | None = None,
        reply_to_message_id: str | int | None = None,
    ) -> str | None:
        """Send a plain text message and return the sent message ID/ts if available."""
        if platform == "slack":
            if self.slack is None:
                return None
            formatted = re.sub(r"\*\*(.+?)\*\*", r"*\1*", text or "")
            formatted = re.sub(r"(?m)^#{1,4}\s+(.+)$", r"*\1*", formatted)
            kwargs: dict = {"channel": channel_id, "text": formatted}
            if thread_ts and thread_ts != "no-ts":
                kwargs["thread_ts"] = thread_ts
            resp = self.slack.chat_postMessage(**kwargs)
            return _extract_slack_ts(resp)

        if platform == "telegram":
            if self.telegram is None:
                return None
            try:
                resp = self.telegram.send_message(
                    text,
                    chat_id=channel_id,
                    reply_to_message_id=reply_to_message_id,
                )
            except TelegramError:
                return None
            msg = (resp.get("result") or {}) if isinstance(resp, dict) else {}
            msg_id = msg.get("message_id")
            return str(msg_id) if msg_id is not None else None

        return None

    def send_blocks(
        self,
        platform: str,
        channel_id: str,
        text: str,
        blocks: list[dict],
        *,
        thread_ts: str | None = None,
    ) -> str | None:
        """Send a Slack Block Kit message and return its message ts if available."""
        if platform == "slack":
            if self.slack is None:
                return None
            kwargs: dict = {"channel": channel_id, "text": text, "blocks": blocks}
            if thread_ts and thread_ts != "no-ts":
                kwargs["thread_ts"] = thread_ts
            resp = self.slack.chat_postMessage(**kwargs)
            return _extract_slack_ts(resp)
        return self.send_text(platform, channel_id, text, thread_ts=thread_ts)

    def send_advisory_report(
        self,
        platform: str,
        channel_id: str,
        report,
        job_id: str,
        *,
        thread_ts: str | None = None,
        reply_to_message_id: str | int | None = None,
        turn_number: int = 1,
    ) -> str | None:
        """Post the 4-part read-only advisory report and return the sent message ID/ts."""
        if platform == "slack":
            if self.slack is None:
                return None
            blocks = build_advisory_report_blocks(report, job_id, turn_number=turn_number)
            data = report.to_dict() if hasattr(report, "to_dict") else dict(report)
            fallback = f"Ops Advisory Report (Turn {turn_number}): {data.get('summary_and_impact', '')[:200]}"
            kwargs: dict = {"channel": channel_id, "text": fallback, "blocks": blocks}
            if thread_ts and thread_ts != "no-ts":
                kwargs["thread_ts"] = thread_ts
            resp = self.slack.chat_postMessage(**kwargs)
            return _extract_slack_ts(resp)

        if platform == "telegram":
            if self.telegram is None:
                return None
            text = format_telegram_advisory_report(report, job_id, turn_number=turn_number)
            resp = self.telegram.send_message(
                text,
                chat_id=channel_id,
                reply_to_message_id=reply_to_message_id,
            )
            msg = (resp.get("result") or {}) if isinstance(resp, dict) else {}
            msg_id = msg.get("message_id")
            return str(msg_id) if msg_id is not None else None

        return None

    def send_approval_request(
        self,
        platform: str,
        channel_id: str,
        action: dict,
        *,
        thread_ts: str | None = None,
        tokens=None,
        ttl_seconds: int | None = None,
    ) -> str | None:
        """Post an interactive HITL approval card (used by Phase 1-3 operational actions)."""
        if ttl_seconds is None:
            if action.get("action") == "create_github_issue":
                ttl_seconds = getattr(
                    self.settings, "github_issue_approval_ttl_seconds", 604800
                )
            else:
                ttl_seconds = getattr(self.settings, "approval_ttl_seconds", 3600)

        if platform == "slack":
            if self.slack is None:
                return None
            token = (
                tokens.create(action["id"], ttl_seconds=ttl_seconds)
                if tokens and tokens.enabled
                else None
            )
            blocks = build_approval_card(action, token=token)
            kwargs: dict = {
                "channel": channel_id,
                "text": f"Approval requested: {action.get('summary', '')}",
                "blocks": blocks,
            }
            if thread_ts and thread_ts != "no-ts":
                kwargs["thread_ts"] = thread_ts
            resp = self.slack.chat_postMessage(**kwargs)
            return _extract_slack_ts(resp)

        if platform == "telegram":
            if self.telegram is None:
                return None
            compact = (
                tokens.create_compact(action["id"], ttl_seconds=ttl_seconds)
                if tokens and tokens.enabled
                else None
            )
            text = build_telegram_approval_message(action)
            kb = build_telegram_approval_keyboard(action, compact_token=compact)
            resp = self.telegram.send_message(
                text, chat_id=channel_id, reply_markup=kb
            )
            msg = (resp.get("result") or {}) if isinstance(resp, dict) else {}
            msg_id = msg.get("message_id")
            return str(msg_id) if msg_id is not None else None

        return None
