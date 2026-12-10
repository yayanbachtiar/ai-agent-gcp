"""Telegram notifier for handoffs (escalations + task requests).

Replaces the Trello integration: when the agent cannot answer from the docs,
or when a client posts a request, it sends a short handoff message to the
approver's Telegram chat instead of creating a Trello card.

Stdlib only (urllib). The bot token is a secret: keep it in ``.env`` or a
secret manager, never in the repo.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

TELEGRAM_MAX_TEXT = 4000  # Telegram hard limit is 4096; keep headroom.


class TelegramError(Exception):
    """Raised when a Telegram call fails (bad token, bad chat id, ...)."""


class TelegramNotifier:
    """Send plain-text messages to one Telegram chat.

    ``chat_id`` may be empty: in that case :meth:`resolve_chat_id` looks up the
    most recent private chat from ``getUpdates`` (the user must have started
    the bot first). The resolved id is cached on the instance.
    """

    BASE_URL = "https://api.telegram.org"

    def __init__(self, bot_token: str, chat_id: str = "", urlopen=None):
        self.bot_token = (bot_token or "").strip()
        self.chat_id = (chat_id or "").strip()
        self._urlopen = urlopen or urllib.request.urlopen

    def is_configured(self) -> bool:
        """True when a bot token exists (chat id may still be discovered)."""
        return bool(self.bot_token)

    def _call(self, method: str, params: dict | None = None) -> dict:
        if not self.bot_token:
            raise TelegramError("Telegram is not configured: missing bot token")
        url = f"{self.BASE_URL}/bot{self.bot_token}/{method}"
        data = None
        if params:
            data = urllib.parse.urlencode(params).encode("utf-8")
        request = urllib.request.Request(url, data=data, method="POST" if data else "GET")
        try:
            with self._urlopen(request, timeout=15) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise TelegramError(f"Telegram API error HTTP {exc.code}: {body}") from exc
        except Exception as exc:  # noqa: BLE001 - surface as a Telegram error
            raise TelegramError(f"Telegram request failed: {exc}") from exc
        if not payload.get("ok"):
            raise TelegramError(f"Telegram API error: {payload.get('description', 'unknown')}")
        return payload

    def resolve_chat_id(self) -> str:
        """Return the configured chat id, or discover it from getUpdates."""
        if self.chat_id:
            return self.chat_id
        payload = self._call("getUpdates", {"limit": 20, "timeout": 0})
        chats: list[dict] = []
        for update in payload.get("result", []):
            message = update.get("message") or update.get("edited_message") or {}
            chat = message.get("chat")
            if chat and chat.get("id") is not None:
                chats.append(chat)
        if not chats:
            raise TelegramError(
                "Telegram chat id is unknown — send /start to the bot first, "
                "or set TELEGRAM_CHAT_ID"
            )
        # Prefer a private chat (a DM with the approver), newest last.
        private = [c for c in chats if c.get("type") == "private"]
        chosen = (private or chats)[-1]
        self.chat_id = str(chosen["id"])
        return self.chat_id

    def send_message(
        self,
        text: str,
        *,
        chat_id: str | None = None,
        reply_to_message_id: int | str | None = None,
        reply_markup: dict | None = None,
        parse_mode: str | None = None,
    ) -> dict:
        """Send one message (plain-text by default). Returns the Telegram response."""
        target_chat = (str(chat_id).strip() if chat_id is not None else "") or self.resolve_chat_id()
        body = (text or "").strip()
        if len(body) > TELEGRAM_MAX_TEXT:
            body = body[: TELEGRAM_MAX_TEXT - 3] + "..."
        params: dict = {
            "chat_id": target_chat,
            "text": body,
            "disable_web_page_preview": "true",
        }
        if reply_to_message_id is not None and str(reply_to_message_id).strip():
            params["reply_to_message_id"] = str(reply_to_message_id).strip()
        if reply_markup is not None:
            params["reply_markup"] = json.dumps(reply_markup)
        if parse_mode:
            params["parse_mode"] = parse_mode
        return self._call("sendMessage", params)

    def edit_message_text(
        self,
        chat_id: str | int,
        message_id: int | str,
        text: str,
        *,
        reply_markup: dict | None = None,
    ) -> dict:
        """Edit an existing Telegram message (e.g. updating approval state)."""
        body = (text or "").strip()
        if len(body) > TELEGRAM_MAX_TEXT:
            body = body[: TELEGRAM_MAX_TEXT - 3] + "..."
        params: dict = {
            "chat_id": str(chat_id),
            "message_id": str(message_id),
            "text": body,
            "disable_web_page_preview": "true",
        }
        if reply_markup is not None:
            params["reply_markup"] = json.dumps(reply_markup)
        return self._call("editMessageText", params)

    def answer_callback_query(
        self,
        callback_query_id: str,
        text: str = "",
        show_alert: bool = False,
    ) -> dict:
        """Acknowledge a Telegram inline-keyboard callback query."""
        params: dict = {"callback_query_id": callback_query_id}
        if text:
            params["text"] = text[:200]
        if show_alert:
            params["show_alert"] = "true"
        return self._call("answerCallbackQuery", params)


def format_telegram_advisory_report(report, job_id: str, turn_number: int = 1) -> str:
    """Format a 4-part read-only advisory report for Telegram (<= 4000 chars)."""
    data = report.to_dict() if hasattr(report, "to_dict") else dict(report)
    severity = str(data.get("severity", "medium")).upper()
    telemetry = ""
    if data.get("total_tokens"):
        cost_str = (
            f" | Est. Cost: ${float(data['cost_usd']):.6f}"
            if data.get("cost_usd") is not None
            else ""
        )
        latency_str = f" | {data['latency_ms'] / 1000:.1f}s" if data.get("latency_ms") else ""
        telemetry = f"\nTelemetry: {int(data['total_tokens']):,} tokens{cost_str}{latency_str}\n"

    text = (
        f"Ops Advisory Report (Turn {turn_number} | Severity: {severity})\n"
        f"Job: {job_id}\n{telemetry}\n"
        f"1. Summary & Impact\n{data.get('summary_and_impact', '')}\n\n"
        f"2. Suspected Root Cause\n{data.get('suspected_root_cause', '')}\n\n"
        f"3. Recommended Fix / Mitigation\n{data.get('recommended_fix', '')}\n\n"
        f"4. Clarifying Question / Next Step\n{data.get('clarifying_question', '')}\n\n"
        "Reply to this message to add context or investigate further, or send /close to end."
    )
    if len(text) > TELEGRAM_MAX_TEXT:
        return text[: TELEGRAM_MAX_TEXT - 3] + "..."
    return text


def build_telegram_approval_message(action: dict) -> str:
    """Plain-text summary for a Telegram HITL approval prompt."""
    cmd = " ".join(action.get("command") or [])
    return (
        f"Approval requested ({action.get('action', '')})\n"
        f"Target: {action.get('target', '')}\n"
        f"Summary: {action.get('summary', '')}\n"
        f"Requested by: {action.get('requested_by', '')}\n"
        f"Command: {cmd}\n\n"
        "Nothing runs until the approver taps Approve."
    )


def build_telegram_approval_keyboard(
    action: dict,
    compact_token: str | None = None,
    *,
    stage: str = "pending",
) -> dict:
    """Inline keyboard markup using compact callback_data (always <= 64 bytes)."""
    val = compact_token or str(action["id"])
    if stage == "approved":
        return {
            "inline_keyboard": [
                [{"text": "Execute now", "callback_data": f"ex:{val}"[:64]}],
            ]
        }
    return {
        "inline_keyboard": [
            [
                {"text": "Approve", "callback_data": f"ap:{val}"[:64]},
                {"text": "Deny", "callback_data": f"dn:{val}"[:64]},
            ]
        ]
    }


def parse_telegram_callback_data(data: str) -> tuple[str, str]:
    """Parse ``ap:<token>``, ``dn:<token>``, or ``ex:<token>``."""
    raw = (data or "").strip()
    if ":" not in raw:
        raise ValueError("malformed callback_data")
    prefix, value = raw.split(":", 1)
    mapping = {"ap": "approve", "dn": "deny", "ex": "execute"}
    if prefix not in mapping or not value:
        raise ValueError(f"unknown callback action prefix: {prefix!r}")
    return mapping[prefix], value


def notifier_from_settings(settings) -> TelegramNotifier | None:
    """Build the notifier from settings, or None when no bot token is set."""
    token = getattr(settings, "telegram_bot_token", "")
    if not token:
        return None
    notifier = TelegramNotifier(token, getattr(settings, "telegram_chat_id", ""))
    return notifier if notifier.is_configured() else None


def discover_chats(bot_token: str) -> list[dict]:
    """Return the chats visible in getUpdates (for setup/CLI)."""
    notifier = TelegramNotifier(bot_token)
    payload = notifier._call("getUpdates", {"limit": 50, "timeout": 0})  # noqa: SLF001
    seen: dict[int, dict] = {}
    for update in payload.get("result", []):
        message = update.get("message") or update.get("edited_message") or {}
        chat = message.get("chat") or {}
        if chat.get("id") is not None:
            seen[chat["id"]] = chat
    return list(seen.values())


if __name__ == "__main__":  # pragma: no cover - manual setup helper
    import sys

    sys.path.insert(0, ".")
    from config import load_config

    token = load_config().telegram_bot_token
    if not token:
        print("Set TELEGRAM_BOT_TOKEN in .env first.", file=sys.stderr)
        raise SystemExit(1)
    chats = discover_chats(token)
    if not chats:
        print("No chats found. Open the bot in Telegram and send /start first.")
        raise SystemExit(0)
    for chat in chats:
        name = chat.get("username") or chat.get("title") or chat.get("first_name") or ""
        print(f"chat_id={chat['id']}  type={chat.get('type')}  name={name}")
