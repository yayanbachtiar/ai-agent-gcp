"""Telegram notifier: request shape, chat discovery, and error mapping."""

import json
import urllib.error
import urllib.parse

import pytest

from agent.telegram import TelegramError, TelegramNotifier, notifier_from_settings
from config import Settings


class FakeResponse:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeUrlopen:
    def __init__(self, payload=None, error=None):
        self.requests = []
        self.payload = payload if payload is not None else {"ok": True, "result": {}}
        self.error = error

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return FakeResponse(self.payload)


def test_send_message_uses_configured_chat():
    fake = FakeUrlopen({"ok": True, "result": {"message_id": 1}})
    notifier = TelegramNotifier("123:abc", "42", urlopen=fake)
    notifier.send_message("hello")
    req = fake.requests[0]
    assert req.get_method() == "POST"
    assert req.full_url == "https://api.telegram.org/bot123:abc/sendMessage"
    body = urllib.parse.parse_qs(req.data.decode())
    assert body["chat_id"] == ["42"]
    assert body["text"] == ["hello"]


def test_send_message_truncates_long_text():
    fake = FakeUrlopen({"ok": True, "result": {}})
    notifier = TelegramNotifier("123:abc", "42", urlopen=fake)
    notifier.send_message("x" * 9000)
    body = urllib.parse.parse_qs(fake.requests[0].data.decode())
    assert len(body["text"][0]) <= 4000


def test_chat_id_is_discovered_from_get_updates():
    payload = {
        "ok": True,
        "result": [
            {"message": {"chat": {"id": 111, "type": "group"}}},
            {"message": {"chat": {"id": 222, "type": "private"}}},
        ],
    }
    fake = FakeUrlopen(payload)
    notifier = TelegramNotifier("123:abc", urlopen=fake)
    assert notifier.resolve_chat_id() == "222"  # prefers the private chat
    notifier.send_message("hi")
    body = urllib.parse.parse_qs(fake.requests[-1].data.decode())
    assert body["chat_id"] == ["222"]


def test_missing_chat_id_raises_clear_error():
    fake = FakeUrlopen({"ok": True, "result": []})
    notifier = TelegramNotifier("123:abc", urlopen=fake)
    with pytest.raises(TelegramError, match="/start"):
        notifier.resolve_chat_id()


def test_not_configured_without_token():
    assert TelegramNotifier("").is_configured() is False
    with pytest.raises(TelegramError, match="not configured"):
        TelegramNotifier("").send_message("hi")
    assert notifier_from_settings(Settings()) is None
    assert notifier_from_settings(Settings(telegram_bot_token="123:abc")) is not None


def test_http_error_becomes_telegram_error():
    error = urllib.error.HTTPError("https://x", 401, "Unauthorized", {}, None)
    fake = FakeUrlopen(error=error)
    notifier = TelegramNotifier("123:abc", "42", urlopen=fake)
    with pytest.raises(TelegramError, match="401"):
        notifier.send_message("hi")


def test_api_not_ok_becomes_telegram_error():
    fake = FakeUrlopen({"ok": False, "description": "chat not found"})
    notifier = TelegramNotifier("123:abc", "42", urlopen=fake)
    with pytest.raises(TelegramError, match="chat not found"):
        notifier.send_message("hi")
