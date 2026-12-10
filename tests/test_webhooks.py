"""Offline tests for Slack & Telegram webhook routing, dedup, and session follow-ups."""

import hashlib
import hmac
import json
import time

from agent.approvals import ApprovalStore
from agent.notifier import PlatformNotifier
from agent.redis_store import RedisSessionStore, RedisStateStore
from agent.telegram import (
    TelegramNotifier,
    build_telegram_approval_keyboard,
    format_telegram_advisory_report,
    parse_telegram_callback_data,
)
from agent.tokens import create_compact_token, verify_compact_token
from agent.webhooks import WebhookRouter
from config import Settings


class _FakeRedis:
    def __init__(self):
        self.kv = {}

    def set(self, k, v, nx=False, ex=None):
        if nx and k in self.kv:
            return False
        self.kv[k] = v
        return True

    def get(self, k):
        return self.kv.get(k)

    def delete(self, k):
        return 1 if self.kv.pop(k, None) is not None else 0

    def incr(self, k):
        val = int(self.kv.get(k, "0")) + 1
        self.kv[k] = str(val)
        return val

    def expire(self, k, seconds):
        return True


class _FakeQueue:
    def __init__(self):
        self.jobs = []

    def enqueue(self, func_path, arg, **kwargs):
        self.jobs.append((func_path, arg, kwargs))


class _FakeSlackClient:
    def __init__(self):
        self.messages = []
        self.updates = []

    def chat_postMessage(self, **kwargs):
        self.messages.append(kwargs)
        return {"ok": True, "ts": "1700.99"}

    def chat_update(self, **kwargs):
        self.updates.append(kwargs)
        return {"ok": True}


class _FakeLLM:
    def generate(self, prompt, system_instruction=None):
        return "You can cancel an order from the Outlet dashboard [outlet/features.md — Cancel]."


def _sign_slack(secret: str, ts: int, body: bytes) -> dict:
    basestring = f"v0:{ts}:{body.decode('utf-8')}".encode("utf-8")
    sig = "v0=" + hmac.new(secret.encode("utf-8"), basestring, hashlib.sha256).hexdigest()
    return {
        "X-Slack-Request-Timestamp": str(ts),
        "X-Slack-Signature": sig,
    }


def _make_router(tmp_path):
    fake_redis = _FakeRedis()
    state = RedisStateStore(client=fake_redis)
    sessions = RedisSessionStore(client=fake_redis, default_ttl_seconds=86400)
    queue = _FakeQueue()
    slack_client = _FakeSlackClient()
    tg_calls = []

    class _FakeResponse:
        def __init__(self, payload):
            self._payload = json.dumps(payload).encode("utf-8")

        def read(self):
            return self._payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=15):
        tg_calls.append(req)
        return _FakeResponse({"ok": True, "result": {"message_id": 777}})

    tg = TelegramNotifier("123:tok", "999", urlopen=fake_urlopen)
    settings = Settings(
        slack_signing_secret="slack-sec",
        telegram_webhook_secret="tg-sec",
        approver_slack_user_id="UAPPROVER",
        approver_telegram_user_id="999",
        approval_token_secret="tok-sec",
        crew_enabled=True,
        docs_dir="knowledge",
        audit_log_path=str(tmp_path / "audit.log"),
        approvals_db_path=str(tmp_path / "approvals.db"),
    )
    notifier = PlatformNotifier(settings, slack_client=slack_client, telegram_notifier=tg)
    router = WebhookRouter(
        settings,
        state_store=state,
        session_store=sessions,
        approval_store=ApprovalStore(settings.approvals_db_path),
        queue=queue,
        notifier=notifier,
        llm=_FakeLLM(),
    )
    return router, state, sessions, queue, slack_client, tg_calls


def test_slack_signature_url_verification_and_dedup(tmp_path):
    router, _state, _sessions, queue, _slack, _tg = _make_router(tmp_path)
    bg_tasks = []

    def schedule_bg(fn, *args, **kwargs):
        bg_tasks.append((fn, args, kwargs))

    # Bad signature -> 401
    bad_body = json.dumps({"type": "url_verification", "challenge": "abc"}).encode()
    status, _ = router.handle_slack_event(
        {"X-Slack-Request-Timestamp": str(int(time.time())), "X-Slack-Signature": "v0=bad"},
        bad_body,
        schedule_bg,
    )
    assert status == 401

    # Valid url_verification -> 200 + challenge
    headers = _sign_slack("slack-sec", int(time.time()), bad_body)
    status, body = router.handle_slack_event(headers, bad_body, schedule_bg)
    assert status == 200
    assert body["challenge"] == "abc"

    # Investigation app_mention -> queued + deduped on retry
    event_body = json.dumps(
        {
            "type": "event_callback",
            "event_id": "Ev100",
            "event": {
                "type": "app_mention",
                "user": "U1",
                "channel": "C1",
                "ts": "1700.1",
                "text": "<@UBOT> /investigate 500 error on service pos-api",
            },
        }
    ).encode()
    headers2 = _sign_slack("slack-sec", int(time.time()), event_body)
    s1, b1 = router.handle_slack_event(headers2, event_body, schedule_bg)
    assert s1 == 200 and b1["queued"] is True
    assert len(queue.jobs) == 1

    s2, b2 = router.handle_slack_event(headers2, event_body, schedule_bg)
    assert s2 == 200 and b2["duplicate"] is True
    assert len(queue.jobs) == 1  # retry did not spawn duplicate run


def test_slack_simple_qa_routes_to_rag_and_thread_followup_continues_session(tmp_path):
    router, _state, sessions, queue, slack_client, _tg = _make_router(tmp_path)
    bg_tasks = []

    def schedule_bg(fn, *args, **kwargs):
        bg_tasks.append((fn, args, kwargs))

    # Simple Q&A goes to fast RAG path, not CrewAI queue.
    qa_body = json.dumps(
        {
            "type": "event_callback",
            "event_id": "EvQA",
            "event": {
                "type": "app_mention",
                "user": "U1",
                "channel": "C1",
                "ts": "1700.2",
                "text": "<@UBOT> How does offline sync work in POS?",
            },
        }
    ).encode()
    status, body = router.handle_slack_event(
        _sign_slack("slack-sec", int(time.time()), qa_body), qa_body, schedule_bg
    )
    assert status == 200 and body["routed"] == "rag_fast_path"
    assert len(queue.jobs) == 0

    # Save an active Slack investigation session on thread 1700.10.
    sessions.save_turn(
        "slack:C1:1700.10",
        platform="slack",
        channel_id="C1",
        thread_ts="1700.10",
        user_text="Investigate timeout",
        report={
            "severity": "high",
            "summary_and_impact": "Timeouts on checkout",
            "suspected_root_cause": "Vendor Y rate limit",
            "recommended_fix": "Add backoff",
            "clarifying_question": "Which user?",
        },
        log_summary="GCP log summary X",
    )

    # Plain threaded reply WITHOUT @mention continues the active session!
    followup_body = json.dumps(
        {
            "type": "event_callback",
            "event_id": "EvFollow",
            "event": {
                "type": "message",
                "user": "U1",
                "channel": "C1",
                "thread_ts": "1700.10",
                "ts": "1700.11",
                "text": "Cek juga user ID 889",
            },
        }
    ).encode()
    s_f, b_f = router.handle_slack_event(
        _sign_slack("slack-sec", int(time.time()), followup_body),
        followup_body,
        schedule_bg,
    )
    assert s_f == 200 and b_f["queued"] is True and b_f["followup"] is True
    assert queue.jobs[-1][1]["session_id"] == "slack:C1:1700.10"
    assert "GCP log summary X" in queue.jobs[-1][1]["prior_context"]

    # /close ends the session.
    close_body = json.dumps(
        {
            "type": "event_callback",
            "event_id": "EvClose",
            "event": {
                "type": "message",
                "user": "U1",
                "channel": "C1",
                "thread_ts": "1700.10",
                "ts": "1700.12",
                "text": "/close",
            },
        }
    ).encode()
    s_c, b_c = router.handle_slack_event(
        _sign_slack("slack-sec", int(time.time()), close_body),
        close_body,
        schedule_bg,
    )
    assert s_c == 200 and b_c["session_closed"] is True
    assert sessions.get_session("slack:C1:1700.10") is None


def test_telegram_webhook_dedup_reply_chain_and_compact_callbacks(tmp_path):
    router, _state, sessions, queue, _slack, tg_calls = _make_router(tmp_path)
    bg_tasks = []

    def schedule_bg(fn, *args, **kwargs):
        bg_tasks.append((fn, args, kwargs))

    # Wrong secret -> 401
    status, _ = router.handle_telegram_update(
        {"X-Telegram-Bot-Api-Secret-Token": "wrong"},
        {"update_id": 1, "message": {"chat": {"id": 999, "type": "private"}, "text": "hi"}},
        schedule_bg,
    )
    assert status == 401

    # Turn 1 investigation via Telegram -> queued + bound
    upd1 = {
        "update_id": 10,
        "message": {
            "message_id": 500,
            "chat": {"id": 999, "type": "group"},
            "from": {"id": 999},
            "text": "/investigate fraud pattern on order ORD-55",
        },
    }
    s1, b1 = router.handle_telegram_update(
        {"X-Telegram-Bot-Api-Secret-Token": "tg-sec"}, upd1, schedule_bg
    )
    assert s1 == 200 and b1["queued"] is True
    assert b1["session_id"] == "telegram:999:500"

    # Duplicate update_id ignored
    s_dup, b_dup = router.handle_telegram_update(
        {"X-Telegram-Bot-Api-Secret-Token": "tg-sec"}, upd1, schedule_bg
    )
    assert s_dup == 200 and b_dup["duplicate"] is True

    # Simulate worker saving session and binding bot message 501
    sessions.save_turn(
        "telegram:999:500",
        platform="telegram",
        channel_id="999",
        thread_ts="500",
        user_text=upd1["message"]["text"],
        report={
            "severity": "high",
            "summary_and_impact": "Anomaly detected",
            "suspected_root_cause": "Duplicate webhook",
            "recommended_fix": "Add idempotency key",
            "clarifying_question": "Check other orders?",
        },
        db_findings="2 duplicate rows",
    )
    sessions.bind_message("telegram", "999", "501", "telegram:999:500")

    # User replies directly to bot message 501 -> continues same session!
    upd2 = {
        "update_id": 11,
        "message": {
            "message_id": 502,
            "chat": {"id": 999, "type": "group"},
            "from": {"id": 999},
            "reply_to_message": {"message_id": 501},
            "text": "Cek juga transaksi pending 1 jam terakhir",
        },
    }
    s2, b2 = router.handle_telegram_update(
        {"X-Telegram-Bot-Api-Secret-Token": "tg-sec"}, upd2, schedule_bg
    )
    assert s2 == 200 and b2["queued"] is True and b2["followup"] is True
    assert b2["session_id"] == "telegram:999:500"
    assert "2 duplicate rows" in queue.jobs[-1][1]["prior_context"]

    # Compact token & Telegram callback_data <= 64 bytes
    tok = create_compact_token("abc123def456", "tok-sec")
    assert verify_compact_token(tok, "tok-sec") == "abc123def456"
    kb = build_telegram_approval_keyboard({"id": "abc123def456"}, compact_token=tok)
    for row in kb["inline_keyboard"]:
        for btn in row:
            assert len(btn["callback_data"].encode("utf-8")) <= 64

    # Callback query Approve flow
    record = router.approval_store.propose(
        "restart_service", "api", ["systemctl", "restart", "api"], "Restart api", "999", "999"
    )
    cb_tok = create_compact_token(record["id"], "tok-sec")
    assert parse_telegram_callback_data(f"ap:{cb_tok}") == ("approve", cb_tok)
    s_cb, b_cb = router.handle_telegram_update(
        {"X-Telegram-Bot-Api-Secret-Token": "tg-sec"},
        {
            "update_id": 12,
            "callback_query": {
                "id": "cb-1",
                "from": {"id": 999},
                "data": f"ap:{cb_tok}",
                "message": {"message_id": 600, "chat": {"id": 999, "type": "private"}},
            },
        },
        schedule_bg,
    )
    assert s_cb == 200 and b_cb["status"] == "approved"
    assert router.approval_store.get(record["id"])["status"] == "approved"

    # Format check for 4-part advisory report
    formatted = format_telegram_advisory_report(
        {
            "severity": "high",
            "summary_and_impact": "Impact A",
            "suspected_root_cause": "Cause B",
            "recommended_fix": "Fix C",
            "clarifying_question": "Question D?",
        },
        "job-x",
        turn_number=2,
    )
    assert "1. Summary & Impact" in formatted
    assert "2. Suspected Root Cause" in formatted
    assert "3. Recommended Fix / Mitigation" in formatted
    assert "4. Clarifying Question / Next Step" in formatted


def test_slack_rudi_slash_command_help_and_query(tmp_path):
    settings = Settings(
        slack_signing_secret="",
        bot_name="Rudi",
        slack_slash_command="/rudi",
        audit_log_path=str(tmp_path / "audit.log"),
        approvals_db_path=str(tmp_path / "approvals.db"),
    )
    router = WebhookRouter(settings)
    bg_tasks = []

    def schedule_bg(fn, *args, **kwargs):
        bg_tasks.append((fn, args, kwargs))

    # 1. Bare /rudi -> ephemeral Block Kit help card
    raw_help = b"command=%2Frudi&text=&user_id=UARIA&channel_id=C1"
    status, body = router.handle_slack_command({}, raw_help, schedule_bg)
    assert status == 200
    assert body["response_type"] == "ephemeral"
    assert "Rudi" in body["text"]
    assert isinstance(body["blocks"], list) and len(body["blocks"]) >= 3
    assert bg_tasks == []

    # 2. /rudi help share -> in_channel Block Kit help card
    raw_share = b"command=%2Frudi&text=help+share&user_id=UARIA&channel_id=C1"
    status2, body2 = router.handle_slack_command({}, raw_share, schedule_bg)
    assert status2 == 200
    assert body2["response_type"] == "in_channel"
    assert bg_tasks == []

    # 3. /rudi incidents -> Block Kit incidents card
    raw_inc = b"command=%2Frudi&text=incidents&user_id=UARIA&channel_id=C1"
    status_inc, body_inc = router.handle_slack_command({}, raw_inc, schedule_bg)
    assert status_inc == 200
    assert "Insiden" in body_inc["text"]

    # 4. /rudi digest -> Daily executive digest
    raw_dig = b"command=%2Frudi&text=digest&user_id=UARIA&channel_id=C1"
    status_dig, body_dig = router.handle_slack_command({}, raw_dig, schedule_bg)
    assert status_dig == 200
    assert "Daily Executive Digest" in body_dig["text"]

    # 5. /rudi <query> -> immediate ack + background agent turn
    raw_query = b"command=%2Frudi&text=tolong+ingetin+besok+fix+update+profile&user_id=UARIA&channel_id=C1"
    status3, body3 = router.handle_slack_command({}, raw_query, schedule_bg)
    assert status3 == 200
    assert body3["response_type"] == "ephemeral"
    assert len(bg_tasks) == 1
    assert bg_tasks[0][2]["channel_id"] == "C1"
    assert bg_tasks[0][2]["user_id"] == "UARIA"
    assert "update profile" in bg_tasks[0][2]["text"]


def test_slack_thread_question_reads_parent_error_context(tmp_path):
    """When a user asks '@bot error apa ini' in a thread, bot reads Slack thread context."""
    from agent.notifier import PlatformNotifier, fetch_slack_thread_context

    class _ThreadSlackClient:
        def __init__(self):
            self.posted: list[dict] = []

        def conversations_replies(self, channel, ts, limit=15):
            assert channel == "C_INCIDENT"
            assert ts == "1700000000.000001"
            return {
                "ok": True,
                "messages": [
                    {
                        "ts": "1700000000.000001",
                        "bot_id": "B_ALERT",
                        "text": "[ERROR] go-outlet: QRIS callback timeout",
                        "blocks": [
                            {
                                "type": "header",
                                "text": {"type": "plain_text", "text": "ERROR Detected — go-outlet"},
                            },
                            {
                                "type": "section",
                                "text": {
                                    "type": "mrkdwn",
                                    "text": "*Error Message:*\n```context deadline exceeded on /v1/qris/callback```",
                                },
                            },
                        ],
                    },
                    {
                        "ts": "1700000000.000002",
                        "user": "U_DEV",
                        "text": "<@U_BOT> error apa ini",
                    },
                ],
            }

        def chat_postMessage(self, **kwargs):
            self.posted.append(kwargs)
            return {"ok": True, "ts": "1700000000.000003"}

    class _CapturingLLM:
        def __init__(self):
            self.prompts: list[str] = []
            self.last_usage = {"input_tokens": 50, "output_tokens": 30, "total_tokens": 80}

        def generate(self, prompt: str, system_instruction: str | None = None) -> str:
            self.prompts.append(prompt)
            return "Ini error timeout di endpoint /v1/qris/callback pada service go-outlet."

        def generate_with_tools(self, contents, tool_schemas, system_instruction=None):
            self.prompts.append(str(contents))
            return {
                "text": "Ini error timeout di endpoint /v1/qris/callback pada service go-outlet.",
                "tool_calls": [],
                "model_content": None,
            }

    slack = _ThreadSlackClient()
    ctx = fetch_slack_thread_context(
        slack, "C_INCIDENT", "1700000000.000001", current_ts="1700000000.000002"
    )
    assert "ERROR Detected — go-outlet" in ctx
    assert "context deadline exceeded on /v1/qris/callback" in ctx
    assert "error apa ini" not in ctx

    llm = _CapturingLLM()
    settings = Settings(
        slack_signing_secret="",
        slack_bot_token="xoxb-test",
        crew_enabled=False,
        audit_log_path=str(tmp_path / "audit.log"),
        approvals_db_path=str(tmp_path / "approvals.db"),
    )
    router = WebhookRouter(
        settings,
        notifier=PlatformNotifier(settings, slack_client=slack),
        llm=llm,
    )

    bg_tasks = []
    event_body = json.dumps(
        {
            "type": "event_callback",
            "event_id": "Ev_THREAD_Q1",
            "event": {
                "type": "app_mention",
                "channel": "C_INCIDENT",
                "user": "U_DEV",
                "ts": "1700000000.000002",
                "thread_ts": "1700000000.000001",
                "text": "<@U_BOT> error apa ini",
            },
        }
    ).encode("utf-8")

    status, body = router.handle_slack_event(
        {}, event_body, lambda fn, *a, **kw: bg_tasks.append((fn, a, kw))
    )
    assert status == 200
    assert body["routed"] == "rag_fast_path"
    for fn, args, kwargs in bg_tasks:
        fn(*args, **kwargs)

    assert llm.prompts, "LLM should have been called with thread context"
    assert "context deadline exceeded on /v1/qris/callback" in llm.prompts[0]
    assert slack.posted[-1]["thread_ts"] == "1700000000.000001"
    assert "qris/callback" in slack.posted[-1]["text"]


def test_slack_participating_thread_unmentioned_followup_and_no_reply(tmp_path):
    router, state, _sessions, _queue, slack_client, _tg_calls = _make_router(tmp_path)
    ts_now = int(time.time())
    bg_tasks = []

    # 1. Initial @mention on a normal RAG question marks the thread participating in Redis.
    mention_body = json.dumps(
        {
            "type": "event_callback",
            "event_id": "Ev_PART_1",
            "authorizations": [{"user_id": "UBOT"}],
            "event": {
                "type": "app_mention",
                "user": "U1",
                "channel": "C1",
                "ts": "1700.10",
                "text": "<@UBOT> how do I cancel an order?",
            },
        }
    ).encode("utf-8")
    status, body = router.handle_slack_event(
        _sign_slack("slack-sec", ts_now, mention_body),
        mention_body,
        lambda fn, *a, **kw: bg_tasks.append((fn, a, kw)),
    )
    assert status == 200
    assert body["routed"] == "rag_fast_path"
    assert state.is_thread_participating("slack", "C1", "1700.10") is True
    for fn, args, kwargs in bg_tasks:
        fn(*args, **kwargs)
    bg_tasks.clear()
    assert len(slack_client.messages) == 1

    # 2. Unmentioned follow-up question in the same thread is answered.
    followup_body = json.dumps(
        {
            "type": "event_callback",
            "event_id": "Ev_PART_2",
            "authorizations": [{"user_id": "UBOT"}],
            "event": {
                "type": "message",
                "user": "U1",
                "channel": "C1",
                "ts": "1700.11",
                "thread_ts": "1700.10",
                "text": "terus kalau sudah bayar gimana?",
            },
        }
    ).encode("utf-8")
    status, body = router.handle_slack_event(
        _sign_slack("slack-sec", ts_now, followup_body),
        followup_body,
        lambda fn, *a, **kw: bg_tasks.append((fn, a, kw)),
    )
    assert status == 200
    assert body["routed"] == "rag_fast_path"
    for fn, args, kwargs in bg_tasks:
        fn(*args, **kwargs)
    bg_tasks.clear()
    assert len(slack_client.messages) == 2

    # 3. Short chatter ("ok sip makasih") in the same thread is ignored.
    chatter_body = json.dumps(
        {
            "type": "event_callback",
            "event_id": "Ev_PART_3",
            "event": {
                "type": "message",
                "user": "U1",
                "channel": "C1",
                "ts": "1700.12",
                "thread_ts": "1700.10",
                "text": "ok sip makasih",
            },
        }
    ).encode("utf-8")
    status, body = router.handle_slack_event(
        _sign_slack("slack-sec", ts_now, chatter_body),
        chatter_body,
        lambda fn, *a, **kw: bg_tasks.append((fn, a, kw)),
    )
    assert status == 200
    assert body["ignored"] == "chatter_no_reply"
    assert bg_tasks == []

    # 4. Human-to-human mention in the same thread is ignored.
    h2h_body = json.dumps(
        {
            "type": "event_callback",
            "event_id": "Ev_PART_4",
            "authorizations": [{"user_id": "UBOT"}],
            "event": {
                "type": "message",
                "user": "U1",
                "channel": "C1",
                "ts": "1700.13",
                "thread_ts": "1700.10",
                "text": "<@UHUMAN1> tolong cek bagian kasir ya",
            },
        }
    ).encode("utf-8")
    status, body = router.handle_slack_event(
        _sign_slack("slack-sec", ts_now, h2h_body),
        h2h_body,
        lambda fn, *a, **kw: bg_tasks.append((fn, a, kw)),
    )
    assert status == 200
    assert body["ignored"] == "human_to_human_mention"
    assert bg_tasks == []

    # 5. If LLM decides unmentioned message is not important (returns NO_REPLY), stay silent.
    class _NoReplyLLM:
        def generate(self, prompt, system_instruction=None):
            return "NO_REPLY"

    router._llm = _NoReplyLLM()
    casual_body = json.dumps(
        {
            "type": "event_callback",
            "event_id": "Ev_PART_5",
            "event": {
                "type": "message",
                "user": "U1",
                "channel": "C1",
                "ts": "1700.14",
                "thread_ts": "1700.10",
                "text": "iya bentar lagi aku mau makan siang dulu",
            },
        }
    ).encode("utf-8")
    status, body = router.handle_slack_event(
        _sign_slack("slack-sec", ts_now, casual_body),
        casual_body,
        lambda fn, *a, **kw: bg_tasks.append((fn, a, kw)),
    )
    assert status == 200
    assert body["routed"] == "rag_fast_path"
    for fn, args, kwargs in bg_tasks:
        fn(*args, **kwargs)
    # Still only 2 messages posted earlier; NO_REPLY did not post a 3rd message.
    assert len(slack_client.messages) == 2
