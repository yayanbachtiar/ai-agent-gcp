"""Tests for the inbound error log router (`POST /webhooks/logs`) & auto-RCA."""

from __future__ import annotations

import base64
import json

from agent.log_router import (
    build_log_alert_blocks,
    build_rca_query,
    compute_error_fingerprint,
    is_actionable_error,
    parse_log_alert_payload,
    verify_log_webhook_secret,
)
from agent.notifier import PlatformNotifier
from agent.webhooks import WebhookRouter
from config import Settings


class _FakeSlackClient:
    def __init__(self):
        self.messages: list[dict] = []
        self._counter = 0

    def chat_postMessage(self, **kwargs):
        self._counter += 1
        ts = f"1700000000.{self._counter:06d}"
        self.messages.append({"ts": ts, **kwargs})
        return {"ok": True, "ts": ts}


class _FakeStateStore:
    def __init__(self, *, allow_rate_limit: bool = True):
        self.claimed: set[str] = set()
        self.allow_rate_limit = allow_rate_limit
        self.statuses: dict[str, str] = {}

    def claim_event(self, event_id: str, ttl_seconds: int = 3600) -> bool:
        if event_id in self.claimed:
            return False
        self.claimed.add(event_id)
        return True

    def check_and_increment_rate_limit(
        self, key: str, limit: int, window_seconds: int = 3600
    ) -> tuple[bool, int]:
        return (self.allow_rate_limit, 1 if self.allow_rate_limit else limit + 1)

    def set_job_status(self, job_id: str, status: str, meta: dict | None = None):
        self.statuses[job_id] = status


class _FakeQueue:
    def __init__(self):
        self.jobs: list[dict] = []

    def enqueue(self, func_name, job_dict, **kwargs):
        self.jobs.append({"func": func_name, "payload": job_dict, **kwargs})


class _FakeLLM:
    def __init__(self):
        self.last_usage = {"input_tokens": 300, "output_tokens": 180, "total_tokens": 480}

    def generate(self, prompt: str, system_instruction: str | None = None) -> str:
        assert isinstance(prompt, str)
        assert isinstance(system_instruction, str)
        return json.dumps(
            {
                "severity": "high",
                "summary_and_impact": "Endpoint QRIS callback mengalami timeout 504 pada go-outlet.",
                "suspected_root_cause": "Upstream payment gateway timeout / context deadline exceeded di handler callback.",
                "recommended_fix": "Tambahkan retry idempotent dan cek konektivitas ke vendor QRIS.",
                "clarifying_question": "Apakah perlu dicek transaksi pending 1 jam terakhir?",
            }
        )


def test_verify_log_webhook_secret():
    assert verify_log_webhook_secret("", {}) is True
    assert verify_log_webhook_secret("s3cr3t", {"X-Log-Webhook-Secret": "s3cr3t"}) is True
    assert verify_log_webhook_secret("s3cr3t", {"Authorization": "Bearer s3cr3t"}) is True
    assert verify_log_webhook_secret("s3cr3t", {}, query_token="s3cr3t") is True
    assert verify_log_webhook_secret("s3cr3t", {"X-Log-Webhook-Secret": "wrong"}) is False
    assert verify_log_webhook_secret("s3cr3t", {}) is False


def test_parse_direct_json_and_fingerprint_stability():
    ev1 = parse_log_alert_payload(
        {
            "service": "go-outlet",
            "level": "error",
            "method": "POST",
            "endpoint": "/api/v1/payments/qris/callback",
            "status_code": 504,
            "message": "QRIS timeout for order 202611260001 uuid 550e8400-e29b-41d4-a716-446655440000",
            "error": "context deadline exceeded",
            "stack_trace": "goroutine 12:\nmain.handleQRIS()",
            "order_id": "TRX-1001",
            "trace_id": "trace-abc",
        }
    )
    ev2 = parse_log_alert_payload(
        {
            "service": "go-outlet",
            "level": "ERROR",
            "endpoint": "POST /api/v1/payments/qris/callback",
            "status_code": 504,
            "message": "QRIS timeout for order 202611269999 uuid 11111111-2222-3333-4444-555555555555",
            "error": "context deadline exceeded",
        }
    )
    assert ev1.service == "go-outlet"
    assert ev1.endpoint == "POST /api/v1/payments/qris/callback"
    assert ev1.order_id == "TRX-1001"
    assert is_actionable_error(ev1) is True
    assert compute_error_fingerprint(ev1) == compute_error_fingerprint(ev2)

    blocks = build_log_alert_blocks(ev1, "rca-test123", auto_rca=True)
    assert blocks[0]["type"] == "header"
    assert "go-outlet" in blocks[0]["text"]["text"]
    assert "RCA" in build_rca_query(ev1)


def test_parse_gcp_pubsub_push_envelope():
    log_entry = {
        "insertId": "gcp-ins-001",
        "severity": "ERROR",
        "timestamp": "2026-11-26T07:30:00Z",
        "resource": {"type": "cloud_run_revision", "labels": {"service_name": "go-ho"}},
        "httpRequest": {
            "requestMethod": "POST",
            "requestUrl": "https://ho.example.com/v1/payroll/generate",
            "status": 500,
        },
        "jsonPayload": {
            "message": "panic: nil pointer dereference in salary slip calculation",
            "order_id": "ORD-7788",
        },
        "trace": "projects/your-gcp-project/traces/abcdef123456",
    }
    encoded = base64.b64encode(json.dumps(log_entry).encode("utf-8")).decode("utf-8")
    ev = parse_log_alert_payload(
        {
            "message": {"data": encoded, "messageId": "msg-99"},
            "subscription": "projects/p/subscriptions/error-logs",
        }
    )
    assert ev.source == "gcp_pubsub"
    assert ev.service == "go-ho"
    assert ev.level == "ERROR"
    assert ev.status_code == 500
    assert ev.event_id == "gcp-ins-001"
    assert ev.trace_id == "abcdef123456"
    assert ev.order_id == "ORD-7788"
    assert is_actionable_error(ev) is True


def test_parse_gcp_monitoring_alert():
    open_ev = parse_log_alert_payload(
        {
            "incident": {
                "incident_id": "inc-55",
                "resource_name": "go-outlet-prod",
                "summary": "5xx error rate > 5% on go-outlet",
                "state": "open",
                "url": "https://console.cloud.google.com/monitoring/alerting/incidents/inc-55",
            }
        }
    )
    assert open_ev.source == "gcp_monitoring"
    assert open_ev.level == "CRITICAL"
    assert is_actionable_error(open_ev) is True

    closed_ev = parse_log_alert_payload(
        {
            "incident": {
                "incident_id": "inc-55",
                "resource_name": "go-outlet-prod",
                "summary": "Resolved",
                "state": "closed",
            }
        }
    )
    assert closed_ev.level == "INFO"
    assert is_actionable_error(closed_ev) is False


def test_handle_log_alert_posts_slack_card_and_fallback_rca_in_thread(tmp_path):
    settings = Settings(
        client_channel_id="C_OPS",
        log_webhook_secret="secret-xyz",
        crew_enabled=False,
        audit_log_path=str(tmp_path / "audit.log"),
    )
    slack = _FakeSlackClient()
    notifier = PlatformNotifier(settings, slack_client=slack)
    state = _FakeStateStore()
    router = WebhookRouter(
        settings, state_store=state, notifier=notifier, llm=_FakeLLM()
    )

    bg_tasks = []

    def schedule_bg(fn, *args, **kwargs):
        bg_tasks.append((fn, args, kwargs))

    # 1. Unauthorized
    status, body = router.handle_log_alert({}, {"service": "go-ho", "message": "err"}, schedule_bg)
    assert status == 401

    # 2. INFO log ignored
    status, body = router.handle_log_alert(
        {"X-Log-Webhook-Secret": "secret-xyz"},
        {"service": "go-ho", "level": "INFO", "message": "all good"},
        schedule_bg,
    )
    assert status == 200
    assert body["ignored"] == "below_severity_threshold"

    # 3. Valid ERROR accepted -> schedules background alert + RCA
    payload = {
        "service": "go-outlet",
        "level": "ERROR",
        "endpoint": "POST /v1/qris/callback",
        "status_code": 504,
        "message": "QRIS callback timeout",
        "error": "context deadline exceeded",
    }
    status, body = router.handle_log_alert(
        {"Authorization": "Bearer secret-xyz"}, payload, schedule_bg
    )
    assert status == 202
    assert body["accepted"] is True
    assert body["channel_id"] == "C_OPS"
    assert body["auto_rca"] is True
    assert len(bg_tasks) == 1

    # 4. Identical error within cooldown is deduplicated
    status2, body2 = router.handle_log_alert(
        {"Authorization": "Bearer secret-xyz"}, payload, schedule_bg
    )
    assert status2 == 200
    assert body2["duplicate"] is True
    assert body2["reason"] == "fingerprint_cooldown"

    # 5. Execute background task: should post alert card + RCA reply in its thread
    fn, args, kwargs = bg_tasks[0]
    fn(*args, **kwargs)

    assert len(slack.messages) == 2
    alert_msg, rca_msg = slack.messages[0], slack.messages[1]
    assert alert_msg["channel"] == "C_OPS"
    assert "thread_ts" not in alert_msg
    assert rca_msg["channel"] == "C_OPS"
    assert rca_msg["thread_ts"] == alert_msg["ts"]
    assert "Ops Advisory Report" in rca_msg["text"]

    audit_text = (tmp_path / "audit.log").read_text()
    assert "log_alert_received" in audit_text
    assert "crew_job_completed" in audit_text


def test_handle_log_alert_dispatches_crew_job_when_enabled(tmp_path):
    settings = Settings(
        client_channel_id="C_MAIN",
        incident_channel_id="C_INCIDENTS",
        crew_enabled=True,
        crew_execution_mode="rq",
        audit_log_path=str(tmp_path / "audit.log"),
    )
    slack = _FakeSlackClient()
    notifier = PlatformNotifier(settings, slack_client=slack)
    state = _FakeStateStore()
    queue = _FakeQueue()
    router = WebhookRouter(
        settings, state_store=state, queue=queue, notifier=notifier
    )

    bg_tasks = []
    status, body = router.handle_log_alert(
        {},
        {
            "service": "go-ho",
            "level": "CRITICAL",
            "message": "Database connection pool exhausted",
            "order_id": "ORD-9911",
        },
        lambda fn, *a, **kw: bg_tasks.append((fn, a, kw)),
    )
    assert status == 202
    assert body["channel_id"] == "C_INCIDENTS"

    fn, a, kw = bg_tasks[0]
    fn(*a, **kw)

    # Alert posted to C_INCIDENTS, CrewAI job enqueued with thread_ts = alert ts
    assert len(slack.messages) == 1
    assert slack.messages[0]["channel"] == "C_INCIDENTS"
    assert len(queue.jobs) == 1
    enqueued = queue.jobs[0]["payload"]
    assert enqueued["channel_id"] == "C_INCIDENTS"
    assert enqueued["thread_ts"] == slack.messages[0]["ts"]
    assert enqueued["service_hint"] == "go-ho"
    assert enqueued["order_id"] == "ORD-9911"
    assert "ROOT CAUSE" in enqueued["text"].upper()


def test_gorm_rows_zero_trace_is_not_actionable():
    """Regression: a successful GORM trace (`rows:0`) must never page the on-call."""
    gorm = (
        "[GORM] SELECT count(*) FROM voucher WHERE outlet_id = 6 AND expired_date "
        "BETWEEN NOW() AND DATE_ADD(NOW(), INTERVAL 7 DAY) AND is_sold = 0 "
        "[18.054165ms] rows:0"
    )
    resource = {"labels": {"service_name": "be-v2"}}
    subscription = "projects/p/subscriptions/ai-agent-gcp-error-logs-push"

    def from_pubsub(log_entry: dict):
        encoded = base64.b64encode(json.dumps(log_entry).encode()).decode()
        return parse_log_alert_payload(
            {"message": {"data": encoded, "messageId": "m"}, "subscription": subscription}
        )

    # Cloud Logging assigned INFO: not actionable.
    info_ev = from_pubsub(
        {
            "insertId": "1",
            "severity": "INFO",
            "resource": resource,
            "jsonPayload": {"message": gorm},
        }
    )
    assert info_ev.level == "INFO"
    assert is_actionable_error(info_ev) is False

    # Cloud Logging could not map severity and reported DEFAULT: still not an error.
    default_ev = from_pubsub(
        {
            "insertId": "2",
            "severity": "DEFAULT",
            "resource": resource,
            "jsonPayload": {"message": gorm},
        }
    )
    assert is_actionable_error(default_ev) is False

    # A zap-style line that only carries `level` is honoured.
    level_ev = from_pubsub(
        {
            "insertId": "3",
            "resource": resource,
            "jsonPayload": {"level": "info", "msg": gorm},
        }
    )
    assert level_ev.level == "INFO"
    assert is_actionable_error(level_ev) is False


def test_unlabelled_payload_does_not_default_to_error():
    """Regression: a payload with no level/severity used to page as ERROR."""
    gorm = "[GORM] SELECT count(*) FROM voucher [18ms] rows:0"

    plain = parse_log_alert_payload({"service": "be-v2", "message": gorm})
    assert is_actionable_error(plain) is False

    # An HTTP 5xx with no explicit level is still an error.
    server_error = parse_log_alert_payload(
        {"service": "be-v2", "message": "boom", "status_code": 503}
    )
    assert server_error.level == "ERROR"
    assert is_actionable_error(server_error) is True

    # Explicit ERROR is unaffected.
    explicit = parse_log_alert_payload(
        {"service": "be-v2", "level": "ERROR", "message": "real failure"}
    )
    assert is_actionable_error(explicit) is True


class _FakeSlackResponseObj:
    """Mimics slack_sdk.web.slack_response.SlackResponse (NOT a dict subclass)."""

    def __init__(self, data: dict):
        self.data = data

    def get(self, key: str, default=None):
        return self.data.get(key, default)


class _SlackSDKLikeClient:
    def __init__(self):
        self.messages: list[dict] = []
        self._counter = 0

    def chat_postMessage(self, **kwargs):
        self._counter += 1
        ts = f"1700000100.{self._counter:06d}"
        self.messages.append({"ts": ts, **kwargs})
        return _FakeSlackResponseObj({"ok": True, "ts": ts})


def test_rca_is_sent_in_thread_with_slack_sdk_response(tmp_path):
    """Regression: SlackResponse is not a dict, so alert_ts used to be None and RCA went to channel."""
    slack = _SlackSDKLikeClient()
    state = _FakeStateStore()
    settings = Settings(
        slack_bot_token="xoxb-test",
        incident_channel_id="C_INCIDENT",
        crew_enabled=False,
        audit_log_path=str(tmp_path / "audit.log"),
        approvals_db_path=str(tmp_path / "approvals.db"),
    )
    router = WebhookRouter(
        settings,
        state_store=state,
        notifier=PlatformNotifier(settings, slack_client=slack),
        llm=_FakeLLM(),
    )

    bg_tasks = []
    status, body = router.handle_log_alert(
        {},
        {
            "service": "go-outlet",
            "level": "ERROR",
            "message": "QRIS callback timeout",
            "trace_id": "trace-xyz-001",
            "event_id": "evt-1",
        },
        lambda fn, **kw: bg_tasks.append((fn, kw)),
    )
    assert status == 202
    assert body["accepted"] is True
    for fn, kw in bg_tasks:
        fn(**kw)

    assert len(slack.messages) == 2
    alert_msg, rca_msg = slack.messages
    assert alert_msg.get("thread_ts") is None  # Parent alert in channel
    assert rca_msg.get("thread_ts") == alert_msg["ts"]  # RCA strictly inside the alert thread


def test_multiple_cloud_logs_same_trace_grouped_into_single_thread(tmp_path):
    """Multiple log entries from the same trace_id share 1 parent thread and 1 RCA."""
    slack = _SlackSDKLikeClient()
    state = _FakeStateStore()
    settings = Settings(
        slack_bot_token="xoxb-test",
        incident_channel_id="C_INCIDENT",
        crew_enabled=False,
        audit_log_path=str(tmp_path / "audit.log"),
        approvals_db_path=str(tmp_path / "approvals.db"),
    )
    router = WebhookRouter(
        settings,
        state_store=state,
        notifier=PlatformNotifier(settings, slack_client=slack),
        llm=_FakeLLM(),
    )

    bg_tasks = []
    # First log entry of the failing request (app error log)
    status1, body1 = router.handle_log_alert(
        {},
        {
            "service": "go-outlet",
            "level": "ERROR",
            "message": "failed to save payment callback",
            "trace_id": "trace-same-999",
            "event_id": "evt-trace-1",
        },
        lambda fn, **kw: bg_tasks.append((fn, kw)),
    )
    assert status1 == 202
    assert body1["accepted"] is True

    # Run first alert so parent thread is posted and registered
    for fn, kw in bg_tasks:
        fn(**kw)
    bg_tasks.clear()

    # Second log entry of the SAME failing request (HTTP 500 request log, different message/fingerprint)
    status2, body2 = router.handle_log_alert(
        {},
        {
            "service": "go-outlet",
            "level": "ERROR",
            "endpoint": "POST /api/v1/payments/qris/callback",
            "status_code": 500,
            "message": "HTTP 500 Internal Server Error",
            "trace_id": "trace-same-999",
            "event_id": "evt-trace-2",
        },
        lambda fn, **kw: bg_tasks.append((fn, kw)),
    )
    assert status2 == 202
    assert body2["grouped"] is True
    assert body2["reason"] == "trace_id_thread"

    for fn, kw in bg_tasks:
        fn(**kw)

    # Exactly 1 top-level message in channel; RCA + 2nd log entry are both inside that same thread
    top_level = [m for m in slack.messages if not m.get("thread_ts")]
    in_thread = [m for m in slack.messages if m.get("thread_ts")]
    assert len(top_level) == 1
    assert len(in_thread) == 2
    assert all(m["thread_ts"] == top_level[0]["ts"] for m in in_thread)
    assert any("Related log entry" in (m.get("text") or "") for m in in_thread)


def test_same_root_cause_reuses_memory_and_skips_new_rca(tmp_path):
    """When an error with the same root cause / affected error recurs, reuse RCA from memory."""
    slack = _SlackSDKLikeClient()

    class _CountingLLM(_FakeLLM):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def generate(self, prompt: str, system_instruction: str | None = None) -> str:
            self.calls += 1
            return super().generate(prompt, system_instruction=system_instruction)

    llm = _CountingLLM()
    settings = Settings(
        slack_bot_token="xoxb-test",
        incident_channel_id="C_INCIDENT",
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
    # 1. First error: generates fresh RCA (LLM call #1)
    s1, b1 = router.handle_log_alert(
        {},
        {
            "service": "go-outlet",
            "level": "ERROR",
            "endpoint": "POST /api/v1/payments/qris/callback",
            "status_code": 504,
            "message": "QRIS callback timeout",
            "error": "context deadline exceeded",
            "event_id": "evt-mem-1",
            "trace_id": "trace-mem-1",
        },
        lambda fn, **kw: bg_tasks.append((fn, kw)),
    )
    assert s1 == 202
    for fn, kw in bg_tasks:
        fn(**kw)
    bg_tasks.clear()
    assert llm.calls == 1

    # 2. Second error: different endpoint on same service, SAME underlying error (affected root cause)
    s2, b2 = router.handle_log_alert(
        {},
        {
            "service": "go-outlet",
            "level": "ERROR",
            "endpoint": "POST /api/v1/payments/qris/status",
            "status_code": 504,
            "message": "QRIS status check timeout",
            "error": "context deadline exceeded",
            "event_id": "evt-mem-2",
            "trace_id": "trace-mem-2",
        },
        lambda fn, **kw: bg_tasks.append((fn, kw)),
    )
    assert s2 == 202
    for fn, kw in bg_tasks:
        fn(**kw)
    bg_tasks.clear()

    # LLM must NOT have been called again — RCA reused from memory & posted in-thread!
    assert llm.calls == 1
    reused_msgs = [m for m in slack.messages if "Known Root Cause" in (m.get("text") or "")]
    assert len(reused_msgs) == 1
    assert reused_msgs[0].get("thread_ts") is not None

    # 3. Third error: completely unrelated error on same service -> triggers fresh RCA (LLM call #2)
    s3, b3 = router.handle_log_alert(
        {},
        {
            "service": "go-outlet",
            "level": "ERROR",
            "endpoint": "GET /api/v1/reports/daily",
            "status_code": 500,
            "message": "nil pointer dereference in report exporter",
            "error": "runtime error: invalid memory address or nil pointer dereference",
            "event_id": "evt-mem-3",
            "trace_id": "trace-mem-3",
        },
        lambda fn, **kw: bg_tasks.append((fn, kw)),
    )
    assert s3 == 202
    for fn, kw in bg_tasks:
        fn(**kw)
    assert llm.calls == 2
