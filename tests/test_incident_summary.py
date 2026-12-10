"""Tests for persistent IncidentStore, error_summary routing, Slack history fallback, and CrewAI summary mode."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from agent.approvals import ApprovalStore
from agent.crew.crew import OpsIncidentCrew
from agent.crew.tools.incident_history_tool import (
    build_incident_history_tool,
    fetch_incident_history,
)
from agent.incident_store import (
    IncidentStore,
    fetch_slack_error_summaries,
    resolve_time_window,
)
from agent.intent import (
    classify_intent,
    extract_time_window,
    route_intent,
    should_enqueue_crew,
)
from agent.log_router import compute_error_fingerprint, parse_log_alert_payload
from agent.memory import ThreadMemory
from agent.notifier import PlatformNotifier
from agent.webhooks import WebhookRouter
from app import run_agent_turn
from config import Settings


class _FakeSlackClient:
    def __init__(self, history_messages: list[dict] | None = None, history_error: Exception | None = None):
        self.messages: list[dict] = []
        self._history = history_messages or []
        self._history_error = history_error
        self._counter = 0

    def chat_postMessage(self, **kwargs):
        self._counter += 1
        ts = f"1700000000.{self._counter:06d}"
        self.messages.append({"ts": ts, **kwargs})
        return {"ok": True, "ts": ts}

    def conversations_history(self, **kwargs):
        if self._history_error is not None:
            raise self._history_error
        return {"ok": True, "messages": list(self._history)}


class _FakeStateStore:
    def __init__(self):
        self.claimed: set[str] = set()
        self.statuses: dict[str, str] = {}

    def claim_event(self, event_id: str, ttl_seconds: int = 3600) -> bool:
        if event_id in self.claimed:
            return False
        self.claimed.add(event_id)
        return True

    def check_and_increment_rate_limit(self, key: str, limit: int, window_seconds: int = 3600):
        return True, 1

    def set_job_status(self, job_id: str, status: str, meta: dict | None = None):
        self.statuses[job_id] = status


class _FakeLLM:
    def __init__(self, reply_text: str | None = None):
        self.prompts: list[str] = []
        self.reply_text = reply_text
        self.last_usage = {"input_tokens": 200, "output_tokens": 100, "total_tokens": 300}

    def generate(self, prompt: str, system_instruction: str | None = None) -> str:
        self.prompts.append(prompt)
        if self.reply_text is not None:
            return self.reply_text
        return json.dumps(
            {
                "severity": "high",
                "summary_and_impact": "QRIS callback timeout on go-outlet.",
                "suspected_root_cause": "Upstream payment gateway context deadline exceeded.",
                "recommended_fix": "Add idempotent retry with backoff.",
                "clarifying_question": "Perlu cek transaksi pending?",
            }
        )


def test_error_summary_intent_and_time_window_extraction():
    # Exact user prompt that previously misrouted to healthcheck!
    assert classify_intent("apa kamu bisa collect semua error summary hari iniada apa aja?") == "error_summary"
    assert classify_intent("tolong rangkum semua error hari ini") == "error_summary"
    assert classify_intent("tolong buatkan summary error hari ini") == "error_summary"
    assert classify_intent("rekap insiden kemarin apa saja?") == "error_summary"
    assert classify_intent("list all errors from last 6 hours") == "error_summary"
    # Existing status_check must remain intact.
    assert classify_intent("cek log error terbaru") == "status_check"
    assert classify_intent("Is the API up?") == "status_check"

    assert route_intent("error_summary")["fast_path"] == "error_summary"
    assert should_enqueue_crew(
        "collect semua error summary hari ini", "error_summary", crew_enabled=True
    ) == (True, "error_summary")

    assert extract_time_window("error summary hari ini") == ("today", None)
    assert extract_time_window("rekap error kemarin") == ("yesterday", None)
    assert extract_time_window("summary error minggu ini") == ("week", None)
    assert extract_time_window("list error 6 jam terakhir") == ("", 6)


def test_incident_store_lifecycle_and_duplicate_counting(tmp_path):
    store = IncidentStore(jsonl_path=str(tmp_path / "incidents.jsonl"))
    now = datetime(2026, 11, 27, 8, 30, tzinfo=timezone.utc)  # 15:30 WIB

    ev = parse_log_alert_payload(
        {
            "service": "go-outlet",
            "level": "ERROR",
            "endpoint": "POST /v1/qris/callback",
            "status_code": 504,
            "message": "QRIS timeout",
            "error": "context deadline exceeded",
        }
    )
    fp = compute_error_fingerprint(ev)
    store.record_alert(
        ev,
        job_id="rca-001",
        fingerprint=fp,
        channel_id="C_OPS",
        thread_ts="1700.1",
        now=now - timedelta(minutes=30),
    )

    # Storm duplicates increment occurrence_count
    updated = store.record_duplicate_hit(fp, now=now - timedelta(minutes=10))
    assert updated is not None
    assert updated["occurrence_count"] == 2

    # Attach completed RCA
    store.record_rca_result(
        "rca-001",
        {
            "severity": "high",
            "summary_and_impact": "QRIS callback 504 impacting outlet payments.",
            "suspected_root_cause": "Gateway timeout in callback handler.",
            "recommended_fix": "Add retry + circuit breaker.",
            "total_tokens": 1200,
            "cost_usd": 0.001,
        },
        service="go-outlet",
        channel_id="C_OPS",
        thread_ts="1700.1",
        now=now - timedelta(minutes=5),
    )

    records = store.query_incidents(hours=24, service="go-outlet", now=now)
    assert len(records) == 1
    assert records[0]["occurrence_count"] == 2
    assert records[0]["rca_status"] == "completed"
    assert "Gateway timeout" in records[0]["suspected_root_cause"]


def test_slack_history_fallback_and_deduplication(tmp_path):
    now = datetime(2026, 11, 27, 8, 30, tzinfo=timezone.utc)
    since, until, _ = resolve_time_window(period="today", tz_name="Asia/Jakarta", now=now)
    ts_in_window = str((now - timedelta(hours=1)).timestamp())

    slack = _FakeSlackClient(
        history_messages=[
            {
                "bot_id": "B123",
                "ts": ts_in_window,
                "text": "[ERROR] go-ho: panic nil pointer",
                "blocks": [
                    {
                        "type": "header",
                        "text": {"type": "plain_text", "text": ":rotating_light: ERROR Detected — go-ho"},
                    }
                ],
            }
        ]
    )
    settings = Settings(
        client_channel_id="C_OPS",
        audit_log_path=str(tmp_path / "audit.log"),
    )
    res = fetch_slack_error_summaries(settings, since=since, until=until, slack_client=slack)
    assert res["ok"] is True
    assert len(res["items"]) == 1
    assert res["items"][0]["service"] == "go-ho"

    # Tool merges store + Slack history cleanly
    tool = build_incident_history_tool(
        settings,
        incident_store=IncidentStore(jsonl_path=str(tmp_path / "incidents.jsonl")),
        slack_client=slack,
    )
    out = json.loads(tool.run(period="today", include_slack_history=True))
    assert out["ok"] is True
    assert out["unique_incidents"] == 1
    assert out["from_slack_history"] == 1
    assert out["by_service"]["go-ho"] == 1

    # Graceful degradation when Slack lacks channels:history scope
    failing_slack = _FakeSlackClient(history_error=RuntimeError("missing_scope"))
    res_err = fetch_slack_error_summaries(
        settings, since=since, until=until, slack_client=failing_slack
    )
    assert res_err["ok"] is False
    assert res_err["items"] == []


def test_webhook_log_alert_persists_to_incident_store_and_fast_path_summarizes(tmp_path):
    settings = Settings(
        client_channel_id="C_OPS",
        log_webhook_secret="sec",
        crew_enabled=False,
        healthcheck_urls=[],  # intentionally empty to verify error_summary never hits healthcheck
        audit_log_path=str(tmp_path / "audit.log"),
    )
    inc_store = IncidentStore(jsonl_path=str(tmp_path / "incidents.jsonl"))
    slack = _FakeSlackClient()
    notifier = PlatformNotifier(settings, slack_client=slack)
    state = _FakeStateStore()
    router = WebhookRouter(
        settings,
        state_store=state,
        incident_store=inc_store,
        notifier=notifier,
        llm=_FakeLLM(),
    )

    bg_tasks = []
    payload = {
        "service": "go-outlet",
        "level": "ERROR",
        "endpoint": "POST /v1/qris/callback",
        "status_code": 504,
        "message": "QRIS callback timeout",
    }
    status, _ = router.handle_log_alert(
        {"X-Log-Webhook-Secret": "sec"}, payload, lambda fn, *a, **kw: bg_tasks.append((fn, a, kw))
    )
    assert status == 202
    # Duplicate within cooldown increments occurrence_count
    status2, body2 = router.handle_log_alert(
        {"X-Log-Webhook-Secret": "sec"}, payload, lambda fn, *a, **kw: bg_tasks.append((fn, a, kw))
    )
    assert status2 == 200
    assert body2["duplicate"] is True

    # Run background task (posts alert + fallback RCA + saves RCA to incident_store)
    fn, a, kw = bg_tasks[0]
    fn(*a, **kw)

    summary = fetch_incident_history(
        settings, period="today", include_slack_history=False, incident_store=inc_store
    )
    assert summary["unique_incidents"] == 1
    assert summary["total_occurrences"] == 2
    assert summary["incidents"][0]["service"] == "go-outlet"
    assert summary["incidents"][0]["rca_status"] == "completed"

    # Now ask the exact user question on fast-path: should NOT return healthcheck []
    fake_llm = _FakeLLM(reply_text="Ringkasan error hari ini: 1 insiden pada go-outlet (2x).")
    reply = run_agent_turn(
        "apa kamu bisa collect semua error summary hari iniada apa aja?",
        "1700.99",
        "U1",
        "C_OPS",
        fake_llm,
        ApprovalStore(str(tmp_path / "approvals.db")),
        ThreadMemory(),
        settings,
    )
    assert "go-outlet" in reply
    assert len(fake_llm.prompts) == 1
    assert "Health-check results" not in fake_llm.prompts[0]
    assert "QRIS callback timeout" in fake_llm.prompts[0]


def test_crew_runs_summary_mode_for_error_summary_intent(tmp_path):
    settings = Settings(audit_log_path=str(tmp_path / "audit.log"))
    seen = []

    def fake_runner(inputs, _crew):
        seen.append(inputs)
        return json.dumps(
            {
                "severity": "high",
                "summary_and_impact": "Hari ini ada 2 error pada go-outlet.",
                "suspected_root_cause": "Timeout ke payment gateway.",
                "recommended_fix": "Prioritaskan retry idempotent.",
                "clarifying_question": "Mau saya investigasi lebih dalam error go-outlet?",
                "log_summary": "2 errors on go-outlet today",
                "db_findings": "",
            }
        )

    crew = OpsIncidentCrew(settings, crew_runner=fake_runner)
    report = crew.run(
        {
            "text": "collect semua error summary hari ini",
            "intent": "error_summary",
            "time_window": "today",
            "lang": "id",
        }
    )
    assert seen[0]["mode"] == "summary"
    assert seen[0]["time_window"] == "today"
    assert report.severity == "high"
    assert "go-outlet" in report.summary_and_impact
