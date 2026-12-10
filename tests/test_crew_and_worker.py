"""Offline tests for OpsIncidentCrew (read-only 4-part advisory) and worker.process_ops_job."""

import json

import pytest

from agent.crew.crew import OpsIncidentCrew, parse_advisory_output
from agent.intent import (
    classify_intent,
    extract_service_hint,
    is_session_close_command,
    should_enqueue_crew,
)
from agent.queue import OpsJobPayload
from agent.redis_store import RedisSessionStore, RedisStateStore
from config import Settings, load_config
from worker import process_ops_job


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


class _FakeNotifier:
    def __init__(self):
        self.reports = []
        self.texts = []
        self._seq = 100

    def send_advisory_report(
        self,
        platform,
        channel_id,
        report,
        job_id,
        *,
        thread_ts=None,
        reply_to_message_id=None,
        turn_number=1,
    ):
        self._seq += 1
        self.reports.append(
            {
                "platform": platform,
                "channel_id": channel_id,
                "report": report,
                "job_id": job_id,
                "thread_ts": thread_ts,
                "reply_to_message_id": reply_to_message_id,
                "turn_number": turn_number,
            }
        )
        return str(self._seq)

    def send_text(
        self,
        platform,
        channel_id,
        text,
        *,
        thread_ts=None,
        reply_to_message_id=None,
    ):
        self._seq += 1
        self.texts.append((platform, channel_id, text))
        return str(self._seq)


def test_crew_yaml_config_and_strict_limits():
    settings = Settings(crew_max_iter=99, crew_max_rpm=12)
    # Even if Settings was constructed directly with 99, OpsIncidentCrew clamps <= 5.
    crew = OpsIncidentCrew(settings)
    assert crew.max_iter == 5
    assert crew.max_rpm == 12
    assert set(crew.agents_config) == {
        "log_investigator",
        "db_fraud_analyst",
        "root_cause_advisor",
        "incident_summarizer",
    }
    log_tools = {t.name for t in crew.tools_by_agent["log_investigator"]}
    assert log_tools == {"gcp_log_tool", "firebase_sync_tool", "incident_history_tool"}
    advisor_tools = {t.name for t in crew.tools_by_agent["root_cause_advisor"]}
    assert advisor_tools == {"repo_read_tool", "kb_tool", "incident_history_tool"}
    summarizer_tools = {t.name for t in crew.tools_by_agent["incident_summarizer"]}
    assert summarizer_tools == {"incident_history_tool", "gcp_log_tool", "kb_tool"}


def test_parse_advisory_output_json_and_fallback():
    raw_json = """```json
{
  "severity": "high",
  "summary_and_impact": "Checkout 500 spike affecting 12% of orders.",
  "suspected_root_cause": "vendor_client.py:42 lacks retry on HTTP 429.",
  "recommended_fix": "Wrap vendor call with exponential backoff.",
  "clarifying_question": "Should we check pending orders from the last hour?",
  "log_summary": "14 HTTP 429 errors from vendor-y",
  "db_findings": "14 pending orders stuck > 10m"
}
```"""
    parsed = parse_advisory_output(raw_json)
    assert parsed.severity == "high"
    assert "Checkout 500" in parsed.summary_and_impact
    assert "vendor_client.py:42" in parsed.suspected_root_cause
    assert "exponential backoff" in parsed.recommended_fix
    assert "pending orders" in parsed.clarifying_question

    fallback = parse_advisory_output("Plain text finding without JSON.")
    assert fallback.severity == "medium"
    assert "Plain text finding" in fallback.summary_and_impact
    assert fallback.clarifying_question != ""


def test_worker_process_ops_job_initial_and_followup_turns(tmp_path):
    fake_redis = _FakeRedis()
    state_store = RedisStateStore(client=fake_redis)
    session_store = RedisSessionStore(client=fake_redis, default_ttl_seconds=86400)
    notifier = _FakeNotifier()
    settings = Settings(audit_log_path=str(tmp_path / "audit.log"))

    seen_inputs = []

    def fake_crew_runner(inputs, _crew):
        seen_inputs.append(inputs)
        if "vendor Y" in inputs["user_query"]:
            return json.dumps(
                {
                    "severity": "high",
                    "summary_and_impact": "Confirmed 8 pending transactions tied to Vendor Y rate limit.",
                    "suspected_root_cause": "payment/vendor_y.py:71 missing 429 backoff.",
                    "recommended_fix": "Add backoff and reconcile 8 pending rows.",
                    "clarifying_question": "Do you want me to check a specific merchant ID?",
                    "log_summary": "Vendor Y HTTP 429 confirmed",
                    "db_findings": "8 pending transactions found",
                }
            )
        return json.dumps(
            {
                "severity": "medium",
                "summary_and_impact": "Elevated 500s on checkout endpoint.",
                "suspected_root_cause": "Upstream payment call failing.",
                "recommended_fix": "Inspect upstream timeout configuration.",
                "clarifying_question": "Is this happening for a specific payment vendor?",
                "log_summary": "Checkout 500 errors in GCP logs",
                "db_findings": "No order_items mismatch",
            }
        )

    crew = OpsIncidentCrew(settings, crew_runner=fake_crew_runner)

    # Turn 1 (Telegram private chat)
    job1 = OpsJobPayload(
        job_id="job-1",
        event_id="tg:100",
        platform="telegram",
        channel_id="555",
        thread_ts="10",
        user_id="555",
        text="/investigate checkout 500 error",
        intent="incident_investigation",
        session_id="telegram:555:10",
        reply_to_message_id="10",
        chat_type="private",
    )
    res1 = process_ops_job(
        job1.to_dict(),
        settings=settings,
        state_store=state_store,
        session_store=session_store,
        notifier=notifier,
        crew=crew,
    )
    assert res1["ok"] is True
    assert res1["turn_number"] == 1
    assert state_store.get_job_status("job-1")["status"] == "completed"
    bot_msg_id = res1["sent_message_id"]

    # Replying to bot's advisory message resolves to the saved session.
    resolved = session_store.resolve_session(
        "telegram", "555", reply_to_message_id=bot_msg_id
    )
    assert resolved is not None
    assert resolved["turn_count"] == 1

    # Turn 2 (follow-up with additional user context)
    job2 = OpsJobPayload(
        job_id="job-2",
        event_id="tg:101",
        platform="telegram",
        channel_id="555",
        thread_ts=bot_msg_id,
        user_id="555",
        text="Itu kena rate limit vendor Y, coba cek transaksi pending",
        intent="other",
        session_id="telegram:555:10",
        is_followup=True,
        reply_to_message_id="15",
        chat_type="private",
    )
    res2 = process_ops_job(
        job2.to_dict(),
        settings=settings,
        state_store=state_store,
        session_store=session_store,
        notifier=notifier,
        crew=crew,
    )
    assert res2["turn_number"] == 2
    assert "Checkout 500 errors in GCP logs" in seen_inputs[1]["prior_context"]
    assert "Upstream payment call failing" in seen_inputs[1]["prior_context"]
    assert notifier.reports[1]["turn_number"] == 2


def test_worker_process_ops_job_handles_error_cleanly(tmp_path):
    fake_redis = _FakeRedis()
    state_store = RedisStateStore(client=fake_redis)
    notifier = _FakeNotifier()
    settings = Settings(audit_log_path=str(tmp_path / "audit.log"))

    def failing_runner(_inputs, _crew):
        raise RuntimeError("LLM quota exceeded")

    crew = OpsIncidentCrew(settings, crew_runner=failing_runner)
    job = OpsJobPayload(
        job_id="job-err",
        event_id="slack:E9",
        platform="slack",
        channel_id="C1",
        thread_ts="1700.9",
        user_id="U1",
        text="/investigate api crash",
        intent="incident_investigation",
        session_id="slack:C1:1700.9",
    )
    with pytest.raises(RuntimeError, match="LLM quota exceeded"):
        process_ops_job(
            job.to_dict(),
            settings=settings,
            state_store=state_store,
            notifier=notifier,
            crew=crew,
        )
    assert state_store.get_job_status("job-err")["status"] == "failed"
    assert len(notifier.texts) == 1
    assert "Investigation failed" in notifier.texts[0][2]


def test_intent_crew_routing_and_config_clamping(monkeypatch):
    assert classify_intent("/investigate 500 error on service pos-api") == "incident_investigation"
    assert classify_intent("cek dead letter firebase outlet 42") == "incident_investigation"
    assert extract_service_hint("500 error on service pos-api") == "pos-api"
    assert is_session_close_command("/close") is True
    assert is_session_close_command("selesai investigasi") is True

    # Simple Q&A stays on fast_path; active session follow-up goes to CrewAI.
    assert should_enqueue_crew("How do I cancel?", "question", crew_enabled=True) == (
        False,
        "fast_path",
    )
    assert should_enqueue_crew(
        "Cek juga user ID X", "other", crew_enabled=True, has_active_session=True
    ) == (True, "active_session_followup")
    assert should_enqueue_crew(
        "Check order ORD-12 for fraud", "order_lookup", crew_enabled=True
    ) == (True, "db_fraud_investigation")
    assert should_enqueue_crew(
        "Check order ORD-12 for fraud pattern", "order_lookup", crew_enabled=True
    ) == (True, "ops_trigger")

    monkeypatch.setenv("CREW_MAX_ITER", "20")
    monkeypatch.setenv("GIT_PROVIDER", "gitlab")
    monkeypatch.setenv("SESSION_TTL_SECONDS", "43200")
    cfg = load_config(env_file="nonexistent.env")
    assert cfg.crew_max_iter == 5
    assert cfg.git_provider == "gitlab"
    assert cfg.session_ttl_seconds == 43200


def test_ops_incident_crew_telemetry_and_cost_logging(tmp_path):
    from types import SimpleNamespace
    from agent.approvals import build_advisory_report_blocks
    from agent.telegram import format_telegram_advisory_report

    class _MockCrewOutput:
        def __init__(self, raw, token_usage):
            self.raw = raw
            self.token_usage = token_usage

        def __str__(self):
            return self.raw

    raw_json = json.dumps({
        "severity": "high",
        "summary_and_impact": "DB lock on payment table",
        "suspected_root_cause": "Long-running report transaction",
        "recommended_fix": "Kill PID 4412",
        "clarifying_question": "Proceed with kill?",
    })

    def mock_runner(_inputs, _crew):
        return _MockCrewOutput(
            raw_json,
            SimpleNamespace(prompt_tokens=4000, completion_tokens=800, total_tokens=4800),
        )

    settings = Settings(
        audit_log_path=str(tmp_path / "audit.log"),
        gemini_model="gemini-2.5-flash",
    )
    crew = OpsIncidentCrew(settings, crew_runner=mock_runner)
    report = crew.run({"text": "/investigate db lock"})

    assert report.total_tokens == 4800
    assert report.prompt_tokens == 4000
    assert report.completion_tokens == 800
    # gemini-2.5-flash: 4k in * 0.30/1M ($0.0012) + 800 out * 2.50/1M ($0.0020) = $0.0032
    assert report.cost_usd == 0.0032
    assert report.latency_ms >= 0

    # Slack Block Kit includes telemetry
    blocks = build_advisory_report_blocks(report, "job-cost-1", turn_number=1)
    context_block = blocks[-1]
    assert ":chart_with_upwards_trend: *Telemetry:* 4,800 tokens" in context_block["elements"][0]["text"]
    assert "Est. Cost: `$0.003200`" in context_block["elements"][0]["text"]

    # Telegram formatting includes telemetry
    tg_text = format_telegram_advisory_report(report, "job-cost-1", turn_number=1)
    assert "Telemetry: 4,800 tokens | Est. Cost: $0.003200" in tg_text

    # Worker logs crew_job_completed with tokens & cost
    fake_redis = _FakeRedis()
    state_store = RedisStateStore(client=fake_redis)
    notifier = _FakeNotifier()
    job = OpsJobPayload(
        job_id="job-cost-1",
        event_id="slack:E9",
        platform="slack",
        channel_id="C1",
        thread_ts="1700.1",
        user_id="U1",
        text="/investigate db lock",
        intent="incident_investigation",
        session_id="slack:C1:1700.1",
    )
    res = process_ops_job(
        job.to_dict(),
        settings=settings,
        state_store=state_store,
        notifier=notifier,
        crew=crew,
    )
    assert res["total_tokens"] == 4800
    assert res["cost_usd"] == 0.0032
    audit_text = (tmp_path / "audit.log").read_text()
    assert "crew_job_completed" in audit_text
    assert '"cost_usd": 0.0032' in audit_text
