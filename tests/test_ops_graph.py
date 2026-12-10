"""Tests for Tahap 3: Deterministic Stateful OpsIncidentGraph (LangGraph-compatible)."""

from __future__ import annotations

from agent.crew.crew import OpsAdvisorySchema
from agent.graph import OpsIncidentGraph
from agent.notifier import PlatformNotifier
from agent.tracing import set_span_recorder
from config import Settings
from worker import process_ops_job


class _FakeGCPClient:
    def __init__(self, *, fail: bool = False):
        self.fail = fail

    def list_entries(self, filter_=None, order_by=None, page_size=25, **kwargs):
        if self.fail:
            raise RuntimeError("GCP logging permission denied")

        class _Entry:
            timestamp = "2026-12-03T10:00:00Z"
            severity = "ERROR"
            payload = {"message": "QRIS callback timeout", "error": "context deadline exceeded"}
            resource = type("R", (), {"labels": {"service_name": "go-outlet"}})()
            log_name = "projects/rhs/logs/go-outlet"

        return [_Entry()]


class _FakeStateStore:
    def __init__(self):
        self.statuses: list[tuple[str, str, dict]] = []

    def set_job_status(self, job_id: str, status: str, meta: dict | None = None):
        self.statuses.append((job_id, status, meta or {}))


class _FakeStructuredLLM:
    model = "gemini-2.5-flash"

    def __init__(self):
        self.prompts: list[str] = []
        self.last_usage = {
            "input_tokens": 450,
            "output_tokens": 180,
            "total_tokens": 630,
            "cost_usd": 0.000585,
        }

    def generate_structured(self, prompt: str, response_schema, system_instruction=None):
        self.prompts.append(prompt)
        assert response_schema is OpsAdvisorySchema
        return OpsAdvisorySchema(
            severity="high",
            summary_and_impact="QRIS callback mengalami timeout di service go-outlet.",
            suspected_root_cause="Upstream payment gateway timeout (context deadline exceeded).",
            recommended_fix="Tambahkan retry idempotent dan timeout yang terukur.",
            clarifying_question="Apakah perlu dicek transaksi pending 1 jam terakhir?",
            needs_code_fix=True,
            target_repo_key="go-outlet",
            issue_title="Handle QRIS callback timeout with idempotent retry",
        )


def test_ops_incident_graph_runs_all_nodes_with_checkpoints_and_spans(tmp_path):
    state_store = _FakeStateStore()
    llm = _FakeStructuredLLM()
    settings = Settings(
        docs_dir="knowledge",
        gcp_project_id="rhs-prod",
        audit_log_path=str(tmp_path / "audit.log"),
        approvals_db_path=str(tmp_path / "approvals.db"),
    )
    graph = OpsIncidentGraph(
        settings,
        gcp_client=_FakeGCPClient(),
        state_store=state_store,
        llm=llm,
    )

    spans: list[dict] = []
    set_span_recorder(spans.append)
    try:
        report = graph.run(
            {
                "job_id": "job-graph-001",
                "text": "go-outlet error QRIS callback timeout",
                "intent": "incident_investigation",
                "lang": "id",
            }
        )
    finally:
        set_span_recorder(None)

    assert report.severity == "high"
    assert "context deadline exceeded" in report.suspected_root_cause
    assert report.total_tokens == 630
    assert report.needs_code_fix is True
    assert report.log_summary  # auto-populated from gcp_logs evidence

    # Verify deterministic 3-node checkpoint progression
    checkpoint_nodes = [c["node"] for c in graph.last_state["checkpoints"]]
    assert checkpoint_nodes == ["triage", "gather_evidence", "synthesize_rca"]
    assert [s[1] for s in state_store.statuses] == [
        "node:triage",
        "node:gather_evidence",
        "node:synthesize_rca",
    ]

    # Verify tracing spans captured every node + outer graph
    span_names = {s["name"] for s in spans}
    assert {
        "ops_incident_graph.run",
        "ops_incident_graph.triage",
        "ops_incident_graph.gather_evidence",
        "ops_incident_graph.synthesize_rca",
    }.issubset(span_names)


def test_ops_incident_graph_isolates_failing_telemetry_branch(tmp_path):
    """If GCP Logging fails, the graph still finishes cleanly without crashing."""
    llm = _FakeStructuredLLM()
    settings = Settings(
        docs_dir="knowledge",
        gcp_project_id="rhs-prod",
        audit_log_path=str(tmp_path / "audit.log"),
        approvals_db_path=str(tmp_path / "approvals.db"),
    )
    graph = OpsIncidentGraph(
        settings,
        gcp_client=_FakeGCPClient(fail=True),
        llm=llm,
    )
    report = graph.run(
        {
            "job_id": "job-graph-fail-branch",
            "text": "go-outlet error timeout",
            "intent": "incident_investigation",
            "lang": "id",
        }
    )
    assert report.severity == "high"
    assert "GCP logging permission denied" in graph.last_state["evidence"]["gcp_logs"]


def test_worker_uses_ops_incident_graph_when_ops_engine_is_graph(tmp_path, monkeypatch):
    """process_ops_job selects OpsIncidentGraph when cfg.ops_engine == 'graph'."""
    posted: list[dict] = []

    class _FakeSlack:
        def chat_postMessage(self, **kwargs):
            posted.append(kwargs)
            return {"ok": True, "ts": "1700000999.000001"}

    llm = _FakeStructuredLLM()
    monkeypatch.setattr(OpsIncidentGraph, "_get_llm", lambda self: llm)

    settings = Settings(
        ops_engine="graph",
        slack_bot_token="xoxb-test",
        github_issue_approval_enabled=False,
        docs_dir="knowledge",
        audit_log_path=str(tmp_path / "audit.log"),
        approvals_db_path=str(tmp_path / "approvals.db"),
    )
    result = process_ops_job(
        {
            "job_id": "job-worker-graph-1",
            "event_id": "evt-1",
            "platform": "slack",
            "channel_id": "C_INCIDENT",
            "thread_ts": "1700000000.111111",
            "user_id": "U_DEV",
            "text": "cek error go-outlet timeout",
            "intent": "incident_investigation",
            "lang": "id",
            "session_id": "slack:C_INCIDENT:1700000000.111111",
        },
        settings=settings,
        state_store=_FakeStateStore(),
        notifier=PlatformNotifier(settings, slack_client=_FakeSlack()),
    )
    assert result["ok"] is True
    assert len(posted) == 1
    assert posted[0]["thread_ts"] == "1700000000.111111"
