"""Tests for Tahap 1: LangSmith-compatible tracing & Pydantic structured output."""

from __future__ import annotations

from agent.crew.crew import OpsAdvisorySchema, parse_advisory_output
from agent.log_router import LogAlertEvent, generate_fallback_rca
from agent.tracing import (
    configure_tracing,
    is_tracing_enabled,
    set_span_recorder,
    traceable,
)
from config import Settings


def test_tracing_noop_and_span_recorder(monkeypatch):
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)

    assert is_tracing_enabled() is False

    spans: list[dict] = []
    set_span_recorder(spans.append)
    try:
        @traceable(name="sample.op", run_type="tool", tags=["unit"])
        def add(a: int, b: int) -> int:
            return a + b

        assert add(2, 3) == 5
        assert len(spans) == 1
        assert spans[0]["name"] == "sample.op"
        assert spans[0]["run_type"] == "tool"
        assert spans[0]["ok"] is True
        assert spans[0]["tags"] == ["unit"]
    finally:
        set_span_recorder(None)


def test_configure_tracing_reads_settings(monkeypatch):
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)

    cfg = Settings(
        langsmith_tracing=True,
        langsmith_api_key="ls_test_key",
        langsmith_project="rhs-prod",
    )
    assert configure_tracing(cfg) is True
    assert is_tracing_enabled() is True


def test_ops_advisory_schema_validation_and_parsing():
    schema = OpsAdvisorySchema.model_validate(
        {
            "severity": "CRITICAL",
            "summary_and_impact": "Payment callback failed for 15 orders.",
            "suspected_root_cause": "DB connection pool exhausted.",
            "recommended_fix": "Increase max open connections & add timeout.",
            "clarifying_question": "Check slow query logs?",
            "needs_code_fix": "yes",
            "target_repo_key": "go-outlet",
            "issue_title": "Fix DB connection pool exhaustion",
            "code_locations": [
                {"file": "src/db/pool.go", "line": 42, "reason": "No max lifetime set"}
            ],
            "task_breakdown": "- Set ConnMaxLifetime\n- Add pool metrics",
            "verification_steps": ["Run load test"],
        }
    )
    assert schema.severity == "critical"
    assert schema.needs_code_fix is True
    assert schema.task_breakdown == ["Set ConnMaxLifetime", "Add pool metrics"]
    assert schema.code_locations[0].file == "src/db/pool.go"

    report = parse_advisory_output(schema, total_tokens=420, cost_usd=0.0012, model="gemini-2.5-flash")
    assert report.severity == "critical"
    assert report.needs_code_fix is True
    assert report.target_repo_key == "go-outlet"
    assert report.code_locations == [{"file": "src/db/pool.go", "line": 42, "reason": "No max lifetime set"}]
    assert report.total_tokens == 420


def test_generate_fallback_rca_prefers_structured_output():
    class _StructuredLLM:
        def __init__(self):
            self.structured_called = False
            self.plain_called = False
            self.last_usage = {"input_tokens": 200, "output_tokens": 120, "total_tokens": 320}

        def generate_structured(self, prompt: str, response_schema, system_instruction=None):
            self.structured_called = True
            assert response_schema is OpsAdvisorySchema
            return OpsAdvisorySchema(
                severity="high",
                summary_and_impact="QRIS callback timeout.",
                suspected_root_cause="Upstream gateway timeout.",
                recommended_fix="Add idempotent retry.",
                clarifying_question="Cek order pending?",
            )

        def generate(self, prompt: str, system_instruction=None):
            self.plain_called = True
            return "{}"

    llm = _StructuredLLM()
    ev = LogAlertEvent(
        service="go-outlet",
        level="ERROR",
        message="QRIS callback timeout",
        error="context deadline exceeded",
    )
    spans: list[dict] = []
    set_span_recorder(spans.append)
    try:
        report = generate_fallback_rca(ev, llm, Settings(docs_dir="knowledge"))
    finally:
        set_span_recorder(None)

    assert llm.structured_called is True
    assert llm.plain_called is False
    assert report.severity == "high"
    assert report.suspected_root_cause == "Upstream gateway timeout."
    assert any(s["name"] == "log_router.generate_fallback_rca" for s in spans)
