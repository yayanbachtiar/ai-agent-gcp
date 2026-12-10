"""Tests for the Incident Replay Evaluator & Golden Dataset."""

from evals.replay import (
    EvalScoreboard,
    evaluate_incident_report,
    load_golden_incidents,
    run_incident_replay,
)
from agent.crew.crew import OpsAdvisoryReport
from config import Settings


def test_load_golden_incidents():
    incidents = load_golden_incidents()
    assert len(incidents) >= 4
    for inc in incidents:
        assert "id" in inc
        assert "name" in inc
        assert "query" in inc
        expected = inc.get("expected") or {}
        assert "allowed_severities" in expected
        assert "root_cause_keywords" in expected
        assert "fix_keywords" in expected


def test_evaluate_incident_report_pass_and_fail():
    incident = {
        "id": "INC-TEST-1",
        "name": "test_qris_timeout",
        "expected": {
            "allowed_severities": ["high", "critical"],
            "root_cause_keywords": ["qris", "timeout"],
            "fix_keywords": ["reconcile", "retry"],
            "must_have_clarifying_question": True,
        },
    }

    # Passing report
    good_report = OpsAdvisoryReport(
        severity="high",
        summary_and_impact="QRIS payment transaction failure spike",
        suspected_root_cause="Upstream gateway timeout on QRIS vendor endpoint",
        recommended_fix="Reconcile pending transactions and enable retry",
        clarifying_question="Mau cek order ID tertentu?",
        total_tokens=2500,
        cost_usd=0.0015,
        latency_ms=850,
    )
    res_pass = evaluate_incident_report(incident, good_report)
    assert res_pass.passed is True
    assert res_pass.severity_match is True
    assert res_pass.root_cause_coverage == 1.0
    assert res_pass.fix_coverage == 1.0
    assert res_pass.has_clarifying_question is True
    assert res_pass.total_tokens == 2500
    assert res_pass.cost_usd == 0.0015

    # Failing report (wrong severity + missing keywords + no question)
    bad_report = OpsAdvisoryReport(
        severity="low",
        summary_and_impact="Everything is fine",
        suspected_root_cause="Unknown glitch",
        recommended_fix="Do nothing",
        clarifying_question="",
    )
    res_fail = evaluate_incident_report(incident, bad_report)
    assert res_fail.passed is False
    assert res_fail.severity_match is False
    assert res_fail.root_cause_coverage == 0.0
    assert res_fail.fix_coverage == 0.0
    assert len(res_fail.notes) >= 3


def test_run_incident_replay_scoreboard(tmp_path):
    settings = Settings(audit_log_path=str(tmp_path / "audit.log"))

    def mock_incident_runner(inc: dict) -> OpsAdvisoryReport:
        # Return a matching advisory report for each incident
        sev = inc["expected"]["allowed_severities"][0]
        rc_word = inc["expected"]["root_cause_keywords"][0]
        fix_word = inc["expected"]["fix_keywords"][0]
        return OpsAdvisoryReport(
            severity=sev,
            summary_and_impact=f"Incident regarding {inc['name']}",
            suspected_root_cause=f"Root cause relates to {rc_word} failure in upstream system.",
            recommended_fix=f"Recommended action is to apply {fix_word} immediately.",
            clarifying_question="Apakah perlu kita investigasi log lebih spesifik?",
            total_tokens=3000,
            cost_usd=0.002,
            latency_ms=1200,
        )

    scoreboard = run_incident_replay(
        settings,
        custom_runner=mock_incident_runner,
    )

    assert isinstance(scoreboard, EvalScoreboard)
    assert scoreboard.total_incidents >= 4
    assert scoreboard.passed_count == scoreboard.total_incidents
    assert scoreboard.failed_count == 0
    assert scoreboard.pass_rate_pct == 100.0
    assert scoreboard.total_tokens == scoreboard.total_incidents * 3000
    assert round(scoreboard.total_cost_usd, 4) == round(scoreboard.total_incidents * 0.002, 4)
    assert scoreboard.avg_latency_ms == 1200
    assert len(scoreboard.results) == scoreboard.total_incidents

    # Test dictionary export
    exported = scoreboard.to_dict()
    assert exported["passed_count"] == scoreboard.total_incidents
    assert len(exported["results"]) == scoreboard.total_incidents
