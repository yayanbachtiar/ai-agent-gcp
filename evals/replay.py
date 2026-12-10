"""Incident Replay Evaluator for AI Agent GCP.

Replays golden past incident scenarios against the OpsIncidentCrew pipeline to
benchmark root-cause accuracy, remediation advice, and token cost across prompt
or model upgrades.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from typing import Any, Callable

import yaml

from agent.crew.crew import OpsAdvisoryReport, OpsIncidentCrew
from config import Settings, get_config

_DEFAULT_DATASET = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "golden_incidents.yaml"
)


@dataclass
class IncidentEvaluationResult:
    """Evaluation result for one historical incident scenario."""

    incident_id: str
    name: str
    passed: bool
    severity_match: bool
    root_cause_coverage: float
    fix_coverage: float
    has_clarifying_question: bool
    matched_root_cause_keywords: list[str]
    matched_fix_keywords: list[str]
    total_tokens: int
    cost_usd: float
    latency_ms: int
    actual_severity: str
    expected_severities: list[str]
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvalScoreboard:
    """Summary metrics of an incident evaluation replay run."""

    total_incidents: int
    passed_count: int
    failed_count: int
    pass_rate_pct: float
    total_tokens: int
    total_cost_usd: float
    avg_latency_ms: int
    results: list[IncidentEvaluationResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_incidents": self.total_incidents,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "pass_rate_pct": self.pass_rate_pct,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "avg_latency_ms": self.avg_latency_ms,
            "results": [r.to_dict() for r in self.results],
        }

    def print_summary(self) -> None:
        """Render a readable summary table to stdout."""
        print("=" * 72)
        print("🔍 AI AGENT GCP — INCIDENT REPLAY EVALUATION SCOREBOARD")
        print("=" * 72)
        for r in self.results:
            icon = "✅ PASS" if r.passed else "❌ FAIL"
            print(
                f"{icon} [{r.incident_id}] {r.name:<32} "
                f"sev={r.actual_severity:<8} "
                f"rc={int(r.root_cause_coverage * 100)}% "
                f"fix={int(r.fix_coverage * 100)}% "
                f"tok={r.total_tokens:<5} "
                f"${r.cost_usd:.6f}"
            )
            for note in r.notes:
                print(f"      ↳ {note}")
        print("-" * 72)
        print(
            f"Result: {self.passed_count}/{self.total_incidents} passed "
            f"({self.pass_rate_pct:.1f}%) | "
            f"Total Tokens: {self.total_tokens:,} | "
            f"Total Cost: ${self.total_cost_usd:.6f} | "
            f"Avg Latency: {self.avg_latency_ms / 1000:.2f}s"
        )
        print("=" * 72)


def load_golden_incidents(path: str | None = None) -> list[dict[str, Any]]:
    """Load the golden incidents list from a YAML dataset file."""
    target_path = path or _DEFAULT_DATASET
    if not os.path.exists(target_path):
        raise FileNotFoundError(f"Golden incident dataset not found: {target_path}")
    with open(target_path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    incidents = data.get("incidents") or []
    if not isinstance(incidents, list):
        raise ValueError("Malformed dataset: 'incidents' must be a list")
    return incidents


def _find_keyword_matches(text: str, keywords: list[str]) -> list[str]:
    """Find which case-insensitive keyword substrings appear in *text*."""
    haystack = (text or "").lower()
    matches = []
    for kw in keywords or []:
        clean_kw = str(kw or "").strip().lower()
        if clean_kw and re.search(r"\b" + re.escape(clean_kw) + r"\b", haystack):
            matches.append(clean_kw)
        elif clean_kw and clean_kw in haystack:
            matches.append(clean_kw)
    return sorted(set(matches))


def evaluate_incident_report(
    incident: dict[str, Any],
    report: OpsAdvisoryReport,
) -> IncidentEvaluationResult:
    """Score an :class:`OpsAdvisoryReport` against golden expectations."""
    expected = incident.get("expected") or {}
    allowed_sevs = [s.lower() for s in expected.get("allowed_severities", [])]
    actual_sev = str(report.severity or "medium").lower()

    sev_match = bool(not allowed_sevs or actual_sev in allowed_sevs)

    rc_keywords = expected.get("root_cause_keywords", [])
    combined_rc_text = (
        f"{report.suspected_root_cause} {report.summary_and_impact} {report.log_summary} {report.db_findings}"
    )
    matched_rc = _find_keyword_matches(combined_rc_text, rc_keywords)
    rc_coverage = len(matched_rc) / len(rc_keywords) if rc_keywords else 1.0

    fix_keywords = expected.get("fix_keywords", [])
    matched_fix = _find_keyword_matches(report.recommended_fix, fix_keywords)
    fix_coverage = len(matched_fix) / len(fix_keywords) if fix_keywords else 1.0

    clarifying = (report.clarifying_question or "").strip()
    has_clarifying = bool(
        clarifying
        and ("?" in clarifying or any(w in clarifying.lower() for w in ["apakah", "which", "what", "bagaimana"]))
    )

    notes: list[str] = []
    if not sev_match:
        notes.append(f"Severity mismatch: expected one of {allowed_sevs}, got '{actual_sev}'")
    if rc_coverage < 0.2:
        notes.append(f"Low root cause keyword match ({len(matched_rc)}/{len(rc_keywords)}): missing {set(rc_keywords) - set(matched_rc)}")
    if fix_coverage < 0.2:
        notes.append(f"Low remediation keyword match ({len(matched_fix)}/{len(fix_keywords)}): missing {set(fix_keywords) - set(matched_fix)}")
    if not has_clarifying and expected.get("must_have_clarifying_question", True):
        notes.append("Missing actionable clarifying question")

    passed = (
        sev_match
        and (len(matched_rc) >= 1 or not rc_keywords)
        and (len(matched_fix) >= 1 or not fix_keywords)
        and (has_clarifying or not expected.get("must_have_clarifying_question", True))
    )

    return IncidentEvaluationResult(
        incident_id=str(incident.get("id") or "?"),
        name=str(incident.get("name") or "unnamed"),
        passed=passed,
        severity_match=sev_match,
        root_cause_coverage=round(rc_coverage, 4),
        fix_coverage=round(fix_coverage, 4),
        has_clarifying_question=has_clarifying,
        matched_root_cause_keywords=matched_rc,
        matched_fix_keywords=matched_fix,
        total_tokens=int(getattr(report, "total_tokens", 0) or 0),
        cost_usd=float(getattr(report, "cost_usd", 0.0) or 0.0),
        latency_ms=int(getattr(report, "latency_ms", 0) or 0),
        actual_severity=actual_sev,
        expected_severities=allowed_sevs,
        notes=notes,
    )


def run_incident_replay(
    settings: Settings | None = None,
    *,
    dataset_path: str | None = None,
    crew: OpsIncidentCrew | None = None,
    custom_runner: Callable[[dict[str, Any]], OpsAdvisoryReport] | None = None,
) -> EvalScoreboard:
    """Execute evaluation across the golden incidents dataset."""
    cfg = settings or get_config()
    incidents = load_golden_incidents(dataset_path)
    active_crew = crew if (crew is not None or custom_runner is not None) else OpsIncidentCrew(cfg)

    results: list[IncidentEvaluationResult] = []
    total_tokens = 0
    total_cost_usd = 0.0
    total_latency_ms = 0

    for inc in incidents:
        inputs = {
            "text": inc.get("query", ""),
            "service_hint": inc.get("service_hint"),
            "order_id": inc.get("order_id"),
            "lang": inc.get("lang", "id"),
        }
        if custom_runner is not None:
            report = custom_runner(inc)
        else:
            report = active_crew.run(inputs)

        res = evaluate_incident_report(inc, report)
        results.append(res)
        total_tokens += res.total_tokens
        total_cost_usd += res.cost_usd
        total_latency_ms += res.latency_ms

    passed_count = sum(1 for r in results if r.passed)
    total_count = len(results)
    pass_rate = (passed_count / total_count * 100.0) if total_count else 0.0
    avg_latency = round(total_latency_ms / total_count) if total_count else 0

    return EvalScoreboard(
        total_incidents=total_count,
        passed_count=passed_count,
        failed_count=total_count - passed_count,
        pass_rate_pct=round(pass_rate, 2),
        total_tokens=total_tokens,
        total_cost_usd=round(total_cost_usd, 6),
        avg_latency_ms=avg_latency,
        results=results,
    )


def main() -> int:
    """CLI runner: ``python -m evals.replay [--dataset PATH] [--mock]``."""
    parser = argparse.ArgumentParser(description="Replay & evaluate ops incidents dataset.")
    parser.add_argument("--dataset", default=_DEFAULT_DATASET, help="Path to golden incidents YAML")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    parser.add_argument("--mock", action="store_true", help="Run with simulated ideal agent responses for regression verification")
    args = parser.parse_args()

    cfg = get_config()
    custom_runner = None
    if args.mock:
        def _mock_runner(inc: dict) -> OpsAdvisoryReport:
            exp = inc.get("expected") or {}
            sev = (exp.get("allowed_severities") or ["medium"])[0]
            rc = " ".join(exp.get("root_cause_keywords") or ["root", "cause"])
            fx = " ".join(exp.get("fix_keywords") or ["fix", "action"])
            return OpsAdvisoryReport(
                severity=sev,
                summary_and_impact=f"Simulated evaluation report for {inc.get('name')}",
                suspected_root_cause=f"Simulated root cause containing: {rc}",
                recommended_fix=f"Simulated fix action containing: {fx}",
                clarifying_question="Ada order ID atau trace ID spesifik yang perlu dicek?",
                total_tokens=2200,
                cost_usd=0.0012,
                latency_ms=750,
            )
        custom_runner = _mock_runner

    try:
        scoreboard = run_incident_replay(cfg, dataset_path=args.dataset, custom_runner=custom_runner)
    except ModuleNotFoundError as e:
        if "crewai" in str(e).lower():
            print(
                "[WARN] 'crewai' is not installed in this local environment.\n"
                "To run live replay against CrewAI LLM pipelines, install requirements-worker.txt:\n"
                "  pip install -r requirements-worker.txt\n"
                "Or run in mock mode to evaluate dataset and scoring metrics:\n"
                "  python -m evals.replay --mock\n"
            )
            return 2
        raise

    if args.json:
        print(json.dumps(scoreboard.to_dict(), indent=2))
    else:
        scoreboard.print_summary()

    return 0 if scoreboard.failed_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
