"""Incident Replay & Evaluation suite for AI Agent GCP.

Allows replaying historical incidents against current prompts, models, and tools
to evaluate accuracy, detect regressions, and track token cost before deployment.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .replay import (
        EvalScoreboard,
        IncidentEvaluationResult,
        evaluate_incident_report,
        load_golden_incidents,
        run_incident_replay,
    )

def __getattr__(name: str):
    if name in {
        "EvalScoreboard",
        "IncidentEvaluationResult",
        "evaluate_incident_report",
        "load_golden_incidents",
        "run_incident_replay",
    }:
        from . import replay
        return getattr(replay, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "EvalScoreboard",
    "IncidentEvaluationResult",
    "evaluate_incident_report",
    "load_golden_incidents",
    "run_incident_replay",
]
