"""Read-only Incident & Error Summary History tool for CrewAI agents.

Gives CrewAI agents (``log_investigator``, ``root_cause_advisor``, and
``incident_summarizer``) access to:
1. All persisted error alerts & completed RCA reports (Firestore + Redis + JSONL).
2. Optional read-only Slack channel history fallback for alerts posted before
   the incident store was enabled.

This enables both:
- Collecting & summarizing all errors for today / yesterday / last N hours.
- Cross-incident memory: checking whether an error pattern/fingerprint occurred
  previously and what its prior RCA was.
"""

from __future__ import annotations

import json
from datetime import datetime

from pydantic import BaseModel, Field

from ...incident_store import (
    IncidentStore,
    fetch_slack_error_summaries,
    make_incident_store,
    resolve_time_window,
    summarize_incidents,
)


def fetch_incident_history(
    settings,
    *,
    period: str = "today",
    hours: int | None = None,
    service: str = "",
    severity: str = "",
    include_slack_history: bool = True,
    limit: int = 30,
    incident_store: IncidentStore | None = None,
    slack_client=None,
    now: datetime | None = None,
) -> dict:
    """Query persistent incident store + optional Slack history and return summary dict."""
    tz_name = getattr(settings, "digest_timezone", "Asia/Jakarta") or "Asia/Jakarta"
    since, until, label = resolve_time_window(
        hours=hours,
        period="" if hours is not None else period,
        tz_name=tz_name,
        now=now,
    )

    store = incident_store or make_incident_store(settings)
    records = store.query_incidents(
        since=since,
        until=until,
        service=service,
        severity=severity,
        limit=min(max(1, int(limit)), 50),
        now=now,
    )

    slack_items: list[dict] = []
    slack_note = ""
    if include_slack_history:
        slack_res = fetch_slack_error_summaries(
            settings,
            since=since,
            until=until,
            slack_client=slack_client,
            limit=100,
        )
        slack_items = slack_res.get("items") or []
        if service:
            svc_l = service.strip().lower()
            slack_items = [
                it for it in slack_items if svc_l in str(it.get("service", "")).lower()
            ]
        if not slack_res.get("ok"):
            slack_note = str(
                slack_res.get("note")
                or "; ".join(slack_res.get("errors") or [])
            )

    summary = summarize_incidents(
        records,
        period_label=label,
        slack_items=slack_items,
    )
    summary["ok"] = True
    summary["since"] = since.isoformat()
    summary["until"] = until.isoformat()
    if slack_note:
        summary["slack_history_note"] = slack_note
    return summary


class IncidentHistoryToolInput(BaseModel):
    period: str = Field(
        default="today",
        description=(
            "Time window preset: 'today' (default, Asia/Jakarta), 'yesterday', "
            "or 'week'. Ignored when 'hours' is provided."
        ),
    )
    hours: int | None = Field(
        default=None,
        description="Optional lookback window in hours (1 to 168). Overrides 'period'.",
    )
    service: str = Field(
        default="",
        description="Optional service name substring filter (e.g. 'go-outlet', 'go-ho', 'pos-api').",
    )
    severity: str = Field(
        default="",
        description="Optional severity filter: low, medium, high, critical.",
    )
    include_slack_history: bool = Field(
        default=True,
        description="Also scan Slack incident/client channel history for previously posted alert cards.",
    )
    limit: int = Field(
        default=30,
        description="Maximum number of incident records to return (1 to 50).",
    )


class _FallbackIncidentHistoryTool:
    name: str = "incident_history_tool"
    description: str = (
        "Read-only tool to collect and aggregate previously sent error alerts, "
        "RCA summaries, occurrence counts, and Slack alert history for a given "
        "time window ('today', 'yesterday', 'week', or N hours) and optional service/severity."
    )
    args_schema: type[BaseModel] = IncidentHistoryToolInput

    def __init__(self, settings, incident_store: IncidentStore | None = None, slack_client=None):
        self._settings = settings
        self._incident_store = incident_store
        self._slack_client = slack_client

    def _run(
        self,
        period: str = "today",
        hours: int | None = None,
        service: str = "",
        severity: str = "",
        include_slack_history: bool = True,
        limit: int = 30,
    ) -> str:
        result = fetch_incident_history(
            self._settings,
            period=period,
            hours=hours,
            service=service,
            severity=severity,
            include_slack_history=include_slack_history,
            limit=limit,
            incident_store=self._incident_store,
            slack_client=self._slack_client,
        )
        return json.dumps(result, ensure_ascii=False, default=str)

    def run(self, **kwargs) -> str:
        return self._run(**kwargs)


def build_incident_history_tool(
    settings,
    *,
    incident_store: IncidentStore | None = None,
    slack_client=None,
):
    """Build a CrewAI-compatible ``incident_history_tool`` instance."""
    try:
        from crewai.tools import BaseTool as CrewBaseTool
    except ImportError:
        return _FallbackIncidentHistoryTool(
            settings, incident_store=incident_store, slack_client=slack_client
        )

    class CrewIncidentHistoryTool(CrewBaseTool):
        name: str = "incident_history_tool"
        description: str = _FallbackIncidentHistoryTool.description
        args_schema: type[BaseModel] = IncidentHistoryToolInput

        def _run(
            self,
            period: str = "today",
            hours: int | None = None,
            service: str = "",
            severity: str = "",
            include_slack_history: bool = True,
            limit: int = 30,
        ) -> str:
            return _FallbackIncidentHistoryTool(
                settings, incident_store=incident_store, slack_client=slack_client
            )._run(
                period=period,
                hours=hours,
                service=service,
                severity=severity,
                include_slack_history=include_slack_history,
                limit=limit,
            )

    return CrewIncidentHistoryTool()
