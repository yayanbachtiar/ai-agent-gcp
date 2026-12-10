"""GCP Cloud Logging read-only tool (requires ``roles/logging.viewer``)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel, Field

ALLOWED_SEVERITIES = frozenset(
    {"DEBUG", "INFO", "NOTICE", "WARNING", "ERROR", "CRITICAL", "ALERT", "EMERGENCY"}
)
_SAFE_SERVICE_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")
_MAX_MESSAGE_CHARS = 1500


def _sanitize_filter_value(value: str) -> str:
    """Strip quotes and control chars to prevent Cloud Logging filter injection."""
    cleaned = re.sub(r'["\\\r\n\t]+', " ", (value or "")).strip()
    return cleaned[:200]


def _build_log_filter(
    *,
    service_name: str = "",
    severity: str = "ERROR",
    hours: int = 1,
    query_filter: str = "",
    now: datetime | None = None,
) -> str:
    sev = (severity or "ERROR").strip().upper()
    if sev not in ALLOWED_SEVERITIES:
        sev = "ERROR"
    clamped_hours = min(max(1, int(hours)), 168)
    anchor = now or datetime.now(timezone.utc)
    cutoff = (anchor - timedelta(hours=clamped_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")

    clauses = [f"severity>={sev}", f'timestamp>="{cutoff}"']

    svc = (service_name or "").strip()
    if svc:
        if not _SAFE_SERVICE_RE.match(svc):
            raise ValueError(f"invalid service_name for log filter: {svc!r}")
        clauses.append(
            f'(resource.labels.service_name="{svc}" OR '
            f'resource.labels.configuration_name="{svc}" OR '
            f'logName:"{svc}")'
        )

    extra = _sanitize_filter_value(query_filter)
    if extra:
        clauses.append(f'("{extra}")')

    return " AND ".join(clauses)


def _extract_entry_payload(entry: Any) -> str:
    payload = getattr(entry, "payload", None)
    if isinstance(payload, dict):
        text = json.dumps(payload, ensure_ascii=False, default=str)
    elif payload is not None:
        text = str(payload)
    else:
        text = ""
    if len(text) > _MAX_MESSAGE_CHARS:
        return text[: _MAX_MESSAGE_CHARS - 3] + "..."
    return text


def fetch_gcp_logs(
    service_name: str = "",
    severity: str = "ERROR",
    hours: int = 1,
    query_filter: str = "",
    limit: int = 25,
    project_id: str = "",
    client=None,
    now: datetime | None = None,
) -> str:
    """Fetch recent Cloud Logging entries as JSON (read-only)."""
    clamped_limit = min(max(1, int(limit)), 50)
    try:
        filter_str = _build_log_filter(
            service_name=service_name,
            severity=severity,
            hours=hours,
            query_filter=query_filter,
            now=now,
        )
    except ValueError as exc:
        return json.dumps({"ok": False, "error": str(exc)})

    if client is None:
        try:
            from google.cloud import logging as gcp_logging
        except ImportError:
            return json.dumps(
                {
                    "ok": False,
                    "error": (
                        "google-cloud-logging is not installed — "
                        "install requirements-worker.txt on the worker"
                    ),
                    "filter": filter_str,
                }
            )
        try:
            client = gcp_logging.Client(project=project_id or None)
        except Exception as exc:  # noqa: BLE001
            return json.dumps(
                {
                    "ok": False,
                    "error": f"GCP Cloud Logging unavailable: {exc}",
                    "filter": filter_str,
                }
            )

    try:
        iterator = client.list_entries(
            filter_=filter_str,
            order_by="timestamp desc",
            page_size=clamped_limit,
            max_results=clamped_limit,
        )
        entries: list[dict] = []
        for entry in iterator:
            ts = getattr(entry, "timestamp", None)
            resource = getattr(entry, "resource", None)
            labels = getattr(resource, "labels", None) if resource is not None else None
            entries.append(
                {
                    "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts or ""),
                    "severity": str(getattr(entry, "severity", "") or ""),
                    "log_name": str(getattr(entry, "log_name", "") or ""),
                    "resource_labels": dict(labels or {}),
                    "message": _extract_entry_payload(entry),
                }
            )
            if len(entries) >= clamped_limit:
                break
    except Exception as exc:  # noqa: BLE001
        return json.dumps(
            {
                "ok": False,
                "error": f"Cloud Logging query failed: {exc}",
                "filter": filter_str,
            }
        )

    return json.dumps(
        {
            "ok": True,
            "filter": filter_str,
            "count": len(entries),
            "entries": entries,
        },
        ensure_ascii=False,
    )


class GcpLogToolInput(BaseModel):
    service_name: str = Field(
        default="",
        description="Optional Cloud Run / GKE / VM service name to filter logs by.",
    )
    severity: str = Field(
        default="ERROR",
        description="Minimum log severity: DEBUG, INFO, NOTICE, WARNING, ERROR, CRITICAL.",
    )
    hours: int = Field(
        default=1,
        description="Lookback window in hours (1 to 168).",
    )
    query_filter: str = Field(
        default="",
        description="Optional substring/keyword to search inside log payloads.",
    )
    limit: int = Field(
        default=25,
        description="Maximum log entries to return (1 to 50).",
    )


class _FallbackGcpLogTool:
    name: str = "gcp_log_tool"
    description: str = (
        "Query GCP Cloud Logging (read-only) by service_name, severity, hours, "
        "and keyword query_filter to inspect stack traces and error spikes."
    )
    args_schema: type[BaseModel] = GcpLogToolInput

    def __init__(self, settings, client=None):
        self._settings = settings
        self._client = client

    def _run(
        self,
        service_name: str = "",
        severity: str = "ERROR",
        hours: int | None = None,
        query_filter: str = "",
        limit: int | None = None,
    ) -> str:
        project_id = (
            getattr(self._settings, "gcp_logging_project_id", "")
            or getattr(self._settings, "gcp_project_id", "")
        )
        default_hours = getattr(self._settings, "gcp_logging_default_hours", 1)
        default_limit = getattr(self._settings, "gcp_logging_max_entries", 25)
        return fetch_gcp_logs(
            service_name=service_name,
            severity=severity,
            hours=hours if hours is not None else default_hours,
            query_filter=query_filter,
            limit=limit if limit is not None else default_limit,
            project_id=project_id,
            client=self._client,
        )

    def run(self, **kwargs) -> str:
        return self._run(**kwargs)


def build_gcp_log_tool(settings, client=None):
    """Build a CrewAI-compatible ``gcp_log_tool`` instance."""
    try:
        from crewai.tools import BaseTool as CrewBaseTool
    except ImportError:
        return _FallbackGcpLogTool(settings, client=client)

    class CrewGcpLogTool(CrewBaseTool):
        name: str = "gcp_log_tool"
        description: str = _FallbackGcpLogTool.description
        args_schema: type[BaseModel] = GcpLogToolInput

        def _run(
            self,
            service_name: str = "",
            severity: str = "ERROR",
            hours: int | None = None,
            query_filter: str = "",
            limit: int | None = None,
        ) -> str:
            return _FallbackGcpLogTool(settings, client=client)._run(
                service_name=service_name,
                severity=severity,
                hours=hours,
                query_filter=query_filter,
                limit=limit,
            )

    return CrewGcpLogTool()
