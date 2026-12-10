"""Read-only GCP Cloud Monitoring metrics (4 Golden Signals + Saturation + FinOps).

Queries Google Cloud Monitoring v3 REST API for:
- Cloud Run: HTTP 5xx count, Latency p95 (ms), CPU & Memory utilization, Billable instance time
- Cloud SQL: CPU utilization, Memory utilization, Disk utilization, Active connections
- Compute Engine VM (e.g. Redis VM): CPU utilization

Requires ``roles/monitoring.viewer`` on the service account.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from .gcp_auth import GCPAuthError, MONITORING_READ_SCOPE, gcp_request, resolve_gcp_project

_MONITORING_BASE = "https://monitoring.googleapis.com/v3"
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")

# SRE alert thresholds (used to tag each signal as ok / warning / critical).
THRESHOLDS = {
    "cloud_run_cpu": (0.75, 0.85),
    "cloud_run_memory": (0.75, 0.90),
    "cloud_run_latency_p95_ms": (1000.0, 2000.0),
    "cloud_run_latency_p99_ms": (3000.0, 8000.0),
    "cloud_run_5xx": (1.0, 5.0),
    "cloud_sql_cpu": (0.70, 0.85),
    "cloud_sql_memory": (0.80, 0.90),
    "cloud_sql_disk": (0.75, 0.85),
    "vm_cpu": (0.65, 0.80),
}


def _classify(value: float | None, warn: float, crit: float) -> str:
    if value is None:
        return "unknown"
    if value >= crit:
        return "critical"
    if value >= warn:
        return "warning"
    return "ok"


def _extract_point_value(point: dict) -> float | None:
    val = point.get("value") or {}
    for key in ("doubleValue", "int64Value"):
        if key in val and val[key] is not None:
            try:
                return float(val[key])
            except (TypeError, ValueError):
                return None
    dist = val.get("distributionValue")
    if isinstance(dist, dict) and dist.get("mean") is not None:
        try:
            return float(dist["mean"])
        except (TypeError, ValueError):
            return None
    return None


def _latest_value(series_list: list[dict], *, sum_across_series: bool = False) -> float | None:
    values: list[float] = []
    for ts in series_list or []:
        points = ts.get("points") or []
        if not points:
            continue
        v = _extract_point_value(points[0])
        if v is not None:
            values.append(v)
    if not values:
        return None
    return sum(values) if sum_across_series else max(values)


def _query_timeseries(
    project_id: str,
    metric_filter: str,
    *,
    minutes: int = 60,
    aligner: str = "ALIGN_MEAN",
    reducer: str = "REDUCE_NONE",
    now: datetime | None = None,
    token_provider: Callable[[], str] | None = None,
    http_client=None,
) -> list[dict]:
    anchor = now or datetime.now(timezone.utc)
    start = anchor - timedelta(minutes=minutes)
    period_s = max(60, min(minutes * 60, 3600))
    params: dict[str, Any] = {
        "filter": metric_filter,
        "interval.startTime": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "interval.endTime": anchor.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "aggregation.alignmentPeriod": f"{period_s}s",
        "aggregation.perSeriesAligner": aligner,
    }
    if reducer and reducer != "REDUCE_NONE":
        params["aggregation.crossSeriesReducer"] = reducer
    url = f"{_MONITORING_BASE}/projects/{project_id}/timeSeries"
    data = gcp_request(
        "GET",
        url,
        params=params,
        token_provider=token_provider,
        scopes=(MONITORING_READ_SCOPE,),
        http_client=http_client,
    )
    return list(data.get("timeSeries") or [])


def fetch_gcp_metrics(
    settings,
    *,
    service: str = "",
    minutes: int | None = None,
    include_sql: bool = True,
    include_vm: bool = True,
    now: datetime | None = None,
    token_provider: Callable[[], str] | None = None,
    http_client=None,
) -> dict:
    """Fetch 4 Golden Signals + saturation + billable time from GCP Cloud Monitoring.

    Never raises on transient/config errors — returns ``{"ok": False, "error": ...}``.
    """
    project_id = resolve_gcp_project(settings)
    if not project_id:
        return {
            "ok": False,
            "error": "GCP_PROJECT_ID is not configured; cannot query Cloud Monitoring.",
        }

    svc = (service or "").strip()
    if svc and not _SAFE_NAME_RE.match(svc):
        return {"ok": False, "error": f"invalid service name: {svc!r}"}

    window_min = min(
        max(5, int(minutes or getattr(settings, "devops_metrics_window_minutes", 60) or 60)),
        1440,
    )
    services_to_check = (
        [svc]
        if svc
        else list(getattr(settings, "gcp_cloud_run_services", []) or [])
    )
    sql_instance = (getattr(settings, "gcp_cloud_sql_instance", "") or "").strip()
    redis_vm = (getattr(settings, "gcp_redis_vm_name", "") or "").strip()

    report: dict[str, Any] = {
        "ok": True,
        "project_id": project_id,
        "window_minutes": window_min,
        "cloud_run": {},
        "cloud_sql": None,
        "compute_vm": None,
        "alerts": [],
        "errors": [],
    }

    def _safe_query(metric_filter: str, aligner: str, reducer: str = "REDUCE_NONE"):
        return _query_timeseries(
            project_id,
            metric_filter,
            minutes=window_min,
            aligner=aligner,
            reducer=reducer,
            now=now,
            token_provider=token_provider,
            http_client=http_client,
        )

    try:
        # 1. Cloud Run metrics (per service, or project-wide summary if list empty)
        targets = services_to_check if services_to_check else ["*"]
        for target in targets:
            svc_clause = (
                f' AND resource.labels.service_name="{target}"' if target != "*" else ""
            )
            label = target if target != "*" else "all_services"
            entry: dict[str, Any] = {}

            # Total request count (traffic volume in window)
            s_req = _safe_query(
                'metric.type="run.googleapis.com/request_count"'
                ' AND resource.type="cloud_run_revision"'
                f"{svc_clause}",
                aligner="ALIGN_SUM",
                reducer="REDUCE_SUM",
            )
            req_total = _latest_value(s_req, sum_across_series=True)
            entry["http_total_count"] = int(round(req_total)) if req_total is not None else None

            # 5xx error count & error rate (%)
            s_5xx = _safe_query(
                'metric.type="run.googleapis.com/request_count"'
                ' AND resource.type="cloud_run_revision"'
                ' AND metric.labels.response_code_class="5xx"'
                f"{svc_clause}",
                aligner="ALIGN_SUM",
                reducer="REDUCE_SUM",
            )
            err_5xx = _latest_value(s_5xx, sum_across_series=True)
            entry["http_5xx_count"] = int(round(err_5xx)) if err_5xx is not None else 0
            if entry["http_total_count"] and entry["http_total_count"] > 0:
                entry["error_rate_pct"] = round(
                    (entry["http_5xx_count"] / entry["http_total_count"]) * 100.0, 3
                )
            else:
                entry["error_rate_pct"] = 0.0

            # Latency p50 / p95 / p99 (ms) — median, high-percentile, and tail latency
            s_lat_p50 = _safe_query(
                'metric.type="run.googleapis.com/request_latencies"'
                ' AND resource.type="cloud_run_revision"'
                f"{svc_clause}",
                aligner="ALIGN_PERCENTILE_50",
            )
            lat_p50 = _latest_value(s_lat_p50)
            entry["latency_p50_ms"] = round(lat_p50, 1) if lat_p50 is not None else None

            s_lat = _safe_query(
                'metric.type="run.googleapis.com/request_latencies"'
                ' AND resource.type="cloud_run_revision"'
                f"{svc_clause}",
                aligner="ALIGN_PERCENTILE_95",
            )
            lat_p95 = _latest_value(s_lat)
            entry["latency_p95_ms"] = round(lat_p95, 1) if lat_p95 is not None else None

            s_lat_p99 = _safe_query(
                'metric.type="run.googleapis.com/request_latencies"'
                ' AND resource.type="cloud_run_revision"'
                f"{svc_clause}",
                aligner="ALIGN_PERCENTILE_99",
            )
            lat_p99 = _latest_value(s_lat_p99)
            entry["latency_p99_ms"] = round(lat_p99, 1) if lat_p99 is not None else None

            # CPU utilization (p95, 0.0 - 1.0)
            s_cpu = _safe_query(
                'metric.type="run.googleapis.com/container/cpu/utilizations"'
                ' AND resource.type="cloud_run_revision"'
                f"{svc_clause}",
                aligner="ALIGN_PERCENTILE_95",
            )
            cpu = _latest_value(s_cpu)
            entry["cpu_utilization_p95"] = round(cpu, 3) if cpu is not None else None

            # Memory utilization (p95, 0.0 - 1.0)
            s_mem = _safe_query(
                'metric.type="run.googleapis.com/container/memory/utilizations"'
                ' AND resource.type="cloud_run_revision"'
                f"{svc_clause}",
                aligner="ALIGN_PERCENTILE_95",
            )
            mem = _latest_value(s_mem)
            entry["memory_utilization_p95"] = round(mem, 3) if mem is not None else None

            # Billable instance time (seconds in window) — FinOps signal
            s_bill = _safe_query(
                'metric.type="run.googleapis.com/container/billable_instance_time"'
                ' AND resource.type="cloud_run_revision"'
                f"{svc_clause}",
                aligner="ALIGN_SUM",
                reducer="REDUCE_SUM",
            )
            bill_s = _latest_value(s_bill, sum_across_series=True)
            entry["billable_instance_seconds"] = round(bill_s, 1) if bill_s is not None else None

            # Evaluate status flags (including p99 tail latency)
            statuses = [
                _classify(entry["http_5xx_count"], *THRESHOLDS["cloud_run_5xx"]),
                _classify(entry["latency_p95_ms"], *THRESHOLDS["cloud_run_latency_p95_ms"]),
                _classify(entry["latency_p99_ms"], *THRESHOLDS["cloud_run_latency_p99_ms"]),
                _classify(entry["cpu_utilization_p95"], *THRESHOLDS["cloud_run_cpu"]),
                _classify(entry["memory_utilization_p95"], *THRESHOLDS["cloud_run_memory"]),
            ]
            if "critical" in statuses:
                entry["status"] = "critical"
                report["alerts"].append(f"Cloud Run `{label}` has critical signal(s)")
            elif "warning" in statuses:
                entry["status"] = "warning"
                report["alerts"].append(f"Cloud Run `{label}` has elevated signal(s)")
            else:
                entry["status"] = "ok"

            report["cloud_run"][label] = entry

        # 2. Cloud SQL metrics
        if include_sql and sql_instance and _SAFE_NAME_RE.match(sql_instance):
            db_id = (
                sql_instance
                if ":" in sql_instance
                else f"{project_id}:{sql_instance}"
            )
            sql_base = f'resource.type="cloudsql_database" AND resource.labels.database_id="{db_id}"'
            sql_cpu = _latest_value(
                _safe_query(f'metric.type="cloudsql.googleapis.com/database/cpu/utilization" AND {sql_base}', "ALIGN_MEAN")
            )
            sql_mem = _latest_value(
                _safe_query(f'metric.type="cloudsql.googleapis.com/database/memory/utilization" AND {sql_base}', "ALIGN_MEAN")
            )
            sql_disk = _latest_value(
                _safe_query(f'metric.type="cloudsql.googleapis.com/database/disk/utilization" AND {sql_base}', "ALIGN_MEAN")
            )
            sql_conns = _latest_value(
                _safe_query(f'metric.type="cloudsql.googleapis.com/database/network/connections" AND {sql_base}', "ALIGN_MEAN")
            )
            sql_statuses = [
                _classify(sql_cpu, *THRESHOLDS["cloud_sql_cpu"]),
                _classify(sql_mem, *THRESHOLDS["cloud_sql_memory"]),
                _classify(sql_disk, *THRESHOLDS["cloud_sql_disk"]),
            ]
            sql_status = (
                "critical" if "critical" in sql_statuses
                else "warning" if "warning" in sql_statuses
                else "ok"
            )
            if sql_status != "ok":
                report["alerts"].append(f"Cloud SQL `{sql_instance}` status={sql_status}")
            report["cloud_sql"] = {
                "instance": sql_instance,
                "cpu_utilization": round(sql_cpu, 3) if sql_cpu is not None else None,
                "memory_utilization": round(sql_mem, 3) if sql_mem is not None else None,
                "disk_utilization": round(sql_disk, 3) if sql_disk is not None else None,
                "active_connections": int(round(sql_conns)) if sql_conns is not None else None,
                "status": sql_status,
            }

        # 3. Compute Engine VM (Redis server) metrics
        if include_vm and redis_vm and _SAFE_NAME_RE.match(redis_vm):
            vm_cpu = _latest_value(
                _safe_query(
                    'metric.type="compute.googleapis.com/instance/cpu/utilization"'
                    ' AND resource.type="gce_instance"'
                    f' AND metric.labels.instance_name="{redis_vm}"',
                    "ALIGN_MEAN",
                )
            )
            vm_status = _classify(vm_cpu, *THRESHOLDS["vm_cpu"])
            if vm_status in ("warning", "critical"):
                report["alerts"].append(f"VM `{redis_vm}` CPU status={vm_status}")
            report["compute_vm"] = {
                "instance": redis_vm,
                "cpu_utilization": round(vm_cpu, 3) if vm_cpu is not None else None,
                "status": vm_status,
            }

    except GCPAuthError as exc:
        return {"ok": False, "project_id": project_id, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "project_id": project_id, "error": f"Cloud Monitoring query failed: {exc}"}

    return report
