"""Read-only GCP FinOps & Billing Summary (BigQuery REST API + Waste Advisor).

Reads actual GCP spend from a Cloud Billing Export table in BigQuery using the
lightweight BigQuery REST API (``gcp_auth.gcp_request`` — zero extra client
library dependencies) with strict Free-Tier cost guardrails:

- Always filters by ``invoice.month = @invoice_month`` (partition-friendly).
- Selects only required columns (never ``SELECT *``).
- Enforces ``maximumBytesBilled`` (default 200 MB) on every query.
- Caches responses in-memory for ``FINOPS_CACHE_TTL_SECONDS`` (default 15 min).

Also provides :func:`analyze_finops_optimization` to detect over-provisioned
Cloud Run/Cloud SQL resources, Cloud Logging spend spikes, budget overruns,
and daily AI spend alerts.
"""

from __future__ import annotations

import calendar
import re
import time
from datetime import datetime, timezone
from typing import Any

from ..tracing import traceable
from .gcp_auth import GCPAuthError, gcp_request, resolve_gcp_project

BIGQUERY_API_BASE = "https://bigquery.googleapis.com/bigquery/v2"
_SAFE_BQ_TABLE_RE = re.compile(r"^[A-Za-z0-9_-]+\.[A-Za-z0-9_]+\.[A-Za-z0-9_$-]+$")
_SAFE_MONTH_RE = re.compile(r"^\d{6}$")
_CACHE_TTL_SECONDS = 900  # 15 minutes
_DEFAULT_MAX_BYTES_BILLED = 200_000_000  # 200 MB hard cap per query

_BILLING_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def clear_billing_cache() -> None:
    """Clear the in-memory billing summary cache (used in tests)."""
    _BILLING_CACHE.clear()


def _resolve_invoice_month(month: str = "", now: datetime | None = None) -> tuple[str, datetime]:
    anchor = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    clean = (month or "").strip().replace("-", "")
    if clean and _SAFE_MONTH_RE.match(clean):
        return clean, anchor
    return anchor.strftime("%Y%m"), anchor


def _parse_bq_rows(resp: dict) -> list[dict[str, Any]]:
    """Decode BigQuery ``jobs.query`` REST response rows into plain dicts."""
    fields = ((resp.get("schema") or {}).get("fields")) or []
    col_names = [str(f.get("name") or f"col_{i}") for i, f in enumerate(fields)]
    out: list[dict[str, Any]] = []
    for row in resp.get("rows") or []:
        cells = row.get("f") or []
        item: dict[str, Any] = {}
        for idx, col in enumerate(col_names):
            item[col] = cells[idx].get("v") if idx < len(cells) and isinstance(cells[idx], dict) else None
        out.append(item)
    return out


def _build_billing_sql(table_id: str) -> str:
    return (
        "SELECT "
        "  COALESCE(service.description, 'Other') AS service_name, "
        "  COALESCE(currency, 'USD') AS currency, "
        "  SUM(cost) AS gross_cost, "
        "  SUM(IFNULL((SELECT SUM(c.amount) FROM UNNEST(credits) c), 0)) AS credits "
        f"FROM `{table_id}` "
        "WHERE invoice.month = @invoice_month "
        "GROUP BY service_name, currency "
        "ORDER BY (SUM(cost) + SUM(IFNULL((SELECT SUM(c.amount) FROM UNNEST(credits) c), 0))) DESC"
    )


@traceable(name="devops.fetch_gcp_billing_summary", run_type="tool")
def fetch_gcp_billing_summary(
    settings,
    *,
    month: str = "",
    top_n: int = 8,
    use_cache: bool = True,
    token_provider=None,
    http_client=None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Query monthly GCP spend breakdown from BigQuery Cloud Billing Export."""
    table_id = str(getattr(settings, "gcp_billing_bq_table", "") or "").strip().strip("`")
    if not table_id:
        return {
            "ok": False,
            "configured": False,
            "error": (
                "GCP_BILLING_BQ_TABLE belum dikonfigurasi. Aktifkan Cloud Billing Export "
                "ke BigQuery lalu set GCP_BILLING_BQ_TABLE=project.dataset.gcp_billing_export_v1_..."
            ),
        }
    if not _SAFE_BQ_TABLE_RE.match(table_id):
        return {
            "ok": False,
            "configured": True,
            "error": f"Format GCP_BILLING_BQ_TABLE tidak valid: {table_id!r}",
        }

    bq_project = (
        str(getattr(settings, "gcp_billing_bq_project", "") or "").strip()
        or resolve_gcp_project(settings)
        or table_id.split(".", 1)[0]
    )
    invoice_month, anchor = _resolve_invoice_month(month, now=now)
    cache_key = f"{bq_project}:{table_id}:{invoice_month}:{top_n}"

    if use_cache:
        cached = _BILLING_CACHE.get(cache_key)
        if cached and (time.monotonic() - cached[0]) < _CACHE_TTL_SECONDS:
            return dict(cached[1])

    max_bytes = max(
        10_000_000,
        int(getattr(settings, "gcp_billing_max_bytes_billed", _DEFAULT_MAX_BYTES_BILLED) or _DEFAULT_MAX_BYTES_BILLED),
    )
    url = f"{BIGQUERY_API_BASE}/projects/{bq_project}/queries"
    body = {
        "query": _build_billing_sql(table_id),
        "useLegacySql": False,
        "timeoutMs": 10000,
        "maximumBytesBilled": str(max_bytes),
        "parameterMode": "NAMED",
        "queryParameters": [
            {
                "name": "invoice_month",
                "parameterType": {"type": "STRING"},
                "parameterValue": {"value": invoice_month},
            }
        ],
    }

    try:
        resp = gcp_request(
            "POST",
            url,
            json_body=body,
            timeout=15.0,
            token_provider=token_provider,
            http_client=http_client,
        )
    except (GCPAuthError, RuntimeError, Exception) as exc:  # noqa: BLE001
        return {
            "ok": False,
            "configured": True,
            "invoice_month": invoice_month,
            "error": f"Gagal query BigQuery Billing Export: {exc}",
        }

    rows = _parse_bq_rows(resp)
    currency = "USD"
    gross_total = 0.0
    credits_total = 0.0
    services: list[dict[str, Any]] = []

    for r in rows:
        if r.get("currency"):
            currency = str(r["currency"])
        gross = float(r.get("gross_cost") or 0.0)
        cred = float(r.get("credits") or 0.0)
        net = gross + cred
        gross_total += gross
        credits_total += cred
        services.append(
            {
                "service": str(r.get("service_name") or "Other"),
                "gross_cost": round(gross, 2),
                "credits": round(cred, 2),
                "net_cost": round(net, 2),
            }
        )

    net_total = gross_total + credits_total
    services.sort(key=lambda s: s["net_cost"], reverse=True)
    for svc in services:
        svc["share_pct"] = (
            round((svc["net_cost"] / net_total) * 100.0, 1) if net_total > 0 else 0.0
        )

    # Projection for current invoice month
    yr = int(invoice_month[:4])
    mo = int(invoice_month[4:6])
    days_in_month = calendar.monthrange(yr, mo)[1]
    is_current_month = anchor.year == yr and anchor.month == mo
    elapsed_days = max(1, anchor.day) if is_current_month else days_in_month
    daily_avg = net_total / elapsed_days
    projected = daily_avg * days_in_month if is_current_month else net_total

    budget_amount = float(getattr(settings, "gcp_monthly_budget", 0.0) or 0.0)
    budget_used_pct = round((net_total / budget_amount) * 100.0, 1) if budget_amount > 0 else None

    alerts: list[str] = []
    if budget_used_pct is not None:
        if budget_used_pct >= 100.0:
            alerts.append(
                f"CRITICAL: GCP billing bulan {invoice_month} sudah {budget_used_pct}% dari budget ({net_total:,.2f} / {budget_amount:,.2f} {currency})."
            )
        elif budget_used_pct >= 80.0:
            alerts.append(
                f"WARNING: GCP billing bulan {invoice_month} sudah {budget_used_pct}% dari budget ({net_total:,.2f} / {budget_amount:,.2f} {currency})."
            )

    result: dict[str, Any] = {
        "ok": True,
        "configured": True,
        "project_id": bq_project,
        "invoice_month": invoice_month,
        "currency": currency,
        "gross_cost": round(gross_total, 2),
        "credits": round(credits_total, 2),
        "net_cost": round(net_total, 2),
        "daily_avg_net_cost": round(daily_avg, 2),
        "projected_month_end_net_cost": round(projected, 2),
        "budget_amount": round(budget_amount, 2) if budget_amount > 0 else None,
        "budget_used_pct": budget_used_pct,
        "top_services": services[: max(1, int(top_n))],
        "service_count": len(services),
        "total_bytes_processed": int(resp.get("totalBytesProcessed") or 0),
        "alerts": alerts,
    }
    if use_cache:
        _BILLING_CACHE[cache_key] = (time.monotonic(), dict(result))
    return result


def analyze_finops_optimization(
    devops_metrics: dict | None = None,
    billing_summary: dict | None = None,
    ai_metrics: dict | None = None,
    *,
    settings=None,
) -> dict[str, Any]:
    """Deterministic FinOps waste & right-sizing advisor from telemetry + billing + AI spend."""
    recommendations: list[dict[str, str]] = []

    # 1. Cloud Run over-provisioning check
    cloud_run = (devops_metrics or {}).get("cloud_run") or {}
    for svc_name, data in cloud_run.items():
        if not isinstance(data, dict):
            continue
        cpu = data.get("cpu_utilization_p95")
        mem = data.get("memory_utilization_p95")
        bill_s = data.get("billable_instance_seconds")
        if (
            cpu is not None
            and mem is not None
            and cpu < 0.20
            and mem < 0.30
            and (bill_s is None or bill_s >= 300)
        ):
            recommendations.append(
                {
                    "area": "cloud_run",
                    "target": svc_name,
                    "severity": "info",
                    "message": (
                        f"Cloud Run `{svc_name}` under-utilized (CPU p95={round(cpu*100)}%, "
                        f"RAM p95={round(mem*100)}%) — kandidat right-sizing CPU/RAM atau cek min-instances."
                    ),
                }
            )

    # 2. Cloud SQL low utilization check
    sql = (devops_metrics or {}).get("cloud_sql")
    if isinstance(sql, dict):
        sql_cpu = sql.get("cpu_utilization")
        sql_conns = sql.get("active_connections")
        if sql_cpu is not None and sql_cpu < 0.15 and (sql_conns is None or sql_conns < 10):
            recommendations.append(
                {
                    "area": "cloud_sql",
                    "target": str(sql.get("instance") or "cloud-sql"),
                    "severity": "info",
                    "message": (
                        f"Cloud SQL `{sql.get('instance', '?')}` CPU rendah ({round(sql_cpu*100)}%, "
                        f"conns={sql_conns}) — evaluasi downgrade tier atau Committed Use Discount (CUD)."
                    ),
                }
            )

    # 3. Cloud Logging spend share check (silent cost killer)
    if isinstance(billing_summary, dict) and billing_summary.get("ok"):
        for svc in billing_summary.get("top_services") or []:
            name = str(svc.get("service") or "")
            share = float(svc.get("share_pct") or 0.0)
            if "logging" in name.lower() and share >= 15.0:
                recommendations.append(
                    {
                        "area": "cloud_logging",
                        "target": name,
                        "severity": "warning",
                        "message": (
                            f"`{name}` menyumbang {share}% dari total billing — tambahkan exclusion filter "
                            "untuk log INFO/DEBUG/healthcheck di Cloud Logging."
                        ),
                    }
                )
        for alert in billing_summary.get("alerts") or []:
            recommendations.append(
                {
                    "area": "gcp_budget",
                    "target": billing_summary.get("invoice_month", ""),
                    "severity": "warning" if "WARNING" in alert else "critical",
                    "message": alert,
                }
            )

    # 4. Daily AI spend guardrail
    if isinstance(ai_metrics, dict):
        ai_cost = float(ai_metrics.get("total_cost_usd") or 0.0)
        ai_budget = float(getattr(settings, "ai_daily_budget_usd", 5.0) or 5.0)
        if ai_budget > 0 and ai_cost >= ai_budget:
            recommendations.append(
                {
                    "area": "ai_spend",
                    "target": "ai-agent",
                    "severity": "warning",
                    "message": (
                        f"Estimasi biaya AI 24 jam (${ai_cost:.4f} USD) melewati batas harian "
                        f"(${ai_budget:.2f} USD) — pertimbangkan OPS_ENGINE=graph & model tiering."
                    ),
                }
            )

    return {
        "ok": True,
        "recommendation_count": len(recommendations),
        "recommendations": recommendations,
    }
