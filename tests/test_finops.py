"""Tests for FinOps & GCP Billing Export (BigQuery REST API + Waste Advisor + Digest)."""

from __future__ import annotations

from datetime import datetime, timezone

from agent.approvals import ApprovalStore
from agent.devops.finops import (
    analyze_finops_optimization,
    clear_billing_cache,
    fetch_gcp_billing_summary,
)
from agent.digest import build_executive_digest_payload
from agent.tools import ToolContext, dispatch_tool
from config import Settings


class _FakeHTTPResp:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.text = "ok"

    def json(self):
        return self._payload


class _FakeHTTPClient:
    def __init__(self, payload: dict):
        self.payload = payload
        self.calls: list[dict] = []

    def request(self, method, url, **kwargs):
        self.calls.append({"method": method, "url": url, **kwargs})
        return _FakeHTTPResp(200, self.payload)


def test_fetch_gcp_billing_summary_unconfigured_and_invalid_table():
    clear_billing_cache()
    res = fetch_gcp_billing_summary(Settings())
    assert res["ok"] is False
    assert res["configured"] is False

    bad = fetch_gcp_billing_summary(Settings(gcp_billing_bq_table="bad; DROP TABLE x"))
    assert bad["ok"] is False
    assert "tidak valid" in bad["error"]


def test_fetch_gcp_billing_summary_parses_bq_response_and_caches():
    clear_billing_cache()
    bq_resp = {
        "totalBytesProcessed": "1548288",
        "schema": {
            "fields": [
                {"name": "service_name"},
                {"name": "currency"},
                {"name": "gross_cost"},
                {"name": "credits"},
            ]
        },
        "rows": [
            {"f": [{"v": "Cloud SQL"}, {"v": "IDR"}, {"v": "2500000"}, {"v": "-100000"}]},
            {"f": [{"v": "Cloud Run"}, {"v": "IDR"}, {"v": "1200000"}, {"v": "0"}]},
            {"f": [{"v": "Cloud Logging"}, {"v": "IDR"}, {"v": "900000"}, {"v": "0"}]},
        ],
    }
    http = _FakeHTTPClient(bq_resp)
    cfg = Settings(
        gcp_project_id="rhs-prod",
        gcp_billing_bq_table="rhs-prod.billing_export.gcp_billing_export_v1_ABCDEF",
        gcp_monthly_budget=5_000_000,
    )
    now = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)

    res = fetch_gcp_billing_summary(
        cfg,
        token_provider=lambda: "fake-token",
        http_client=http,
        now=now,
    )
    assert res["ok"] is True
    assert res["invoice_month"] == "202612"
    assert res["currency"] == "IDR"
    assert res["gross_cost"] == 4_600_000.0
    assert res["credits"] == -100_000.0
    assert res["net_cost"] == 4_500_000.0
    assert res["budget_used_pct"] == 90.0
    assert len(res["alerts"]) == 1 and "WARNING" in res["alerts"][0]
    assert res["top_services"][0]["service"] == "Cloud SQL"
    assert res["total_bytes_processed"] == 1548288

    # Verify Free-Tier guardrails in BigQuery request payload
    req_body = http.calls[0]["json"]
    assert req_body["maximumBytesBilled"] == "200000000"
    assert req_body["parameterMode"] == "NAMED"
    assert req_body["queryParameters"][0]["parameterValue"]["value"] == "202612"

    # Second call hits cache (no extra BigQuery call)
    res2 = fetch_gcp_billing_summary(
        cfg,
        token_provider=lambda: "fake-token",
        http_client=http,
        now=now,
    )
    assert res2["net_cost"] == 4_500_000.0
    assert len(http.calls) == 1


def test_analyze_finops_optimization_detects_waste_and_budget():
    devops_metrics = {
        "ok": True,
        "cloud_run": {
            "go-ho": {
                "cpu_utilization_p95": 0.12,
                "memory_utilization_p95": 0.22,
                "billable_instance_seconds": 1800,
            }
        },
        "cloud_sql": {
            "instance": "rhs-mysql-prod",
            "cpu_utilization": 0.08,
            "active_connections": 4,
        },
    }
    billing_summary = {
        "ok": True,
        "invoice_month": "202612",
        "currency": "IDR",
        "net_cost": 4_500_000.0,
        "projected_month_end_net_cost": 9_000_000.0,
        "budget_used_pct": 90.0,
        "top_services": [
            {"service": "Cloud SQL", "net_cost": 2_400_000.0, "share_pct": 53.3},
            {"service": "Cloud Logging", "net_cost": 900_000.0, "share_pct": 20.0},
        ],
        "alerts": ["WARNING: GCP billing bulan 202612 sudah 90.0% dari budget."],
    }
    ai_metrics = {"total_cost_usd": 6.25}
    advice = analyze_finops_optimization(
        devops_metrics=devops_metrics,
        billing_summary=billing_summary,
        ai_metrics=ai_metrics,
        settings=Settings(ai_daily_budget_usd=5.0),
    )
    areas = {r["area"] for r in advice["recommendations"]}
    assert {"cloud_run", "cloud_sql", "cloud_logging", "gcp_budget", "ai_spend"} <= areas


def test_billing_tool_channel_guardrail_and_digest_section(tmp_path):
    cfg = Settings(
        client_channel_id="C_CLIENT",
        devops_channel_id="C_DEVOPS",
        audit_log_path=str(tmp_path / "audit.log"),
        approvals_db_path=str(tmp_path / "approvals.db"),
    )
    store = ApprovalStore(cfg.approvals_db_path)
    try:
        ctx = ToolContext(cfg, store)
        blocked = dispatch_tool(
            "get_gcp_billing_summary", {}, ctx, requested_by="U1", channel_id="C_CLIENT"
        )
        assert "restricted to internal DevOps/Incident channels" in blocked.get("error", "")

        allowed = dispatch_tool(
            "get_gcp_billing_summary", {}, ctx, requested_by="U1", channel_id="C_DEVOPS"
        )
        assert allowed["configured"] is False
    finally:
        store.close()

    digest = build_executive_digest_payload(
        cfg,
        billing_summary={
            "ok": True,
            "invoice_month": "202612",
            "currency": "IDR",
            "net_cost": 3_200_000.0,
            "projected_month_end_net_cost": 6_400_000.0,
            "budget_used_pct": 64.0,
            "top_services": [
                {"service": "Cloud SQL", "net_cost": 2_000_000.0, "share_pct": 62.5}
            ],
            "alerts": [],
        },
    )
    blocks_text = " ".join(
        str(b.get("text", {}).get("text", "")) for b in digest.get("blocks") or []
    )
    assert "FinOps Billing" in blocks_text
    assert "3,200,000.00 IDR" in blocks_text
    assert "Cloud SQL" in blocks_text
