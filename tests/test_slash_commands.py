"""Tests for direct zero-LLM Slack Slash Commands (/rudi billing, metrics, p95, p99, infra, finops)."""

from __future__ import annotations

import urllib.parse

from agent.slash_commands import (
    build_billing_blocks_payload,
    build_finops_blocks_payload,
    build_metrics_blocks_payload,
    parse_devops_slash_command,
    post_slack_response_url,
)
from agent.webhooks import WebhookRouter
from config import Settings


def test_parse_devops_slash_command_variants():
    assert parse_devops_slash_command("billing") == {
        "command": "billing",
        "in_channel": False,
        "raw_text": "billing",
        "month": "",
    }
    assert parse_devops_slash_command("billing 2026-11 share") == {
        "command": "billing",
        "in_channel": True,
        "raw_text": "billing 2026-11 share",
        "month": "202611",
    }
    assert parse_devops_slash_command("p99 go-outlet 6h share") == {
        "command": "metrics",
        "in_channel": True,
        "raw_text": "p99 go-outlet 6h share",
        "service": "go-outlet",
        "minutes": 360,
    }
    assert parse_devops_slash_command("latency 15m") == {
        "command": "metrics",
        "in_channel": False,
        "raw_text": "latency 15m",
        "service": "",
        "minutes": 15,
    }
    assert parse_devops_slash_command("infra mysql share") == {
        "command": "infra",
        "in_channel": True,
        "raw_text": "infra mysql share",
        "target": "db",
    }
    assert parse_devops_slash_command("finops") == {
        "command": "finops",
        "in_channel": False,
        "raw_text": "finops",
    }
    # Conversational / non-devops commands must return None
    assert parse_devops_slash_command("help") is None
    assert parse_devops_slash_command("tolong cek order 12345") is None


def test_metrics_and_billing_and_finops_block_builders():
    metrics_payload = build_metrics_blocks_payload(
        {
            "ok": True,
            "project_id": "rhs-prod",
            "window_minutes": 60,
            "cloud_run": {
                "go-outlet": {
                    "status": "ok",
                    "http_total_count": 12450,
                    "http_5xx_count": 2,
                    "error_rate_pct": 0.016,
                    "latency_p50_ms": 42.0,
                    "latency_p95_ms": 185.0,
                    "latency_p99_ms": 610.0,
                    "cpu_utilization_p95": 0.34,
                    "memory_utilization_p95": 0.48,
                    "billable_instance_seconds": 3492.0,
                }
            },
        },
        in_channel=True,
    )
    assert metrics_payload["response_type"] == "in_channel"
    text_blob = " ".join(
        str(b.get("text", {}).get("text", "")) for b in metrics_payload["blocks"]
    )
    assert "p50 `42ms`" in text_blob
    assert "p95 `185ms`" in text_blob
    assert "p99 `610ms`" in text_blob
    assert "12,450 req" in text_blob

    billing_payload = build_billing_blocks_payload(
        {
            "ok": True,
            "invoice_month": "202612",
            "currency": "IDR",
            "gross_cost": 4_600_000.0,
            "credits": -100_000.0,
            "net_cost": 4_500_000.0,
            "projected_month_end_net_cost": 9_000_000.0,
            "budget_amount": 5_000_000.0,
            "budget_used_pct": 90.0,
            "top_services": [
                {"service": "Cloud SQL", "net_cost": 2_400_000.0, "share_pct": 53.3}
            ],
            "total_bytes_processed": 1_572_864,
            "alerts": ["WARNING: budget 90%"],
        }
    )
    assert billing_payload["response_type"] == "ephemeral"
    assert "4,500,000.00 IDR" in billing_payload["text"]

    finops_payload = build_finops_blocks_payload(
        billing=None,
        ai_metrics={"llm_calls": 12, "total_tokens": 15000, "total_cost_usd": 0.045},
        advice={
            "recommendations": [
                {"area": "cloud_run", "severity": "info", "message": "Right-size go-ho"}
            ]
        },
    )
    finops_blob = " ".join(
        str(b.get("text", {}).get("text", "")) for b in finops_payload["blocks"]
    )
    assert "Right-size go-ho" in finops_blob


def test_webhook_slash_command_guardrail_and_async_response_url(tmp_path, monkeypatch):
    settings = Settings(
        slack_signing_secret="",
        client_channel_id="C_CLIENT",
        devops_channel_id="C_DEVOPS",
        audit_log_path=str(tmp_path / "audit.log"),
        approvals_db_path=str(tmp_path / "approvals.db"),
    )
    router = WebhookRouter(settings)
    bg_tasks = []

    def schedule_bg(fn, *args, **kwargs):
        bg_tasks.append((fn, args, kwargs))

    # 1. Blocked in client channel
    client_body = urllib.parse.urlencode(
        {
            "command": "/rudi",
            "text": "billing",
            "user_id": "U1",
            "channel_id": "C_CLIENT",
            "response_url": "https://hooks.slack.com/commands/test",
        }
    ).encode("utf-8")
    s1, b1 = router.handle_slack_command({}, client_body, schedule_bg)
    assert s1 == 200
    assert b1["response_type"] == "ephemeral"
    assert "internal DevOps/Incident" in b1["text"]
    assert bg_tasks == []

    # 2. Allowed in DevOps channel -> immediate ack + async background fetch -> response_url POST
    posted_urls: list[tuple[str, dict]] = []

    class _FakeResp:
        status_code = 200

    class _FakeReq:
        def post(self, url, json=None, timeout=10.0):
            posted_urls.append((url, json))
            return _FakeResp()

    monkeypatch.setattr(
        "agent.slash_commands.post_slack_response_url",
        lambda url, payload, **kw: post_slack_response_url(url, payload, http_client=_FakeReq()),
    )

    devops_body = urllib.parse.urlencode(
        {
            "command": "/rudi",
            "text": "finops share",
            "user_id": "U1",
            "channel_id": "C_DEVOPS",
            "response_url": "https://hooks.slack.com/commands/devops-ok",
        }
    ).encode("utf-8")
    s2, b2 = router.handle_slack_command({}, devops_body, schedule_bg)
    assert s2 == 200
    assert b2["response_type"] == "ephemeral"
    assert "FinOps" in b2["text"]
    assert len(bg_tasks) == 1

    fn, args, kwargs = bg_tasks[0]
    fn(*args, **kwargs)
    assert len(posted_urls) == 1
    assert posted_urls[0][0] == "https://hooks.slack.com/commands/devops-ok"
    assert posted_urls[0][1]["response_type"] == "in_channel"
    assert any(
        "FinOps Overview" in str(b.get("text", {}).get("text", ""))
        for b in posted_urls[0][1]["blocks"]
    )
