"""Unit tests for Phase 5 DevOps Agent capabilities & open-source exporter."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from agent.approvals import ApprovalStore
from agent.devops.ci_status import correlate_recent_deploys, get_ci_status
from agent.devops.cloud_run import list_revisions
from agent.devops.gcp_metrics import fetch_gcp_metrics
from agent.devops.infra_health import check_infra_health
from agent.digest import build_executive_digest_payload
from agent.guardrails import is_devops_channel
from agent.intent import classify_intent
from agent.log_router import LogAlertEvent, attach_deploy_correlation, build_log_alert_blocks
from agent.policies import check_scale_bounds, load_policies
from agent.tools import (
    ToolContext,
    dispatch_tool,
    execute_action,
    propose_deploy,
    propose_restart,
    propose_rollback,
    propose_scale,
)
from config import Settings


class _FakeResp:
    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.text = "ok"

    def json(self):
        return self._payload


class _FakeHTTP:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return self.handler(method, url, kwargs)


def _fake_token() -> str:
    return "ya29.fake-token"


# ---------------------------------------------------------------------------
# 1. Channel separation & intent routing
# ---------------------------------------------------------------------------


def test_devops_channel_separation(tmp_path):
    store = ApprovalStore(str(tmp_path / "approvals.db"))
    settings = Settings(
        client_channel_id="C_CLIENT",
        devops_channel_id="C_DEVOPS",
        incident_channel_id="C_INCIDENT",
    )
    assert is_devops_channel("C_DEVOPS", settings) is True
    assert is_devops_channel("C_INCIDENT", settings) is True
    assert is_devops_channel("C_CLIENT", settings) is False

    ctx = ToolContext(settings, store)
    res_blocked = dispatch_tool("get_gcp_metrics", {}, ctx, requested_by="U1", channel_id="C_CLIENT")
    assert "restricted to internal DevOps" in res_blocked["error"]


def test_devops_intents():
    assert classify_intent("tolong scale backend-api ke max_instances 10") == "action_request"
    assert classify_intent("rollback backend-api ke revision lama") == "action_request"
    assert classify_intent("cek metrik cpu dan latency p95") == "status_check"
    assert classify_intent("cek slow query di db") == "status_check"


# ---------------------------------------------------------------------------
# 2. GCP Cloud Monitoring metrics (4 Golden Signals + FinOps)
# ---------------------------------------------------------------------------


def test_fetch_gcp_metrics_classifies_thresholds():
    def _handler(_method, _url, kwargs):
        f = kwargs["params"]["filter"]
        if "response_code_class=\"5xx\"" in f:
            return _FakeResp({"timeSeries": [{"points": [{"value": {"int64Value": "7"}}]}]})
        if "request_latencies" in f:
            return _FakeResp({"timeSeries": [{"points": [{"value": {"doubleValue": 2400.5}}]}]})
        if "container/cpu/utilizations" in f:
            return _FakeResp({"timeSeries": [{"points": [{"value": {"doubleValue": 0.42}}]}]})
        if "container/memory/utilizations" in f:
            return _FakeResp({"timeSeries": [{"points": [{"value": {"doubleValue": 0.65}}]}]})
        if "billable_instance_time" in f:
            return _FakeResp({"timeSeries": [{"points": [{"value": {"doubleValue": 3600.0}}]}]})
        if "database/cpu/utilization" in f:
            return _FakeResp({"timeSeries": [{"points": [{"value": {"doubleValue": 0.88}}]}]})
        if "database/disk/utilization" in f:
            return _FakeResp({"timeSeries": [{"points": [{"value": {"doubleValue": 0.60}}]}]})
        if "database/memory/utilization" in f:
            return _FakeResp({"timeSeries": [{"points": [{"value": {"doubleValue": 0.55}}]}]})
        if "database/network/connections" in f:
            return _FakeResp({"timeSeries": [{"points": [{"value": {"doubleValue": 24.0}}]}]})
        if "instance/cpu/utilization" in f:
            return _FakeResp({"timeSeries": [{"points": [{"value": {"doubleValue": 0.30}}]}]})
        return _FakeResp({"timeSeries": []})

    settings = Settings(
        gcp_project_id="demo-proj",
        gcp_cloud_run_services=["backend-api"],
        gcp_cloud_sql_instance="main-sql",
        gcp_redis_vm_name="redis-vm",
    )
    res = fetch_gcp_metrics(
        settings,
        now=datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc),
        token_provider=_fake_token,
        http_client=_FakeHTTP(_handler),
    )
    assert res["ok"] is True
    assert res["cloud_run"]["backend-api"]["http_5xx_count"] == 7
    assert res["cloud_run"]["backend-api"]["latency_p95_ms"] == 2400.5
    assert res["cloud_run"]["backend-api"]["billable_instance_seconds"] == 3600.0
    assert res["cloud_run"]["backend-api"]["status"] == "critical"
    assert res["cloud_sql"]["status"] == "critical"
    assert res["cloud_sql"]["active_connections"] == 24
    assert res["compute_vm"]["status"] == "ok"
    assert len(res["alerts"]) == 2


# ---------------------------------------------------------------------------
# 3. Infra health (DB slow queries + Redis memory/queue)
# ---------------------------------------------------------------------------


def test_check_infra_health_db_and_redis():
    class FakeDB:
        db_type = "mysql"

        def query(self, _sql):
            return [
                {"pid": 1, "user_name": "app", "state": "Query", "duration_sec": 5, "query_preview": "SELECT * FROM orders"},
                {"pid": 2, "user_name": "app", "state": "Sleep", "duration_sec": 120, "query_preview": ""},
            ]

    class FakeRedis:
        def ping(self):
            return True

        def info(self, section):
            if section == "memory":
                return {"used_memory": 50 * 1024 * 1024, "used_memory_human": "50M", "maxmemory": 256 * 1024 * 1024}
            return {"connected_clients": 12}

        def dbsize(self):
            return 140

        def llen(self, _key):
            return 3

    settings = Settings(redis_queue_name="ops_crew")
    res = check_infra_health(settings, db=FakeDB(), redis_client=FakeRedis())
    assert res["database"]["ok"] is True
    assert res["database"]["status"] == "warning"
    assert len(res["database"]["slow_queries"]) == 1
    assert res["redis"]["ok"] is True
    assert res["redis"]["status"] == "ok"
    assert res["redis"]["queue_depth"] == 3


# ---------------------------------------------------------------------------
# 4. Cloud Run list_revisions + Approval-gated Rollback / Scale / Restart / Deploy
# ---------------------------------------------------------------------------


def test_list_cloud_run_revisions():
    def _handler(_method, url, _kwargs):
        if url.endswith("/revisions"):
            return _FakeResp(
                {
                    "revisions": [
                        {
                            "name": "projects/p/locations/asia-southeast2/services/backend-api/revisions/backend-api-00002",
                            "createTime": "2026-12-01T08:00:00Z",
                            "containers": [{"image": "gcr.io/p/backend-api:v2"}],
                            "conditions": [{"type": "Ready", "state": "CONDITION_SUCCEEDED"}],
                        }
                    ]
                }
            )
        return _FakeResp(
            {
                "uri": "https://backend-api.run.app",
                "template": {"scaling": {"minInstanceCount": 1, "maxInstanceCount": 10}},
                "trafficStatuses": [{"revision": "backend-api-00002", "percent": 100}],
            }
        )

    settings = Settings(gcp_project_id="demo-proj", gcp_region="asia-southeast2")
    res = list_revisions(settings, "backend-api", token_provider=_fake_token, http_client=_FakeHTTP(_handler))
    assert res["ok"] is True
    assert res["scaling"]["min_instances"] == 1
    assert res["revisions"][0]["name"] == "backend-api-00002"
    assert res["revisions"][0]["ready"] is True


def test_approval_gated_cloud_run_rollback_scale_restart_deploy(tmp_path):
    pol_file = tmp_path / "policies.yaml"
    pol_file.write_text(
        "services:\n"
        "  backend-api:\n"
        "    platform: cloud_run\n"
        "    region: asia-southeast2\n"
        "    cloudbuild_trigger: trig-backend-api\n"
        "    actions: [restart, rollback, scale, deploy]\n"
        "    min_instances_bounds: [0, 5]\n"
        "    max_instances_bounds: [1, 20]\n",
        encoding="utf-8",
    )
    policies = load_policies(str(pol_file))
    store = ApprovalStore(str(tmp_path / "approvals.db"))
    settings = Settings(gcp_project_id="demo-proj", gcp_region="asia-southeast2")

    # Scale bounds enforced before proposal
    with pytest.raises(ValueError, match="outside policies.yaml bounds"):
        check_scale_bounds(policies, "backend-api", min_instances=10, max_instances=20)
    with pytest.raises(ValueError, match="outside policies.yaml bounds"):
        propose_scale("backend-api", 0, 50, store, "U1", "C_DEVOPS", policies=policies)

    # Create proposals (pending)
    rb = propose_rollback("backend-api", "backend-api-00001", store, "U1", "C_DEVOPS", policies=policies)
    sc = propose_scale("backend-api", 2, 10, store, "U1", "C_DEVOPS", policies=policies)
    rs = propose_restart("backend-api", store, "U1", "C_DEVOPS", policies=policies)
    dp = propose_deploy("backend-api", store, "U1", "C_DEVOPS", policies=policies, branch="main")

    # Cannot execute while pending
    with pytest.raises(PermissionError, match="not approved"):
        execute_action(rb["id"], store, settings=settings)

    # Approve and execute each via mocked HTTP
    fake_http = _FakeHTTP(lambda m, u, k: _FakeResp({"name": "operations/op-123"}))
    for rec in (rb, sc, rs, dp):
        store.approve(rec["id"], "U_APPROVER")
        res = execute_action(
            rec["id"],
            store,
            settings=settings,
            http_client=fake_http,
            token_provider=_fake_token,
        )
        assert res["returncode"] == 0
        assert res["operation"] == "operations/op-123"

    assert len(fake_http.calls) == 4
    assert fake_http.calls[0][0] == "PATCH"  # rollback
    assert fake_http.calls[1][0] == "PATCH"  # scale
    assert fake_http.calls[2][0] == "PATCH"  # restart
    assert fake_http.calls[3][0] == "POST"   # cloud build trigger


# ---------------------------------------------------------------------------
# 5. Deploy-to-incident correlation + Digest Golden Signals
# ---------------------------------------------------------------------------


def test_deploy_correlation_and_alert_card(tmp_path):
    repos_file = tmp_path / "repos.yaml"
    repos_file.write_text(
        "repos:\n"
        "  backend-api:\n"
        "    provider: github\n"
        "    repo: example-org/backend-api\n"
        "    default_branch: main\n",
        encoding="utf-8",
    )
    settings = Settings(gcp_project_id="demo-proj", repos_path=str(repos_file))
    now = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)

    def _handler(_method, url, _kwargs):
        if "cloudbuild.googleapis.com" in url:
            return _FakeResp(
                {
                    "builds": [
                        {
                            "id": "bld-1234567890",
                            "status": "SUCCESS",
                            "createTime": "2026-12-01T09:15:00Z",
                            "substitutions": {"_SERVICE_NAME": "backend-api", "BRANCH_NAME": "main", "SHORT_SHA": "abc1234"},
                        }
                    ]
                }
            )
        if "/commits" in url:
            return _FakeResp(
                [
                    {
                        "sha": "abc123456789",
                        "html_url": "https://github.com/example-org/backend-api/commit/abc1234",
                        "commit": {
                            "message": "fix: update webhook handler",
                            "author": {"name": "Alice", "date": "2026-12-01T09:10:00Z"},
                        },
                    }
                ]
            )
        return _FakeResp({"workflow_runs": []})

    http = _FakeHTTP(_handler)
    event = LogAlertEvent(
        service="backend-api",
        level="ERROR",
        message="panic: nil pointer dereference",
        status_code=500,
        timestamp="2026-12-01T09:30:00Z",
    )
    corr = attach_deploy_correlation(event, settings, now=now, token_provider=_fake_token, http_client=http)
    assert corr["correlated"] is True
    assert len(corr["recent_builds"]) == 1
    assert len(corr["recent_commits"]) == 1

    blocks = build_log_alert_blocks(event, "job-1")
    all_text = " ".join(
        b.get("text", {}).get("text", "") for b in blocks if isinstance(b.get("text"), dict)
    )
    assert "Recent Deploy / Change Correlation" in all_text
    assert "abc1234" in all_text


def test_digest_includes_golden_signals(tmp_path):
    settings = Settings(audit_log_path=str(tmp_path / "audit.log"), healthcheck_urls=[])
    fake_metrics = {
        "ok": True,
        "window_minutes": 60,
        "cloud_run": {
            "backend-api": {"http_5xx_count": 2, "latency_p95_ms": 1500.0, "billable_instance_seconds": 1800.0, "status": "warning"}
        },
        "cloud_sql": {"instance": "main-sql", "cpu_utilization": 0.45, "disk_utilization": 0.62, "active_connections": 18, "status": "ok"},
        "compute_vm": {"instance": "redis-vm", "cpu_utilization": 0.20, "status": "ok"},
    }
    payload = build_executive_digest_payload(settings, devops_metrics=fake_metrics)
    section_text = payload["blocks"][1]["text"]["text"]
    assert "Golden Signals & FinOps" in section_text
    assert "Billable=*30.0 min*" in section_text
    assert "Cloud SQL (`main-sql`)" in section_text

