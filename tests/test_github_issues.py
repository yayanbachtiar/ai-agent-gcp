"""Tests for approved GitHub Issue creation & Slack -> AI Coding Agent bridge."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
import urllib.parse

import pytest

from agent.approvals import ApprovalStore, build_approval_card, build_decided_card
from agent.crew.crew import OpsAdvisoryReport, parse_advisory_output
from agent.github_issues import (
    GitHubIssueError,
    create_github_issue,
    propose_github_issue,
)
from agent.notifier import PlatformNotifier
from agent.tools import execute_action
from agent.webhooks import WebhookRouter
from config import Settings
from worker import process_ops_job


def _sample_report(*, needs_code_fix: bool = True, target_repo_key: str = "backend-api") -> OpsAdvisoryReport:
    return OpsAdvisoryReport(
        severity="high",
        summary_and_impact="POST /orders returns HTTP 500 for outlets with null discount.",
        suspected_root_cause="Nil pointer dereference in order discount calculation.",
        recommended_fix="Guard against nil discount pointer before reading discount.Amount.",
        clarifying_question="Should null discount default to 0?",
        log_summary="panic: runtime error: invalid memory address at order.handler.go:142",
        db_findings="12 affected orders in the last 30 minutes.",
        needs_code_fix=needs_code_fix,
        target_repo_key=target_repo_key,
        issue_title="Fix nil pointer dereference on null discount in POST /orders",
        code_locations=[
            {
                "file": "src/handlers/order.handler.go",
                "line": 142,
                "reason": "Dereferences req.Discount.Amount without nil check",
            }
        ],
        task_breakdown=[
            "Add nil check for req.Discount at src/handlers/order.handler.go:142",
            "Add table-driven unit test for null discount payload",
        ],
        verification_steps=["Run `go test ./...` in ho/backend-api"],
    )


def test_parse_advisory_output_extracts_code_fix_fields():
    raw = json.dumps(
        {
            "severity": "critical",
            "summary_and_impact": "Checkout 500",
            "suspected_root_cause": "Nil pointer in handler",
            "recommended_fix": "Add nil guard",
            "clarifying_question": "Any other endpoints?",
            "needs_code_fix": True,
            "target_repo_key": "backend-api",
            "issue_title": "Fix checkout nil pointer",
            "code_locations": [{"file": "handler.go", "line": 55, "reason": "nil deref"}],
            "task_breakdown": ["Add nil check", "Add test"],
            "verification_steps": ["go test ./..."],
        }
    )
    rep = parse_advisory_output(raw)
    assert rep.needs_code_fix is True
    assert rep.target_repo_key == "backend-api"
    assert rep.issue_title == "Fix checkout nil pointer"
    assert rep.code_locations == [{"file": "handler.go", "line": 55, "reason": "nil deref"}]
    assert rep.task_breakdown == ["Add nil check", "Add test"]
    assert rep.verification_steps == ["go test ./..."]


def test_propose_github_issue_skips_when_not_needed(tmp_path):
    store = ApprovalStore(str(tmp_path / "approvals.db"))
    settings = Settings(repos_path="repos.yaml")
    rec = propose_github_issue(
        _sample_report(needs_code_fix=False),
        store,
        settings,
        requested_by="U1",
        channel_id="C1",
    )
    assert rec is None
    assert store.list_pending() == []


def test_approval_gate_blocks_unapproved_github_issue_execution(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_ISSUE_TOKEN", "tok-write")
    store = ApprovalStore(str(tmp_path / "approvals.db"))
    settings = Settings(repos_path="repos.yaml")

    rec = propose_github_issue(
        _sample_report(),
        store,
        settings,
        requested_by="U_CLIENT",
        channel_id="C_OPS",
        job_id="job-123",
    )
    assert rec is not None
    assert rec["action"] == "create_github_issue"
    assert rec["target"] == "your-org/backend-api"
    assert rec["status"] == "pending"

    # Approval card renders human-readable preview & button label.
    blocks = build_approval_card(rec)
    rendered = json.dumps(blocks)
    assert "Approve & Buat Issue" in rendered
    assert "src/handlers/order.handler.go:142" in rendered

    # Must refuse execution before approver approves!
    with pytest.raises(PermissionError):
        execute_action(rec["id"], store, settings=settings)

    # Approve and execute with mocked GitHub API.
    store.approve(rec["id"], "U_APPROVER")
    captured: dict = {}

    class FakeResp:
        status_code = 201
        text = ""

        def json(self):
            return {
                "number": 77,
                "html_url": "https://github.com/your-org/backend-api/issues/77",
                "title": "Fix nil pointer dereference on null discount in POST /orders",
            }

    def fake_post(url, headers=None, json=None, timeout=20):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return FakeResp()

    monkeypatch.setattr("requests.post", fake_post)
    result = execute_action(rec["id"], store, settings=settings)

    assert result["ok"] is True
    assert result["issue_number"] == 77
    assert captured["url"] == "https://api.github.com/repos/your-org/backend-api/issues"
    assert captured["headers"]["Authorization"] == "Bearer tok-write"
    assert "approved" in captured["json"]["labels"]
    assert "severity:high" in captured["json"]["labels"]
    assert "src/handlers/order.handler.go:142" in captured["json"]["body"]

    updated = store.get(rec["id"])
    assert updated is not None
    assert updated["status"] == "executed"
    decided_blocks = build_decided_card(updated)
    decided_json = json.dumps(decided_blocks)
    assert "https://github.com/your-org/backend-api/issues/77" in decided_json
    assert "gh issue view 77 -R your-org/backend-api" in decided_json


def test_create_github_issue_raises_when_token_missing(monkeypatch):
    monkeypatch.delenv("GITHUB_ISSUE_TOKEN", raising=False)
    with pytest.raises(GitHubIssueError, match="GITHUB_ISSUE_TOKEN"):
        create_github_issue(
            {
                "repo_key": "backend-api",
                "repo": "your-org/backend-api",
                "title": "Test",
                "body": "Body",
            },
            settings=Settings(repos_path="repos.yaml", github_issue_token=""),
        )


def test_worker_proposes_slack_card_and_approver_creates_issue(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_ISSUE_TOKEN", "tok-write")
    store = ApprovalStore(str(tmp_path / "approvals.db"))
    settings = Settings(
        repos_path="repos.yaml",
        approvals_db_path=str(tmp_path / "approvals.db"),
        audit_log_path=str(tmp_path / "audit.log"),
        slack_signing_secret="secret-xyz",
        approver_slack_user_id="U_APPROVER",
        approval_token_secret="tok-secret-123",
        github_issue_approval_enabled=True,
    )

    posted: list[dict] = []
    updated_msgs: list[dict] = []

    class FakeSlack:
        def chat_postMessage(self, **kwargs):
            posted.append(kwargs)
            return {"ok": True, "ts": f"170000.{len(posted)}"}

        def chat_update(self, **kwargs):
            updated_msgs.append(kwargs)
            return {"ok": True}

    fake_slack = FakeSlack()
    notifier = PlatformNotifier(settings, slack_client=fake_slack)

    class FakeCrew:
        def run(self, _inputs):
            return _sample_report()

    res = process_ops_job(
        {
            "job_id": "job-e2e-1",
            "platform": "slack",
            "channel_id": "C_OPS",
            "thread_ts": "170000.0",
            "user_id": "U_CLIENT",
            "text": "POST /orders error 500 di ho",
            "service_hint": "backend-api",
            "lang": "id",
        },
        settings=settings,
        approval_store=store,
        notifier=notifier,
        crew=FakeCrew(),
    )

    assert res["ok"] is True
    action_id = res["proposed_issue_action_id"]
    assert action_id is not None
    # 1st post = advisory report, 2nd post = Slack approval card
    assert len(posted) == 2
    approval_card_blocks = posted[1]["blocks"]
    approve_btn = approval_card_blocks[-1]["elements"][0]
    assert approve_btn["action_id"] == "approve_action"
    signed_val = approve_btn["value"]

    # Now simulate Approver tapping "Approve & Create Issue" in Slack!
    class FakeResp:
        status_code = 201
        text = ""

        def json(self):
            return {
                "number": 88,
                "html_url": "https://github.com/example-org/backend-ho/issues/88",
                "title": "Fix nil pointer dereference on null discount in POST /orders",
            }

    monkeypatch.setattr("requests.post", lambda *a, **kw: FakeResp())

    interaction_payload = {
        "user": {"id": "U_APPROVER"},
        "channel": {"id": "C_OPS"},
        "message": {"ts": "170000.2"},
        "actions": [{"action_id": "approve_action", "value": signed_val}],
    }
    raw_body = urllib.parse.urlencode({"payload": json.dumps(interaction_payload)}).encode("utf-8")
    ts = str(int(time.time()))
    sig = "v0=" + hmac.new(
        b"secret-xyz", f"v0:{ts}:".encode("utf-8") + raw_body, hashlib.sha256
    ).hexdigest()

    bg_tasks: list = []
    processor = WebhookRouter(settings, notifier=notifier, approval_store=store)
    status_code, body = processor.handle_slack_interaction(
        {"X-Slack-Signature": sig, "X-Slack-Request-Timestamp": ts},
        raw_body,
        lambda fn, *a, **kw: bg_tasks.append((fn, a, kw)),
    )

    assert status_code == 200
    assert body["status"] == "approved_executing_issue"
    assert len(bg_tasks) == 1

    # Run background task synchronously and verify GitHub Issue link posted to Slack!
    fn, args, kwargs = bg_tasks[0]
    fn(*args, **kwargs)

    final_rec = store.get(action_id)
    assert final_rec is not None
    assert final_rec["status"] == "executed"
    assert final_rec["result"]["issue_number"] == 88
    assert len(updated_msgs) == 1
    assert "issues/88" in updated_msgs[0]["text"]


def test_expired_github_issue_token_refreshes_card_and_forged_token_notifies(tmp_path):
    from agent.tokens import create_token

    store = ApprovalStore(str(tmp_path / "approvals.db"))
    settings = Settings(
        repos_path="repos.yaml",
        approvals_db_path=str(tmp_path / "approvals.db"),
        audit_log_path=str(tmp_path / "audit.log"),
        slack_signing_secret="secret-xyz",
        approver_slack_user_id="U_APPROVER",
        approval_token_secret="tok-secret-123",
        github_issue_approval_ttl_seconds=604800,
    )
    rec = propose_github_issue(
        _sample_report(),
        store,
        settings,
        requested_by="log-router",
        channel_id="C_OPS",
        job_id="job-exp-1",
    )
    assert rec is not None

    # Create a legitimately signed token that expired 2 hours ago.
    expired_tok = create_token(
        rec["id"], "tok-secret-123", ttl_seconds=3600, now=time.time() - 7200
    )

    posted: list[dict] = []
    updated_msgs: list[dict] = []

    class FakeSlack:
        def chat_postMessage(self, **kwargs):
            posted.append(kwargs)
            return {"ok": True, "ts": f"170000.{len(posted)}"}

        def chat_update(self, **kwargs):
            updated_msgs.append(kwargs)
            return {"ok": True}

    notifier = PlatformNotifier(settings, slack_client=FakeSlack())
    router = WebhookRouter(settings, notifier=notifier, approval_store=store)

    def _send_click(val: str):
        payload = {
            "user": {"id": "U_APPROVER"},
            "channel": {"id": "C_OPS"},
            "message": {"ts": "170000.99"},
            "actions": [{"action_id": "approve_action", "value": val}],
        }
        raw_body = urllib.parse.urlencode({"payload": json.dumps(payload)}).encode("utf-8")
        ts = str(int(time.time()))
        sig = "v0=" + hmac.new(
            b"secret-xyz", f"v0:{ts}:".encode("utf-8") + raw_body, hashlib.sha256
        ).hexdigest()
        bgs: list = []
        code, body = router.handle_slack_interaction(
            {"X-Slack-Signature": sig, "X-Slack-Request-Timestamp": ts},
            raw_body,
            lambda fn, *a, **kw: bgs.append((fn, a, kw)),
        )
        for fn, a, kw in bgs:
            fn(*a, **kw)
        return code, body

    # 1. Expired valid token -> refreshes card with 7-day token and notifies thread
    code, body = _send_click(expired_tok)
    assert code == 200
    assert body["status"] == "token_refreshed"
    assert len(updated_msgs) == 1
    assert len(posted) == 1
    assert "di-refresh" in posted[0]["text"]
    refreshed_val = updated_msgs[0]["blocks"][-1]["elements"][0]["value"]
    assert refreshed_val != expired_tok
    # Expiry should be ~7 days out (> 6 days from now)
    expiry_unix = int(refreshed_val.split(".")[2])
    assert expiry_unix > int(time.time()) + 6 * 86400

    # 2. Forged token -> refused AND notifies Slack thread (never silent, never refreshes)
    code2, body2 = _send_click(f"v1.{rec['id']}.9999999999.deadbeef")
    assert code2 == 200
    assert body2["ok"] is False
    assert len(updated_msgs) == 1  # not refreshed
    assert len(posted) == 2
    assert "tidak bisa diproses" in posted[1]["text"]
