"""Unit tests for Cloud Build post-deploy notification routing (Watch Tower + client threads)."""

from __future__ import annotations

from types import SimpleNamespace

from agent.deploy_router import (
    build_client_reply_text,
    build_watch_tower_blocks,
    enrich_deploy_event_from_github,
    extract_commit_trailers,
    parse_deploy_notify_payload,
    parse_slack_thread,
    verify_deploy_webhook_secret,
)
from agent.webhooks import WebhookRouter


class _FakeNotifier:
    def __init__(self):
        self.texts: list[tuple] = []
        self.blocks: list[tuple] = []

    def send_text(self, platform, channel_id, text, *, thread_ts=None, reply_to_message_id=None):
        self.texts.append((platform, channel_id, text, thread_ts))
        return "1700000000.000001"

    def send_blocks(self, platform, channel_id, text, blocks, *, thread_ts=None):
        self.blocks.append((platform, channel_id, text, blocks, thread_ts))
        return "1700000000.000002"


def _make_settings(tmp_path=None, **overrides):
    audit_path = str(tmp_path / "audit.log") if tmp_path is not None else "/tmp/rhs_test_audit.log"
    base = {
        "slack_bot_token": "xoxb-test",
        "slack_signing_secret": "",
        "client_channel_id": "C0CLIENT001",
        "audit_channel_id": "C0WATCH0001",
        "devops_channel_id": "C0WATCH0001",
        "watch_tower_channel_id": "",
        "incident_channel_id": "",
        "log_webhook_secret": "log-secret",
        "deploy_webhook_secret": "deploy-secret",
        "redis_url": "",
        "approvals_backend": "file",
        "audit_backend": "file",
        "audit_log_path": audit_path,
        "crew_enabled": False,
        "crew_execution_mode": "inline",
        "dedup_ttl_seconds": 3600,
        "approval_ttl_seconds": 3600,
        "session_ttl_seconds": 86400,
        "repos_path": "repos.yaml",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_parse_slack_thread_formats():
    assert parse_slack_thread(
        "https://example.slack.com/archives/C0CLIENT001/p1796193963881969"
    ) == ("C0CLIENT001", "1796193963.881969")
    assert parse_slack_thread("C0CLIENT001/1796193963.881969") == (
        "C0CLIENT001",
        "1796193963.881969",
    )
    assert parse_slack_thread("C0CLIENT001:p1796193963881969") == (
        "C0CLIENT001",
        "1796193963.881969",
    )
    assert parse_slack_thread("not-a-thread") is None


def test_extract_commit_trailers_and_parse_payload():
    msg = (
        "fix(debt): allow exact rupiah amount\n\n"
        "Slack-Thread: https://example.slack.com/archives/C0CLIENT001/p1796193963881969\n"
        "Slack-Mention: U0USER00001\n"
        "Client-Note: Input nominal pembayaran hutang sudah akurat hingga perak.\n"
    )
    trailers = extract_commit_trailers(msg)
    assert len(trailers["slack_thread"]) == 1
    assert trailers["slack_mention"] == ["U0USER00001"]

    event = parse_deploy_notify_payload(
        {
            "service": "outlet-production",
            "repo": "example-org/outlet",
            "branch": "production",
            "commit_sha": "18eb9acd12345678",
            "version": "v1.28.3",
            "bump": "patch",
            "status": "success",
            "build_id": "build-123",
            "author": "dev",
            "commit_message": msg,
            "changelog": ["fix(debt): allow exact rupiah amount"],
        }
    )
    assert event.commit_sha == "18eb9acd12345678"
    assert event.slack_threads == [("C0CLIENT001", "1796193963.881969")]
    assert event.slack_mentions == ["<@U0USER00001>"]
    assert "akurat hingga perak" in event.client_note

    reply = build_client_reply_text(event)
    assert "<@U0USER00001>" in reply
    assert "v1.28.3" in reply
    assert "akurat hingga perak" in reply

    fallback, blocks = build_watch_tower_blocks(
        event, replied_threads=[("C0CLIENT001", "1796193963.881969")]
    )
    assert "outlet-production" in fallback
    assert any("Changelog" in str(b) for b in blocks)
    assert any("C0CLIENT001" in str(b) for b in blocks)


def test_verify_deploy_webhook_secret():
    assert verify_deploy_webhook_secret("sec", {"Authorization": "Bearer sec"})
    assert verify_deploy_webhook_secret("sec", {"X-Webhook-Secret": "sec"})
    assert verify_deploy_webhook_secret("sec", {}, query_token="sec")
    assert not verify_deploy_webhook_secret("sec", {"Authorization": "Bearer wrong"})


def test_router_replies_to_client_thread_and_posts_watch_tower():
    notifier = _FakeNotifier()
    router = WebhookRouter(_make_settings(), notifier=notifier)

    scheduled = []

    def run_bg(fn, *args, **kwargs):
        scheduled.append((fn, args, kwargs))
        fn(*args, **kwargs)

    status, body = router.handle_deploy_notify(
        {"Authorization": "Bearer deploy-secret"},
        {
            "service": "outlet-production",
            "repo": "example-org/outlet",
            "branch": "production",
            "commit_sha": "18eb9acd",
            "version": "v1.28.3",
            "bump": "patch",
            "status": "success",
            "build_id": "b-001",
            "commit_message": (
                "fix(debt): allow exact rupiah\n\n"
                "Slack-Thread: https://example.slack.com/archives/C0CLIENT001/p1796193963881969\n"
                "Slack-Mention: U0USER00001\n"
            ),
            "changelog": ["fix(debt): allow exact rupiah"],
        },
        run_bg,
    )
    assert status == 202
    assert body["ok"] is True
    assert body["watch_tower_channel"] == "C0WATCH0001"
    assert body["client_threads"] == ["C0CLIENT001/1796193963.881969"]
    # Client thread got a reply AND Watch Tower got the deploy card.
    assert len(notifier.texts) == 1
    assert notifier.texts[0][1] == "C0CLIENT001"
    assert notifier.texts[0][3] == "1796193963.881969"
    assert len(notifier.blocks) == 1
    assert notifier.blocks[0][1] == "C0WATCH0001"


def test_router_without_thread_goes_only_to_watch_tower():
    notifier = _FakeNotifier()
    router = WebhookRouter(_make_settings(), notifier=notifier)

    status, body = router.handle_deploy_notify(
        {"Authorization": "Bearer deploy-secret"},
        {
            "service": "outlet-be",
            "repo": "example-org/outlet-backend-v2",
            "branch": "main",
            "commit_sha": "3774f02",
            "version": "v1.0.1",
            "bump": "patch",
            "status": "success",
            "build_id": "b-002",
            "commit_message": "fix: resolve COA tipe truncation",
            "changelog": ["fix: resolve COA tipe truncation"],
        },
        lambda fn, *a, **kw: fn(*a, **kw),
    )
    assert status == 202
    assert body["client_threads"] == []
    assert len(notifier.texts) == 0
    assert len(notifier.blocks) == 1


def test_enrich_deploy_event_from_github_fills_missing_metadata():
    event = parse_deploy_notify_payload(
        {
            "service": "outlet-production",
            "repo": "example-org/outlet",
            "branch": "production",
            "commit_sha": "18eb9acd1234567890",
            "status": "success",
            "build_id": "b-005",
        }
    )

    def fake_fetch(url, token):
        if "/commits/" in url:
            return {
                "commit": {
                    "message": (
                        "fix(debt): exact rupiah\n\n"
                        "Slack-Thread: https://example.slack.com/archives/C0CLIENT001/p1796193963881969\n"
                        "Slack-Mention: U0USER00001\n"
                    ),
                    "author": {"name": "Dev"},
                }
            }
        if "/releases/latest" in url:
            return {
                "tag_name": "v1.29.2",
                "html_url": "https://github.com/example-org/outlet/releases/tag/v1.29.2",
                "body": "## Release v1.29.2\n### Bug Fixes\n- fix(debt): exact rupiah (`18eb9acd`)\n",
            }
        return None

    enriched = enrich_deploy_event_from_github(event, fetch_json=fake_fetch)
    assert enriched.version == "v1.29.2"
    assert enriched.author == "Dev"
    assert enriched.commit_sha == "18eb9acd"
    assert enriched.slack_threads == [("C0CLIENT001", "1796193963.881969")]
    assert enriched.slack_mentions == ["<@U0USER00001>"]
    assert enriched.changelog == ["fix(debt): exact rupiah (`18eb9acd`)"]
    assert notifier.blocks[0][1] == "C0WATCH0001"


def test_router_failed_deploy_never_replies_to_client_thread():
    notifier = _FakeNotifier()
    router = WebhookRouter(_make_settings(), notifier=notifier)

    status, body = router.handle_deploy_notify(
        {"Authorization": "Bearer deploy-secret"},
        {
            "service": "outlet-production",
            "status": "deploy_failed",
            "build_id": "b-003",
            "commit_message": (
                "fix(debt): broken build\n\n"
                "Slack-Thread: https://example.slack.com/archives/C0CLIENT001/p1796193963881969\n"
            ),
        },
        lambda fn, *a, **kw: fn(*a, **kw),
    )
    assert status == 202
    assert body["client_threads"] == []
    assert len(notifier.texts) == 0
    assert len(notifier.blocks) == 1


def test_enrich_deploy_event_from_github_fills_missing_metadata():
    event = parse_deploy_notify_payload(
        {
            "service": "outlet-production",
            "repo": "example-org/outlet",
            "branch": "production",
            "commit_sha": "18eb9acd1234567890",
            "status": "success",
            "build_id": "b-005",
        }
    )

    def fake_fetch(url, token):
        if "/commits/" in url:
            return {
                "commit": {
                    "message": (
                        "fix(debt): exact rupiah\n\n"
                        "Slack-Thread: https://example.slack.com/archives/C0CLIENT001/p1796193963881969\n"
                        "Slack-Mention: U0USER00001\n"
                    ),
                    "author": {"name": "Dev"},
                }
            }
        if "/releases/latest" in url:
            return {
                "tag_name": "v1.29.2",
                "html_url": "https://github.com/example-org/outlet/releases/tag/v1.29.2",
                "body": "## Release v1.29.2\n### Bug Fixes\n- fix(debt): exact rupiah (`18eb9acd`)\n",
            }
        return None

    enriched = enrich_deploy_event_from_github(event, fetch_json=fake_fetch)
    assert enriched.version == "v1.29.2"
    assert enriched.author == "Dev"
    assert enriched.commit_sha == "18eb9acd"
    assert enriched.slack_threads == [("C0CLIENT001", "1796193963.881969")]
    assert enriched.slack_mentions == ["<@U0USER00001>"]
    assert enriched.changelog == ["fix(debt): exact rupiah (`18eb9acd`)"]
    assert notifier.blocks[0][1] == "C0WATCH0001"


def test_router_rejects_bad_secret_and_unlisted_channel():
    notifier = _FakeNotifier()
    router = WebhookRouter(_make_settings(), notifier=notifier)

    status, _ = router.handle_deploy_notify(
        {"Authorization": "Bearer nope"},
        {"service": "outlet-be"},
        lambda fn, *a, **kw: fn(*a, **kw),
    )
    assert status == 401

    status, body = router.handle_deploy_notify(
        {"Authorization": "Bearer deploy-secret"},
        {
            "service": "outlet-be",
            "status": "success",
            "build_id": "b-004",
            "commit_message": "fix: x\n\nSlack-Thread: C9999999999/1796193963.881969\n",
        },
        lambda fn, *a, **kw: fn(*a, **kw),
    )
    assert status == 202
    assert body["client_threads"] == []
    assert body["skipped_threads"] == ["C9999999999/1796193963.881969"]
    assert len(notifier.texts) == 0
    assert len(notifier.blocks) == 1


def test_enrich_deploy_event_from_github_fills_missing_metadata():
    event = parse_deploy_notify_payload(
        {
            "service": "outlet-production",
            "repo": "example-org/outlet",
            "branch": "production",
            "commit_sha": "18eb9acd1234567890",
            "status": "success",
            "build_id": "b-005",
        }
    )

    def fake_fetch(url, token):
        if "/commits/" in url:
            return {
                "commit": {
                    "message": (
                        "fix(debt): exact rupiah\n\n"
                        "Slack-Thread: https://example.slack.com/archives/C0CLIENT001/p1796193963881969\n"
                        "Slack-Mention: U0USER00001\n"
                    ),
                    "author": {"name": "Dev"},
                }
            }
        if "/releases/latest" in url:
            return {
                "tag_name": "v1.29.2",
                "html_url": "https://github.com/example-org/outlet/releases/tag/v1.29.2",
                "body": "## Release v1.29.2\n### Bug Fixes\n- fix(debt): exact rupiah (`18eb9acd`)\n",
            }
        return None

    enriched = enrich_deploy_event_from_github(event, fetch_json=fake_fetch)
    assert enriched.version == "v1.29.2"
    assert enriched.author == "Dev"
    assert enriched.commit_sha == "18eb9acd"
    assert enriched.slack_threads == [("C0CLIENT001", "1796193963.881969")]
    assert enriched.slack_mentions == ["<@U0USER00001>"]
    assert enriched.changelog == ["fix(debt): exact rupiah (`18eb9acd`)"]
