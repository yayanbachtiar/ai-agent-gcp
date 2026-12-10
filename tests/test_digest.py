"""Scheduled health digest tests."""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from agent.digest import build_digest, next_run_time, start_digest_thread
from config import Settings

WIB = ZoneInfo("Asia/Jakarta")


def test_next_run_time_later_today():
    # 06:00 WIB on 23 Nov, digest at 08:00 -> today 08:00 WIB.
    now = datetime(2026, 11, 22, 23, 0, tzinfo=timezone.utc)  # 06:00 WIB 23 Nov
    nxt = next_run_time(now, "08:00", "Asia/Jakarta")
    assert nxt == datetime(2026, 11, 23, 8, 0, tzinfo=WIB)


def test_next_run_time_tomorrow_when_time_passed():
    # 13:00 WIB on 23 Nov, digest at 08:00 -> tomorrow 08:00 WIB.
    now = datetime(2026, 11, 23, 6, 0, tzinfo=timezone.utc)  # 13:00 WIB
    nxt = next_run_time(now, "08:00", "Asia/Jakarta")
    assert nxt == datetime(2026, 11, 24, 8, 0, tzinfo=WIB)


def test_next_run_time_exactly_at_digest_time_goes_tomorrow():
    now = datetime(2026, 11, 23, 1, 0, tzinfo=timezone.utc)  # 08:00 WIB exactly
    nxt = next_run_time(now, "08:00", "Asia/Jakarta")
    assert nxt == datetime(2026, 11, 24, 8, 0, tzinfo=WIB)


def test_next_run_time_respects_timezone():
    # Same instant, UTC digest at 08:00 -> 08:00 UTC today (now is 06:00 UTC).
    now = datetime(2026, 11, 23, 6, 0, tzinfo=timezone.utc)
    nxt = next_run_time(now, "08:00", "UTC")
    assert nxt == datetime(2026, 11, 23, 8, 0, tzinfo=timezone.utc)


def test_next_run_time_rejects_bad_input():
    now = datetime(2026, 11, 23, 6, 0, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="HH:MM"):
        next_run_time(now, "8am", "Asia/Jakarta")
    with pytest.raises(ValueError, match="hour 0-23"):
        next_run_time(now, "25:00", "Asia/Jakarta")
    with pytest.raises(ValueError, match="aware datetime"):
        next_run_time(datetime(2026, 11, 23, 6, 0), "08:00", "UTC")
    with pytest.raises(Exception, match="No time zone found|Unknown time zone"):
        next_run_time(now, "08:00", "Not/AZone")


def test_build_digest_all_up():
    results = [
        {"url": "https://a.example/health", "ok": True, "status": 200, "latency_ms": 12},
        {"url": "https://b.example/health", "ok": True, "status": 200, "latency_ms": 30},
    ]
    text = build_digest(results, when=datetime(2026, 11, 23, 1, 0, tzinfo=timezone.utc))
    assert "All 2 service(s) are up" in text
    assert "2026-11-23 01:00 UTC" in text


def test_build_digest_lists_down_services():
    results = [
        {"url": "https://a.example/health", "ok": True, "status": 200, "latency_ms": 12},
        {"url": "https://b.example/health", "ok": False, "status": 500, "latency_ms": 40, "error": "HTTP 500"},
    ]
    text = build_digest(results)
    assert "1/2 service(s) up, 1 down" in text
    assert "https://b.example/health" in text
    assert "HTTP 500" in text


def test_build_digest_no_urls_configured():
    text = build_digest([])
    assert "No health-check URLs are configured" in text


def test_digest_disabled_by_default():
    assert Settings().digest_enabled is False
    assert start_digest_thread(Settings(), client=None) is None


def test_digest_loop_posts_once_then_stops(tmp_path, monkeypatch):
    """One loop iteration: sleep until the run, post, then break out via a
    fake sleep that raises after the first call."""
    from agent import digest as digest_mod

    posted = []

    class FakeClient:
        def chat_postMessage(self, channel, text):
            posted.append({"channel": channel, "text": text})

    settings = Settings(
        digest_enabled=True,
        digest_time="08:00",
        digest_timezone="Asia/Jakarta",
        client_channel_id="C123",
        audit_log_path=str(tmp_path / "audit.log"),
        healthcheck_urls=[],
    )

    # now() returns 06:00 WIB; the loop sleeps 2h, posts, then the next
    # sleep (until tomorrow 08:00) raises to break the loop.
    calls = {"sleeps": []}

    def fake_sleep(seconds):
        calls["sleeps"].append(seconds)
        if len(calls["sleeps"]) >= 2:
            raise RuntimeError("stop the loop")

    fixed_now = datetime(2026, 11, 22, 23, 0, tzinfo=timezone.utc)
    with pytest.raises(RuntimeError, match="stop the loop"):
        digest_mod._digest_loop(
            settings, FakeClient(), sleep=fake_sleep, now_fn=lambda: fixed_now
        )
    assert calls["sleeps"] == [7200.0, 7200.0, 60]  # fixed clock: the second
    # delay is also 7200 (now never advances in the test); the raise from
    # that sleep is caught by the loop, which then takes the 60 s back-off
    # sleep — and that raise is what breaks out of the loop.
    assert len(posted) == 1
    assert posted[0]["channel"] == "C123"
    assert "digest" in posted[0]["text"].lower()


def test_digest_loop_failure_is_logged_not_fatal(tmp_path, monkeypatch):
    """A failing health check is audit-logged and the loop retries."""
    from agent import digest as digest_mod

    settings = Settings(
        digest_enabled=True,
        digest_time="08:00",
        digest_timezone="UTC",
        client_channel_id="C123",
        audit_log_path=str(tmp_path / "audit.log"),
        healthcheck_urls=["https://x.example/health"],
    )

    monkeypatch.setattr(
        "agent.tools.healthcheck",
        lambda urls: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) >= 2:
            raise RuntimeError("stop the loop")

    fixed_now = datetime(2026, 11, 23, 6, 0, tzinfo=timezone.utc)
    with pytest.raises(RuntimeError, match="stop the loop"):
        digest_mod._digest_loop(
            settings, client=None, sleep=fake_sleep, now_fn=lambda: fixed_now
        )
    # First sleep: until 08:00 UTC (2h). Second: 60 s back-off after failure.
    assert sleeps[0] == 7200.0
    assert sleeps[1] == 60
    log = (tmp_path / "audit.log").read_text()
    assert "digest_failed" in log
    assert "boom" in log


def test_aggregate_daily_metrics_and_payloads(tmp_path):
    import json
    from agent.digest import (
        aggregate_daily_metrics,
        build_executive_digest_payload,
        build_incidents_payload,
    )

    log_path = str(tmp_path / "audit.log")
    fixed_now = datetime(2026, 11, 26, 10, 0, tzinfo=timezone.utc)
    ev_ts = "2026-11-26T08:30:00+00:00"

    entries = [
        {"ts": ev_ts, "event": "crew_job_completed", "job_id": "job-101", "severity": "high", "total_tokens": 4500, "cost_usd": 0.00315, "platform": "slack", "channel": "C1"},
        {"ts": ev_ts, "event": "task_created", "title": "Fix export"},
        {"ts": ev_ts, "event": "reminder_created", "title": "Check logs"},
        {"ts": ev_ts, "event": "llm_call", "total_tokens": 1200, "cost_usd": 0.0006},
    ]
    with open(log_path, "w", encoding="utf-8") as fh:
        for e in entries:
            fh.write(json.dumps(e) + "\n")

    metrics = aggregate_daily_metrics(log_path, hours=24, now_dt=fixed_now)
    assert metrics["incident_count"] == 1
    assert metrics["task_count"] == 1
    assert metrics["reminder_count"] == 1
    assert metrics["total_tokens"] == 4500 + 1200
    assert metrics["total_cost_usd"] == 0.00315 + 0.0006

    settings = Settings(
        audit_log_path=log_path,
        healthcheck_urls=[],
    )

    # Incidents card with records
    inc_payload = build_incidents_payload(settings, in_channel=False, when=fixed_now)
    assert "job-101" in str(inc_payload["blocks"])
    assert "HIGH" in str(inc_payload["blocks"])

    # Incidents card empty
    empty_settings = Settings(audit_log_path=str(tmp_path / "empty.log"))
    empty_payload = build_incidents_payload(empty_settings, in_channel=False, when=fixed_now)
    assert "Tidak ada catatan insiden" in empty_payload["text"]

    # Executive digest card
    digest_payload = build_executive_digest_payload(settings, when=fixed_now)
    assert "Daily Executive Digest" in digest_payload["text"]
    assert "5,700" in str(digest_payload["blocks"])
    assert "$0.003750" in str(digest_payload["blocks"])
