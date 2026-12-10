"""Offline tests for RedisStateStore, RedisSessionStore, and RedisApprovalStore."""

from __future__ import annotations

import pytest

from agent.approvals import ApprovalStore
from agent.firestore_store import make_approval_store
from agent.redis_store import (
    RedisApprovalStore,
    RedisSessionStore,
    RedisStateStore,
    RedisUnavailableError,
    format_session_context,
    make_slack_session_id,
    make_telegram_session_id,
)
from config import Settings


class FakeRedis:
    """Minimal in-memory Redis fake supporting TTLs, NX sets, and Sets."""

    def __init__(self):
        self.kv: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.sets: dict[str, set[str]] = {}
        self.now = 1000

    def _evict_if_expired(self, key: str) -> None:
        exp = self.ttls.get(key)
        if exp is not None and self.now >= exp:
            self.kv.pop(key, None)
            self.ttls.pop(key, None)

    def advance(self, seconds: int) -> None:
        self.now += seconds

    def set(self, key: str, value: str, nx: bool = False, ex: int | None = None):
        self._evict_if_expired(key)
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        if ex is not None:
            self.ttls[key] = self.now + int(ex)
        return True

    def get(self, key: str):
        self._evict_if_expired(key)
        return self.kv.get(key)

    def delete(self, key: str) -> int:
        existed = 1 if key in self.kv else 0
        self.kv.pop(key, None)
        self.ttls.pop(key, None)
        return existed

    def ttl(self, key: str) -> int:
        self._evict_if_expired(key)
        if key not in self.kv:
            return -2
        if key not in self.ttls:
            return -1
        return max(0, self.ttls[key] - self.now)

    def sadd(self, key: str, *members: str) -> int:
        bucket = self.sets.setdefault(key, set())
        before = len(bucket)
        bucket.update(str(m) for m in members)
        return len(bucket) - before

    def smembers(self, key: str) -> set[str]:
        return set(self.sets.get(key, set()))

    def srem(self, key: str, *members: str) -> int:
        bucket = self.sets.get(key, set())
        removed = 0
        for m in members:
            if str(m) in bucket:
                bucket.remove(str(m))
                removed += 1
        return removed

    def ping(self) -> bool:
        return True

    def incr(self, key: str) -> int:
        self._evict_if_expired(key)
        val = int(self.kv.get(key, "0")) + 1
        self.kv[key] = str(val)
        return val

    def expire(self, key: str, seconds: int) -> bool:
        if key in self.kv:
            self.ttls[key] = self.now + int(seconds)
            return True
        return False


def test_claim_event_dedup_and_ttl():
    fake = FakeRedis()
    store = RedisStateStore(client=fake)
    assert store.claim_event("evt-1", ttl_seconds=60) is True
    assert store.claim_event("evt-1", ttl_seconds=60) is False
    fake.advance(61)
    assert store.claim_event("evt-1", ttl_seconds=60) is True
    assert store.claim_event("") is True


def test_job_status_round_trip():
    fake = FakeRedis()
    store = RedisStateStore(client=fake)
    assert store.get_job_status("job-1") is None
    store.set_job_status("job-1", "queued", meta={"platform": "slack"})
    got = store.get_job_status("job-1")
    assert got["status"] == "queued"
    assert got["platform"] == "slack"
    assert store.ping() is True


def test_rate_limit_window_enforces_cap_and_resets():
    fake = FakeRedis()
    store = RedisStateStore(client=fake)
    assert store.check_and_increment_rate_limit("crew:slack:C1", 2, window_seconds=3600) == (True, 1)
    assert store.check_and_increment_rate_limit("crew:slack:C1", 2, window_seconds=3600) == (True, 2)
    assert store.check_and_increment_rate_limit("crew:slack:C1", 2, window_seconds=3600) == (False, 3)
    fake.advance(3601)
    assert store.check_and_increment_rate_limit("crew:slack:C1", 2, window_seconds=3600) == (True, 1)


def test_session_store_multi_turn_and_context_formatting():
    fake = FakeRedis()
    sessions = RedisSessionStore(client=fake, default_ttl_seconds=3600, max_turns=2)
    sid = make_slack_session_id("C123", "170000.1")

    s1 = sessions.save_turn(
        sid,
        platform="slack",
        channel_id="C123",
        thread_ts="170000.1",
        user_text="Investigate 500 errors on service pos-api",
        report={
            "severity": "high",
            "summary_and_impact": "POS checkout returning 500",
            "suspected_root_cause": "Vendor Y rate limit in payment_client.py:88",
            "recommended_fix": "Add backoff retry",
            "clarifying_question": "Should we check pending orders too?",
        },
        log_summary="12 HTTP 500s from vendor-y",
        db_findings="0 anomalies on order_items",
        service_hint="pos-api",
    )
    assert s1["turn_count"] == 1
    assert s1["service_hint"] == "pos-api"

    s2 = sessions.save_turn(
        sid,
        platform="slack",
        channel_id="C123",
        thread_ts="170000.1",
        user_text="Itu kena rate limit vendor Y, coba cek transaksi pending",
        report={
            "severity": "high",
            "summary_and_impact": "Found 14 pending transactions",
            "suspected_root_cause": "Stuck vendor Y webhook callbacks",
            "recommended_fix": "Reconcile pending rows manually",
            "clarifying_question": "Want me to inspect user ID X?",
        },
        log_summary="Vendor Y 429 burst",
        db_findings="14 rows stuck in status='pending'",
    )
    assert s2["turn_count"] == 2
    assert len(s2["log_summaries"]) == 2

    resolved = sessions.resolve_session("slack", "C123", thread_ts="170000.1")
    assert resolved is not None
    assert resolved["turn_count"] == 2
    ctx = format_session_context(resolved)
    assert "pos-api" in ctx
    assert "14 rows stuck in status='pending'" in ctx
    assert "Stuck vendor Y webhook callbacks" in ctx


def test_session_store_telegram_reply_binding_and_close():
    fake = FakeRedis()
    sessions = RedisSessionStore(client=fake, default_ttl_seconds=3600)
    sid = make_telegram_session_id("999", "10")
    sessions.save_turn(
        sid,
        platform="telegram",
        channel_id="999",
        thread_ts="10",
        user_text="Investigate order ORD-9",
        report={
            "severity": "medium",
            "summary_and_impact": "Order stuck",
            "suspected_root_cause": "Timeout",
            "recommended_fix": "Check queue",
            "clarifying_question": "Which user?",
        },
        order_id="ORD-9",
    )
    sessions.bind_message("telegram", "999", "11", sid, set_active_chat=True)

    # Reply pointing directly to bot message 11 resolves to session.
    got = sessions.resolve_session("telegram", "999", reply_to_message_id="11")
    assert got is not None
    assert got["session_id"] == sid

    # Private chat active fallback resolves without reply_to_message_id.
    got_fallback = sessions.resolve_session(
        "telegram", "999", allow_active_chat_fallback=True
    )
    assert got_fallback is not None
    assert got_fallback["session_id"] == sid

    assert sessions.close_session(sid, platform="telegram", channel_id="999") is True
    assert sessions.resolve_session("telegram", "999", reply_to_message_id="11") is None
    assert (
        sessions.resolve_session("telegram", "999", allow_active_chat_fallback=True)
        is None
    )


def test_redis_approval_store_lifecycle():
    fake = FakeRedis()
    store = RedisApprovalStore(client=fake, default_ttl_seconds=120)
    rec = store.propose(
        "restart_service",
        "api",
        ["systemctl", "restart", "api"],
        "Restart api",
        "U1",
        "C1",
    )
    assert rec["status"] == "pending"
    assert [r["id"] for r in store.list_pending()] == [rec["id"]]

    approved = store.approve(rec["id"], "UAPPROVER")
    assert approved["status"] == "approved"
    assert store.list_pending() == []

    executed = store.mark_executed(rec["id"], {"returncode": 0})
    assert executed["status"] == "executed"

    with pytest.raises(ValueError, match="not approved"):
        store.mark_executed(rec["id"], {"returncode": 0})
    with pytest.raises(KeyError):
        store.approve("missing", "UAPPROVER")


def test_make_approval_store_redis_fallback(monkeypatch, tmp_path, capsys):
    def _boom(**_kwargs):
        raise RedisUnavailableError("REDIS_URL is not configured")

    monkeypatch.setattr("agent.redis_store.RedisApprovalStore", _boom)
    settings = Settings(
        approvals_backend="redis",
        approvals_db_path=str(tmp_path / "approvals.db"),
    )
    store = make_approval_store(settings)
    assert isinstance(store, ApprovalStore)
    assert "WARNING:" in capsys.readouterr().err
    store.close()
