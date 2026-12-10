"""Tests for Stage 5: HS256 JWT auth, POST /api/chat, and row-level tenant order isolation."""

from __future__ import annotations

import pytest

import app as app_mod
from agent.actor import ActorContext, enforce_actor_scope
from agent.approvals import ApprovalStore
from agent.auth import AuthError, sign_actor_jwt, verify_actor_jwt
from agent.db import Database
from agent.tools import ToolContext, check_order, lookup_order
from agent.webhooks import WebhookRouter
from config import Settings
from server import create_api


class _FakeCursor:
    def __init__(self, rows):
        self._rows = rows

    def execute(self, sql, params=None):
        pass

    def fetchall(self):
        return list(self._rows)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeConn:
    def __init__(self, rows):
        self._rows = rows

    def cursor(self):
        return _FakeCursor(self._rows)

    def close(self):
        pass


def _make_fake_db(rows):
    return Database(
        "mysql://user:pw@localhost/rhs",
        db_type="mysql",
        connect=lambda *a, **kw: _FakeConn(rows),
    )


def test_hs256_jwt_sign_and_verify():
    secret = "super-secret-key"
    tok = sign_actor_jwt(
        {"sub": "u-outlet-1", "role": "outlet", "outlet_id": "OUT-77"},
        secret,
        expires_in=600,
    )
    actor = verify_actor_jwt(f"Bearer {tok}", secret)
    assert actor.user_id == "u-outlet-1"
    assert actor.role == "outlet"
    assert actor.tenant_id == "OUT-77"
    assert actor.channel == "http"

    with pytest.raises(AuthError, match="signature"):
        verify_actor_jwt(tok, "wrong-secret")

    expired = sign_actor_jwt({"sub": "u1", "role": "customer", "exp": 1000}, secret)
    with pytest.raises(AuthError, match="expired"):
        verify_actor_jwt(expired, secret, now=2000)


def test_row_level_tenant_isolation_on_lookup_and_check_order(tmp_path):
    settings = Settings(approvals_db_path=str(tmp_path / "a.db"))
    store = ApprovalStore(settings.approvals_db_path)
    db = _make_fake_db([{"id": "ORD-1", "outlet_id": "OUT-1", "customer_id": "CUST-1", "total": 100}])
    ctx = ToolContext(settings, store, db=db)

    # Matching outlet -> allowed
    ok_out = lookup_order("ORD-1", ctx, db=db, actor_outlet_id="OUT-1")
    assert ok_out["found"] is True

    # Different outlet -> hidden (fail-closed)
    other_out = lookup_order("ORD-1", ctx, db=db, actor_outlet_id="OUT-2")
    assert other_out["found"] is False

    # Different customer -> hidden (fail-closed)
    other_cust = lookup_order("ORD-1", ctx, db=db, actor_customer_id="CUST-9")
    assert other_cust["found"] is False

    # check_order refuses when outlet doesn't own the order
    denied_chk = check_order("ORD-1", ctx, db=db, actor_outlet_id="OUT-2")
    assert denied_chk["found"] is False
    assert "not accessible" in denied_chk["error"]

    # enforce_actor_scope attaches tenant id or raises when missing
    outlet_actor = ActorContext(user_id="o1", role="outlet", tenant_id="OUT-1")
    scoped = enforce_actor_scope("lookup_order", {"order_id": "ORD-1"}, outlet_actor)
    assert scoped["_actor_outlet_id"] == "OUT-1"

    unscoped_customer = ActorContext(user_id="c1", role="customer", tenant_id=None)
    with pytest.raises(PermissionError):
        enforce_actor_scope("lookup_order", {"order_id": "ORD-1"}, unscoped_customer)


def test_api_chat_endpoint_auth_and_forwarding(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    # 1. Unconfigured secret -> 503
    settings_no_secret = Settings(
        chat_jwt_secret="",
        audit_log_path=str(tmp_path / "audit.log"),
        approvals_db_path=str(tmp_path / "a.db"),
    )
    client_503 = TestClient(create_api(settings_no_secret, WebhookRouter(settings_no_secret, llm=object())))
    resp_503 = client_503.post("/api/chat", json={"message": "halo"})
    assert resp_503.status_code == 503

    # 2. Configured secret -> 401 on invalid token, 200 on valid token
    secret = "test-chat-secret"
    settings = Settings(
        chat_jwt_secret=secret,
        mcp_servers_path=str(tmp_path / "missing_mcp.yaml"),
        audit_log_path=str(tmp_path / "audit.log"),
        approvals_db_path=str(tmp_path / "a.db"),
    )
    captured = {}

    def _fake_turn(*args, **kwargs):
        captured["actor"] = kwargs.get("actor")
        captured["tool_registry"] = kwargs.get("tool_registry")
        return "Halo dari AI Agent GCP!"

    monkeypatch.setattr(app_mod, "run_agent_turn", _fake_turn)
    client = TestClient(create_api(settings, WebhookRouter(settings, llm=object())))

    resp_401 = client.post("/api/chat", json={"message": "halo"})
    assert resp_401.status_code == 401

    token = sign_actor_jwt(
        {"sub": "staff-1", "role": "outlet", "tenant_id": "OUT-55"},
        secret,
    )
    resp_200 = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"message": "cek order 123", "thread_id": "web-th-1"},
    )
    assert resp_200.status_code == 200
    body = resp_200.json()
    assert body["ok"] is True
    assert body["reply"] == "Halo dari AI Agent GCP!"
    assert body["actor"] == {"user_id": "staff-1", "role": "outlet", "tenant_id": "OUT-55"}
    assert captured["actor"].role == "outlet"
    assert captured["actor"].tenant_id == "OUT-55"
    assert captured["tool_registry"] is not None
