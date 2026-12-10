"""HMAC-signed approval token tests."""

import pytest

from agent.approvals import build_approval_card, build_approved_card
from agent.tokens import ApprovalTokens, TokenError, create_token, verify_token

SECRET = "test-secret-do-not-use-in-production"
NOW = 1_700_000_000.0


def test_create_and_verify_round_trip():
    token = create_token("abc123", SECRET, ttl_seconds=3600, now=NOW)
    assert token.startswith("v1.abc123.")
    assert verify_token(token, SECRET, now=NOW + 60) == "abc123"


def test_tampered_token_is_rejected():
    token = create_token("abc123", SECRET, now=NOW)
    tampered = token[:-1] + ("0" if token[-1] != "0" else "1")
    with pytest.raises(TokenError, match="signature"):
        verify_token(tampered, SECRET, now=NOW)
    # Swapping the action id invalidates the signature too.
    other = token.replace("abc123", "xyz999")
    with pytest.raises(TokenError, match="signature"):
        verify_token(other, SECRET, now=NOW)


def test_expired_token_is_rejected():
    token = create_token("abc123", SECRET, ttl_seconds=60, now=NOW)
    with pytest.raises(TokenError, match="expired"):
        verify_token(token, SECRET, now=NOW + 61)
    # Exactly at expiry is also expired.
    with pytest.raises(TokenError, match="expired"):
        verify_token(token, SECRET, now=NOW + 60)


def test_malformed_tokens_are_rejected():
    for bad in ("", "abc123", "v1.abc123", "v1.abc123.123", "v2.abc123.123.sig", "v1..123.sig"):
        with pytest.raises(TokenError, match="malformed|signature|expired"):
            verify_token(bad, SECRET, now=NOW)


def test_wrong_secret_is_rejected():
    token = create_token("abc123", SECRET, now=NOW)
    with pytest.raises(TokenError, match="signature"):
        verify_token(token, "a-different-secret", now=NOW)


def test_empty_secret_cannot_sign():
    with pytest.raises(TokenError, match="no approval token secret"):
        create_token("abc123", "", now=NOW)
    with pytest.raises(TokenError, match="no approval token secret"):
        verify_token("v1.abc123.1.sig", "", now=NOW)


def test_approval_tokens_disabled_passes_bare_ids_through():
    signer = ApprovalTokens("")
    assert signer.enabled is False
    assert signer.create("abc123") is None
    assert signer.resolve("abc123") == "abc123"


def test_approval_tokens_enabled_refuses_bare_ids():
    signer = ApprovalTokens(SECRET)
    assert signer.enabled is True
    token = signer.create("abc123", ttl_seconds=3600)
    assert signer.resolve(token) == "abc123"
    with pytest.raises(TokenError, match="unsigned"):
        signer.resolve("abc123")


def test_cards_carry_token_when_given():
    action = {
        "id": "abc123", "action": "restart_service", "target": "api",
        "command": ["systemctl", "restart", "api"], "summary": "Restart api",
        "requested_by": "U1", "channel_id": "C1", "status": "pending",
    }
    token = create_token("abc123", SECRET, now=NOW)
    blocks = build_approval_card(action, token=token)
    buttons = [b for b in blocks if b["type"] == "actions"][0]["elements"]
    assert {b["value"] for b in buttons} == {token}

    blocks = build_approved_card({**action, "status": "approved", "decided_by": "U9"}, token=token)
    buttons = [b for b in blocks if b["type"] == "actions"][0]["elements"]
    assert buttons[0]["value"] == token

    # No token: bare ids, as before.
    blocks = build_approval_card(action)
    buttons = [b for b in blocks if b["type"] == "actions"][0]["elements"]
    assert {b["value"] for b in buttons} == {"abc123"}
