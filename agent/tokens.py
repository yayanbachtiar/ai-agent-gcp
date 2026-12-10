"""HMAC-signed approval tokens (Phase 3).

Button values on approval cards carry a signed token instead of the bare
action id, so a stale, tampered, or forged button value cannot approve or
execute an action. Format::

    v1.<action_id>.<expiry_unix>.<hmac_hex>

where ``hmac`` is HMAC-SHA256 over ``v1.<action_id>.<expiry>`` with the
``APPROVAL_TOKEN_SECRET`` (env / Secret Manager). Tokens are an
*additional* layer: ``tools.execute_action`` still refuses anything whose
approval record is not ``approved`` — the token alone never authorizes
execution.

When no secret is configured the signer is disabled and the bot falls
back to bare action ids (local-dev behaviour, with a startup warning).
"""

from __future__ import annotations

import hashlib
import hmac
import time
from datetime import datetime, timezone

VERSION = "v1"
COMPACT_VERSION = "c1"
DEFAULT_TTL_SECONDS = 3600  # 1 hour — enough to review, short enough to stale out


class TokenError(ValueError):
    """Raised when a token is malformed, forged, or expired."""


def create_token(
    action_id: str,
    secret: str,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    now: float | None = None,
) -> str:
    """Sign ``action_id`` into a ``v1.<id>.<expiry>.<hmac>`` token."""
    if not secret:
        raise TokenError("no approval token secret configured")
    if not action_id:
        raise TokenError("empty action id")
    expiry = int((now if now is not None else time.time()) + ttl_seconds)
    payload = f"{VERSION}.{action_id}.{expiry}"
    sig = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_token(
    token: str,
    secret: str,
    now: float | None = None,
    *,
    allow_expired: bool = False,
) -> str:
    """Verify a token and return its action id.

    Raises TokenError on malformed format, bad signature, or expiry (unless
    ``allow_expired=True``, which still strictly verifies format and HMAC).
    """
    if not secret:
        raise TokenError("no approval token secret configured")
    parts = (token or "").split(".")
    if len(parts) != 4 or parts[0] != VERSION:
        raise TokenError("malformed approval token")
    _, action_id, expiry_s, sig = parts
    if not action_id or not expiry_s.isdigit():
        raise TokenError("malformed approval token")
    payload = f"{VERSION}.{action_id}.{expiry_s}"
    expected = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, sig):
        raise TokenError("invalid approval token signature")
    if not allow_expired:
        now_ts = now if now is not None else time.time()
        if int(expiry_s) <= int(now_ts):
            raise TokenError("approval token expired")
    return action_id


class ApprovalTokens:
    """Signer bound to the configured secret (empty secret = disabled)."""

    def __init__(self, secret: str = ""):
        self.secret = secret or ""

    @property
    def enabled(self) -> bool:
        return bool(self.secret)

    def create(self, action_id: str, ttl_seconds: int = DEFAULT_TTL_SECONDS) -> str | None:
        """Sign an action id, or None when the signer is disabled."""
        if not self.enabled:
            return None
        return create_token(action_id, self.secret, ttl_seconds=ttl_seconds)

    def verify(self, token: str) -> str:
        """Verify a token and return its action id (raises TokenError)."""
        return verify_token(token, self.secret)

    def resolve(self, value: str) -> str:
        """Resolve a button value to an action id.

        With the signer enabled, the value must be a valid ``v1.*`` token;
        a bare id is refused (it may be forged or from before the secret
        was set). With the signer disabled, bare ids pass through (the
        store's status check still gates execution).
        """
        if not self.enabled:
            return value
        if not value.startswith(f"{VERSION}."):
            raise TokenError("unsigned approval button value — refusing")
        return self.verify(value)

    def resolve_ignore_expiry(self, value: str) -> str:
        """Verify HMAC signature and format, ignoring expiry (for safe refresh)."""
        if not self.enabled:
            return value
        if not value.startswith(f"{VERSION}."):
            raise TokenError("unsigned approval button value — refusing")
        return verify_token(value, self.secret, allow_expired=True)

    def create_compact(self, action_id: str, ttl_seconds: int = DEFAULT_TTL_SECONDS) -> str | None:
        """Sign an action id into a compact ``c1:...`` token for Telegram callback_data."""
        if not self.enabled:
            return None
        return create_compact_token(action_id, self.secret, ttl_seconds=ttl_seconds)

    def resolve_compact(self, value: str) -> str:
        """Resolve a compact Telegram callback value to an action id."""
        if not self.enabled:
            return value
        if not value.startswith(f"{COMPACT_VERSION}:"):
            raise TokenError("unsigned compact approval token — refusing")
        return verify_compact_token(value, self.secret)


def create_compact_token(
    action_id: str,
    secret: str,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    now: float | None = None,
) -> str:
    """Sign ``action_id`` into ``c1:<id>:<expiry>:<16-hex-hmac>`` (<= 45 bytes)."""
    if not secret:
        raise TokenError("no approval token secret configured")
    if not action_id:
        raise TokenError("empty action id")
    expiry = int((now if now is not None else time.time()) + ttl_seconds)
    payload = f"{COMPACT_VERSION}:{action_id}:{expiry}"
    sig = hmac.new(
        secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()[:16]
    return f"{payload}:{sig}"


def verify_compact_token(token: str, secret: str, now: float | None = None) -> str:
    """Verify a compact ``c1:...`` token and return its action id."""
    if not secret:
        raise TokenError("no approval token secret configured")
    parts = (token or "").split(":")
    if len(parts) != 4 or parts[0] != COMPACT_VERSION:
        raise TokenError("malformed compact approval token")
    _, action_id, expiry_s, sig = parts
    if not action_id or not expiry_s.isdigit():
        raise TokenError("malformed compact approval token")
    payload = f"{COMPACT_VERSION}:{action_id}:{expiry_s}"
    expected = hmac.new(
        secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()[:16]
    if not hmac.compare_digest(expected, sig):
        raise TokenError("invalid approval token signature")
    now_ts = now if now is not None else time.time()
    if int(expiry_s) <= int(now_ts):
        raise TokenError("approval token expired")
    return action_id


def _now_ts() -> float:
    return datetime.now(timezone.utc).timestamp()
