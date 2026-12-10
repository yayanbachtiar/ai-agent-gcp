"""Stateless HS256 JWT verification for HTTP /api/chat actor authentication.

Pure Python stdlib (hmac + hashlib + base64) so it works without extra packages.
Backends (go-ho / go-outlet / customer gateway) mint short-lived HS256 JWTs with:
    {"sub": "<user_id>", "role": "outlet", "tenant_id": "OUT-01", "exp": ...}
and AI Agent GCP verifies them into a trusted :class:`agent.actor.ActorContext`.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any

from .actor import ActorContext


class AuthError(PermissionError):
    """Raised when a Bearer token is missing, malformed, expired, or invalid."""


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    pad = "=" * ((4 - len(segment) % 4) % 4)
    return base64.urlsafe_b64decode((segment + pad).encode("ascii"))


def sign_actor_jwt(
    payload: dict[str, Any],
    secret: str,
    *,
    expires_in: int = 3600,
) -> str:
    """Create an HS256 JWT string (for tests and service-to-service minting)."""
    if not secret:
        raise ValueError("JWT secret must not be empty")
    claims = dict(payload)
    claims.setdefault("exp", int(time.time()) + max(1, int(expires_in)))
    header_b64 = _b64url_encode(
        json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8")
    )
    payload_b64 = _b64url_encode(
        json.dumps(claims, separators=(",", ":")).encode("utf-8")
    )
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"


def verify_actor_jwt(token: str, secret: str, *, now: float | None = None) -> ActorContext:
    """Verify an HS256 JWT and return a verified ActorContext."""
    if not secret:
        raise AuthError("CHAT_JWT_SECRET is not configured")
    raw = (token or "").strip()
    if raw.lower().startswith("bearer "):
        raw = raw[7:].strip()
    parts = raw.split(".")
    if len(parts) != 3:
        raise AuthError("malformed JWT")

    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        claims = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        sig = _b64url_decode(sig_b64)
    except Exception as exc:
        raise AuthError("invalid JWT encoding") from exc

    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise AuthError("unsupported JWT algorithm")
    if not isinstance(claims, dict):
        raise AuthError("invalid JWT claims")

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(sig, expected):
        raise AuthError("invalid JWT signature")

    exp = claims.get("exp")
    current = time.time() if now is None else float(now)
    if exp is not None:
        try:
            if float(exp) < current:
                raise AuthError("JWT has expired")
        except (TypeError, ValueError) as exc:
            raise AuthError("invalid exp claim") from exc

    user_id = str(claims.get("sub") or claims.get("user_id") or "").strip()
    if not user_id:
        raise AuthError("JWT missing sub / user_id claim")

    role = str(claims.get("role") or "").strip().lower()
    if not role:
        raise AuthError("JWT missing role claim")

    tenant_id = (
        claims.get("tenant_id")
        or claims.get("outlet_id")
        or claims.get("customer_id")
    )
    try:
        return ActorContext(
            user_id=user_id,
            role=role,
            tenant_id=str(tenant_id).strip() if tenant_id is not None else None,
            channel=str(claims.get("channel") or "http"),
            display_name=str(claims.get("name") or ""),
        )
    except ValueError as exc:
        raise AuthError(str(exc)) from exc
