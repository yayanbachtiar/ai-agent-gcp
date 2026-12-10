"""Lightweight Google Cloud OAuth2 helper using Application Default Credentials.

Uses ``google.auth.default`` (installed via ``google-cloud-firestore``) and
``requests`` so the DevOps tools can talk to GCP REST APIs (Cloud Monitoring,
Cloud Run v2, Cloud Build v1) without pulling in heavy client libraries.
"""

from __future__ import annotations

from typing import Callable

import requests

CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
MONITORING_READ_SCOPE = "https://www.googleapis.com/auth/monitoring.read"


class GCPAuthError(RuntimeError):
    """Raised when Google Cloud ADC credentials cannot be obtained."""


def get_gcp_access_token(scopes: tuple[str, ...] = (CLOUD_PLATFORM_SCOPE,)) -> str:
    """Return a fresh OAuth2 bearer token from Application Default Credentials."""
    try:
        import google.auth
        from google.auth.transport.requests import Request
    except ImportError as exc:
        raise GCPAuthError(
            "google-auth is not installed; install google-cloud-firestore or google-auth"
        ) from exc

    try:
        creds, _project = google.auth.default(scopes=list(scopes))
        if not creds.valid:
            creds.refresh(Request())
        token = getattr(creds, "token", "") or ""
    except Exception as exc:  # noqa: BLE001
        raise GCPAuthError(f"GCP Application Default Credentials unavailable: {exc}") from exc

    if not token:
        raise GCPAuthError("GCP credentials returned an empty access token")
    return token


def resolve_gcp_project(settings, explicit: str = "") -> str:
    """Resolve GCP project ID from explicit arg -> gcp_project_id -> gcp_logging_project_id."""
    for candidate in (
        explicit,
        getattr(settings, "gcp_project_id", ""),
        getattr(settings, "gcp_logging_project_id", ""),
    ):
        val = (candidate or "").strip()
        if val:
            return val
    return ""


def make_auth_headers(
    token_provider: Callable[[], str] | None = None,
    *,
    scopes: tuple[str, ...] = (CLOUD_PLATFORM_SCOPE,),
) -> dict[str, str]:
    """Build Authorization + JSON headers for GCP REST API calls."""
    token = token_provider() if token_provider is not None else get_gcp_access_token(scopes=scopes)
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def gcp_request(
    method: str,
    url: str,
    *,
    params: dict | None = None,
    json_body: dict | None = None,
    timeout: float = 15.0,
    token_provider: Callable[[], str] | None = None,
    scopes: tuple[str, ...] = (CLOUD_PLATFORM_SCOPE,),
    http_client=None,
) -> dict:
    """Execute an authenticated GCP REST call and return parsed JSON."""
    headers = make_auth_headers(token_provider=token_provider, scopes=scopes)
    requester = http_client or requests
    resp = requester.request(
        method,
        url,
        headers=headers,
        params=params,
        json=json_body,
        timeout=timeout,
    )
    if getattr(resp, "status_code", 500) >= 400:
        detail = (getattr(resp, "text", "") or "")[:400]
        raise RuntimeError(f"GCP API {method} {url} failed ({resp.status_code}): {detail}")
    return resp.json() if getattr(resp, "text", "") else {}
