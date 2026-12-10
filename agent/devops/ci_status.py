"""Read-only CI/CD visibility: Cloud Build runs, GitHub commits/Actions & deploy correlation."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import requests

from ..repo_registry import RepoRegistry
from .gcp_auth import GCPAuthError, gcp_request, resolve_gcp_project

_CLOUDBUILD_BASE = "https://cloudbuild.googleapis.com/v1"


def fetch_cloud_build_runs(
    settings,
    *,
    service: str = "",
    limit: int = 5,
    token_provider: Callable[[], str] | None = None,
    http_client=None,
) -> dict[str, Any]:
    """Fetch recent Google Cloud Build runs (read-only)."""
    project_id = resolve_gcp_project(settings)
    if not project_id:
        return {"ok": False, "configured": False, "error": "GCP_PROJECT_ID is not configured"}

    clamped = min(max(1, int(limit)), 20)
    params: dict[str, Any] = {"pageSize": clamped}
    svc = (service or "").strip()
    if svc:
        params["filter"] = f'substitutions._SERVICE_NAME="{svc}" OR tags="{svc}"'

    url = f"{_CLOUDBUILD_BASE}/projects/{project_id}/builds"
    try:
        data = gcp_request(
            "GET",
            url,
            params=params,
            token_provider=token_provider,
            http_client=http_client,
        )
    except GCPAuthError as exc:
        return {"ok": False, "configured": True, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "configured": True, "error": f"Cloud Build API failed: {exc}"}

    builds = []
    for b in (data.get("builds") or [])[:clamped]:
        subs = b.get("substitutions") or {}
        builds.append(
            {
                "id": (b.get("id") or "")[:12],
                "status": b.get("status", "UNKNOWN"),
                "service": subs.get("_SERVICE_NAME") or "",
                "branch": subs.get("BRANCH_NAME") or "",
                "commit_sha": (subs.get("SHORT_SHA") or subs.get("COMMIT_SHA") or "")[:10],
                "create_time": b.get("createTime", ""),
                "finish_time": b.get("finishTime", ""),
                "log_url": b.get("logUrl", ""),
            }
        )
    return {"ok": True, "configured": True, "project_id": project_id, "builds": builds}


def fetch_github_ci_status(
    settings,
    *,
    service: str = "",
    limit: int = 5,
    http_client=None,
) -> dict[str, Any]:
    """Fetch recent GitHub commits + Actions workflow runs for a repo in repos.yaml."""
    repos_path = getattr(settings, "repos_path", "repos.yaml") or "repos.yaml"
    registry = RepoRegistry.from_settings(settings, path=repos_path)
    spec = registry.resolve(service) if service else None
    if spec is None and registry.all_repos():
        # Fall back to matching by partial key/alias
        for candidate in registry.all_repos():
            if service and service.lower() in (candidate.key.lower(), candidate.repo.lower()):
                spec = candidate
                break

    if spec is None:
        return {
            "ok": False,
            "configured": False,
            "error": f"Repository for service {service!r} not found in {repos_path}",
        }

    token = ""
    if spec.read_token_env:
        token = (os.environ.get(spec.read_token_env, "") or "").strip()
    if not token:
        token = (getattr(settings, "git_token", "") or "").strip()

    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "rhs-devops-agent/1.0",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    clamped = min(max(1, int(limit)), 10)
    requester = http_client or requests
    api_base = (getattr(settings, "git_api_base_url", "") or "https://api.github.com").rstrip("/")

    commits: list[dict] = []
    workflow_runs: list[dict] = []
    errors: list[str] = []

    try:
        c_resp = requester.request(
            "GET",
            f"{api_base}/repos/{spec.repo}/commits",
            headers=headers,
            params={"sha": spec.default_branch, "per_page": clamped},
            timeout=10,
        )
        if getattr(c_resp, "status_code", 500) < 400:
            for item in (c_resp.json() or [])[:clamped]:
                commit_obj = item.get("commit") or {}
                author_obj = commit_obj.get("author") or {}
                msg = (commit_obj.get("message") or "").splitlines()[0][:120]
                commits.append(
                    {
                        "sha": (item.get("sha") or "")[:8],
                        "message": msg,
                        "author": author_obj.get("name") or "",
                        "date": author_obj.get("date") or "",
                        "url": item.get("html_url") or "",
                    }
                )
        else:
            errors.append(f"GitHub commits HTTP {c_resp.status_code}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"GitHub commits failed: {exc}")

    try:
        w_resp = requester.request(
            "GET",
            f"{api_base}/repos/{spec.repo}/actions/runs",
            headers=headers,
            params={"per_page": clamped},
            timeout=10,
        )
        if getattr(w_resp, "status_code", 500) < 400:
            for run in ((w_resp.json() or {}).get("workflow_runs") or [])[:clamped]:
                workflow_runs.append(
                    {
                        "id": run.get("id"),
                        "name": run.get("name", ""),
                        "status": run.get("status", ""),
                        "conclusion": run.get("conclusion", ""),
                        "branch": run.get("head_branch", ""),
                        "sha": (run.get("head_sha") or "")[:8],
                        "created_at": run.get("created_at", ""),
                        "url": run.get("html_url", ""),
                    }
                )
    except Exception as exc:  # noqa: BLE001
        errors.append(f"GitHub Actions failed: {exc}")

    return {
        "ok": bool(commits or workflow_runs) or not errors,
        "configured": True,
        "repo_key": spec.key,
        "repo": spec.repo,
        "branch": spec.default_branch,
        "commits": commits,
        "workflow_runs": workflow_runs,
        "errors": errors,
    }


def get_ci_status(
    settings,
    *,
    service: str = "",
    limit: int = 5,
    token_provider: Callable[[], str] | None = None,
    http_client=None,
) -> dict[str, Any]:
    """Combined CI/CD status: Cloud Build + GitHub commits & Actions."""
    return {
        "ok": True,
        "service": service or "all",
        "cloud_build": fetch_cloud_build_runs(
            settings,
            service=service,
            limit=limit,
            token_provider=token_provider,
            http_client=http_client,
        ),
        "github": (
            fetch_github_ci_status(settings, service=service, limit=limit, http_client=http_client)
            if service
            else {"ok": False, "configured": False, "error": "Specify a service/repo to check GitHub commits."}
        ),
    }


def _parse_iso(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def correlate_recent_deploys(
    service: str,
    settings,
    *,
    hours: int | None = None,
    now: datetime | None = None,
    token_provider: Callable[[], str] | None = None,
    http_client=None,
) -> dict[str, Any]:
    """Check if *service* had a Cloud Build deploy or GitHub commit within *hours*.

    Used by ``log_router.py`` for automatic deploy-to-incident correlation.
    """
    window_h = min(
        max(1, int(hours or getattr(settings, "devops_deploy_correlation_hours", 2) or 2)),
        48,
    )
    anchor = now or datetime.now(timezone.utc)
    cutoff = anchor - timedelta(hours=window_h)

    recent_builds: list[dict] = []
    recent_commits: list[dict] = []

    cb = fetch_cloud_build_runs(
        settings,
        service=service,
        limit=5,
        token_provider=token_provider,
        http_client=http_client,
    )
    if cb.get("ok"):
        for b in cb.get("builds") or []:
            dt = _parse_iso(b.get("finish_time") or b.get("create_time") or "")
            if dt and dt >= cutoff:
                recent_builds.append(b)

    gh = fetch_github_ci_status(settings, service=service, limit=5, http_client=http_client)
    if gh.get("ok"):
        for c in gh.get("commits") or []:
            dt = _parse_iso(c.get("date") or "")
            if dt and dt >= cutoff:
                recent_commits.append(c)

    correlated = bool(recent_builds or recent_commits)
    return {
        "correlated": correlated,
        "service": service,
        "window_hours": window_h,
        "recent_builds": recent_builds[:3],
        "recent_commits": recent_commits[:3],
        "recommendation": (
            f"Terdeteksi perubahan/deploy pada `{service}` dalam {window_h} jam terakhir — "
            f"pertimbangkan rollback revision jika error 5xx terus meningkat."
            if correlated
            else ""
        ),
    }
