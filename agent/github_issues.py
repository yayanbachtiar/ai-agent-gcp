"""Approved GitHub Issue creator for the Cloud -> Local Antigravity bridge.

Safety invariant:
- The LLM / CrewAI worker can ONLY call :func:`propose_github_issue`, which
  writes a ``pending`` action to the approval store.
- :func:`create_github_issue` is ONLY invoked by :func:`agent.tools.execute_action`
  after the approver explicitly approves the Slack card.
"""

from __future__ import annotations

import json
import requests

from .repo_registry import RepoConfig, RepoRegistry


class GitHubIssueError(RuntimeError):
    """Raised when creating a GitHub Issue fails or configuration is missing."""


def _clip(text: str, limit: int = 3500) -> str:
    clean = (text or "").strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3] + "..."


def format_issue_body(
    report,
    repo_cfg: RepoConfig,
    *,
    job_id: str = "",
    incident_id: str = "",
    source: str = "",
    user_query: str = "",
    slack_channel_id: str = "",
    slack_thread_ts: str = "",
    approved_by: str = "",
    action_id: str = "",
) -> str:
    """Format an Antigravity-friendly Markdown GitHub Issue body from an OpsAdvisoryReport."""
    data = report.to_dict() if hasattr(report, "to_dict") else dict(report)
    severity = str(data.get("severity") or "medium").lower()
    summary = _clip(str(data.get("summary_and_impact") or ""), 2000)
    root_cause = _clip(str(data.get("suspected_root_cause") or ""), 2000)
    recommended_fix = _clip(str(data.get("recommended_fix") or ""), 2000)
    log_summary = _clip(str(data.get("log_summary") or ""), 1500)
    db_findings = _clip(str(data.get("db_findings") or ""), 1500)
    code_locations = list(data.get("code_locations") or [])
    task_breakdown = list(data.get("task_breakdown") or [])
    verification_steps = list(data.get("verification_steps") or [])

    lines: list[str] = [
        "## Summary & Impact",
        f"- **Repository:** `{repo_cfg.repo}` (`{repo_cfg.key}`)",
        f"- **Severity:** `{severity}`",
    ]
    if incident_id or job_id:
        lines.append(f"- **Incident / Job ID:** `{incident_id or job_id}`")
    if source:
        lines.append(f"- **Source:** {source}")
    if slack_channel_id:
        thread_part = f" (thread `{slack_thread_ts}`)" if slack_thread_ts else ""
        lines.append(f"- **Slack Origin:** `{slack_channel_id}`{thread_part}")
    if repo_cfg.local_path_hint:
        lines.append(f"- **Local Workspace Hint:** `{repo_cfg.local_path_hint}`")
    if user_query:
        lines.append(f"- **Original Report / Alert:** {_clip(user_query, 300)}")
    if summary:
        lines.extend(["", summary])

    lines.extend(["", "## Suspected Root Cause", root_cause or "_Not specified._"])

    lines.extend(["", "## Code Locations"])
    if code_locations:
        for loc in code_locations:
            if isinstance(loc, dict):
                fpath = str(loc.get("file") or "").strip()
                line_no = loc.get("line")
                ref = f"`{fpath}:{line_no}`" if line_no else f"`{fpath}`"
                reason = str(loc.get("reason") or "").strip()
                lines.append(f"- {ref}" + (f" — {reason}" if reason else ""))
            else:
                lines.append(f"- `{loc}`")
    else:
        lines.append("- _Verify exact file & line locally in workspace._")

    if log_summary or db_findings:
        lines.extend(["", "## Evidence (Logs & DB)"])
        if log_summary:
            lines.extend(["**Logs:**", log_summary])
        if db_findings:
            lines.extend(["", "**DB Findings:**", db_findings])

    if recommended_fix:
        lines.extend(["", "## Recommended Fix", recommended_fix])

    lines.extend(["", "## Task Breakdown"])
    if task_breakdown:
        for step in task_breakdown:
            lines.append(f"- [ ] {step}")
    else:
        lines.append("- [ ] Reproduce & verify root cause at suspected code location")
        lines.append("- [ ] Implement fix and add regression tests")

    lines.extend(["", "## Verification"])
    if verification_steps:
        for step in verification_steps:
            lines.append(f"- [ ] {step}")
    elif repo_cfg.test_command:
        lines.append(f"- [ ] Run `{repo_cfg.test_command}`")
    else:
        lines.append("- [ ] Run unit tests / build and verify fix")

    footer_bits = ["Created via AI Agent GCP Slack Approval"]
    if approved_by:
        footer_bits.append(f"approved by `{approved_by}`")
    if action_id:
        footer_bits.append(f"action_id: `{action_id}`")
    lines.extend(["", "---", f"_{' · '.join(footer_bits)}_"])
    return "\n".join(lines)


def build_issue_payload(
    report,
    repo_cfg: RepoConfig,
    *,
    job_id: str = "",
    incident_id: str = "",
    source: str = "",
    user_query: str = "",
    slack_channel_id: str = "",
    slack_thread_ts: str = "",
) -> dict:
    """Build the JSON spec stored inside an approval action for ``create_github_issue``."""
    data = report.to_dict() if hasattr(report, "to_dict") else dict(report)
    severity = str(data.get("severity") or "medium").lower()
    raw_title = str(data.get("issue_title") or "").strip()
    if not raw_title:
        first_line = str(data.get("summary_and_impact") or "Production incident fix").splitlines()[0]
        raw_title = f"[{repo_cfg.key}] {first_line}"
    title = raw_title[:120].strip()

    labels = list(dict.fromkeys([*repo_cfg.default_labels, f"severity:{severity}"]))
    body = format_issue_body(
        data,
        repo_cfg,
        job_id=job_id,
        incident_id=incident_id,
        source=source,
        user_query=user_query,
        slack_channel_id=slack_channel_id,
        slack_thread_ts=slack_thread_ts,
    )
    return {
        "repo_key": repo_cfg.key,
        "repo": repo_cfg.repo,
        "title": title,
        "body": body,
        "labels": labels,
        "severity": severity,
        "code_locations": list(data.get("code_locations") or []),
        "task_breakdown": list(data.get("task_breakdown") or []),
        "verification_steps": list(data.get("verification_steps") or []),
        "job_id": job_id,
        "incident_id": incident_id,
        "local_path_hint": repo_cfg.local_path_hint,
        "test_command": repo_cfg.test_command,
    }


def propose_github_issue(
    report,
    store,
    settings,
    *,
    requested_by: str,
    channel_id: str,
    job_id: str = "",
    incident_id: str = "",
    source: str = "",
    user_query: str = "",
    slack_thread_ts: str = "",
    service_hint: str = "",
    registry: RepoRegistry | None = None,
) -> dict | None:
    """Create a pending ``create_github_issue`` approval record when *report* needs a code fix.

    Returns the pending action dict, or ``None`` if no code fix is needed or no
    target repository can be resolved.
    """
    data = report.to_dict() if hasattr(report, "to_dict") else dict(report)
    if not data.get("needs_code_fix"):
        return None

    reg = registry or RepoRegistry.from_settings(settings)
    hint = str(data.get("target_repo_key") or "").strip() or (service_hint or "").strip()
    repo_cfg = reg.resolve(hint)
    if repo_cfg is None or repo_cfg.provider != "github":
        return None

    spec = build_issue_payload(
        data,
        repo_cfg,
        job_id=job_id,
        incident_id=incident_id,
        source=source,
        user_query=user_query,
        slack_channel_id=channel_id,
        slack_thread_ts=slack_thread_ts,
    )
    summary = f"Create GitHub Issue in {repo_cfg.repo}: {spec['title']}"
    return store.propose(
        action="create_github_issue",
        target=repo_cfg.repo,
        command=["create_github_issue", json.dumps(spec, ensure_ascii=False)],
        summary=summary,
        requested_by=requested_by or "ai-agent-gcp",
        channel_id=channel_id,
    )


def create_github_issue(
    spec: dict,
    *,
    settings=None,
    registry: RepoRegistry | None = None,
    approved_by: str = "",
    action_id: str = "",
    request_fn=None,
) -> dict:
    """Execute an approved ``create_github_issue`` payload via GitHub REST API v3."""
    reg = registry or RepoRegistry.from_settings(settings)
    repo_hint = str(spec.get("repo_key") or spec.get("repo") or "").strip()
    repo_cfg = reg.resolve(repo_hint)
    repo_slug = str(spec.get("repo") or (repo_cfg.repo if repo_cfg else "")).strip().strip("/")
    if not repo_slug or "/" not in repo_slug:
        raise GitHubIssueError(f"invalid or unconfigured target GitHub repo: {repo_hint!r}")

    fallback_token = (
        getattr(settings, "github_issue_token", "") if settings is not None else ""
    )
    token = (
        repo_cfg.resolve_issue_token(fallback_token)
        if repo_cfg is not None
        else str(fallback_token or "").strip()
    )
    if not token:
        env_name = repo_cfg.issue_token_env if repo_cfg and repo_cfg.issue_token_env else "GITHUB_ISSUE_TOKEN"
        raise GitHubIssueError(
            f"GitHub issue token is not configured for {repo_slug} (set {env_name} or GITHUB_ISSUE_TOKEN)"
        )

    api_base = (
        (repo_cfg.api_base_url if repo_cfg and repo_cfg.api_base_url else "")
        or (getattr(settings, "git_api_base_url", "") if settings is not None else "")
        or "https://api.github.com"
    ).rstrip("/")

    title = str(spec.get("title") or "").strip()
    if not title:
        raise GitHubIssueError("issue title must not be empty")
    body = str(spec.get("body") or "").strip()
    if approved_by and approved_by not in body:
        body += f"\n\n_Approved by `{approved_by}`" + (f" (action `{action_id}`)" if action_id else "") + "._"
    labels = [str(lbl).strip() for lbl in (spec.get("labels") or []) if str(lbl).strip()]

    req_fn = request_fn or requests.post
    url = f"{api_base}/repos/{repo_slug}/issues"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    payload: dict = {"title": title, "body": body}
    if labels:
        payload["labels"] = labels

    resp = req_fn(url, headers=headers, json=payload, timeout=20)
    status = getattr(resp, "status_code", 201)
    if status >= 400:
        err_body = str(getattr(resp, "text", ""))[:300]
        raise GitHubIssueError(f"GitHub API HTTP {status} creating issue in {repo_slug}: {err_body}")

    created = resp.json() if hasattr(resp, "json") else {}
    out: dict = {
        "ok": True,
        "returncode": 0,
        "repo": repo_slug,
        "issue_number": created.get("number"),
        "issue_url": created.get("html_url", ""),
        "title": created.get("title", title),
    }
    if (
        settings is not None
        and getattr(settings, "self_engineer_cloudbuild_enabled", False)
        and "self-improve" in labels
        and created.get("number")
    ):
        project_id = (
            getattr(settings, "gcp_project_id", "")
            or getattr(settings, "gcp_logging_project_id", "")
        ).strip()
        region = (getattr(settings, "gcp_region", "asia-southeast2") or "asia-southeast2").strip()
        if project_id:
            try:
                out["cloudbuild"] = trigger_self_engineer_cloudbuild(
                    int(created["number"]),
                    repo_slug,
                    project_id=project_id,
                    region=region,
                )
            except Exception as exc:  # noqa: BLE001 - never fail issue creation
                out["cloudbuild"] = {"ok": False, "error": str(exc)}
    return out


def trigger_self_engineer_cloudbuild(
    issue_number: int,
    repo_slug: str,
    *,
    project_id: str,
    region: str = "asia-southeast2",
    base_branch: str = "main",
    primary_model: str = "gemini-3-flash",
    fallback_model: str = "gemini-4-hydrogen",
    gemini_secret_name: str = "ai-agent-gemini-api-key",
    github_secret_name: str = "ai-agent-github-token",
    request_fn=None,
    token_fn=None,
) -> dict:
    """Trigger an isolated Cloud Build job to run ``scripts/self_engineer.py``."""
    if token_fn is not None:
        access_token = token_fn()
    else:
        import google.auth
        from google.auth.transport.requests import Request as GoogleAuthRequest

        creds, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        creds.refresh(GoogleAuthRequest())
        access_token = creds.token

    script = (
        "apt-get update -qq && apt-get install -y -qq git >/dev/null && "
        "rm -rf /tmp/repo && "
        f'git clone --depth 1 --branch "{base_branch}" '
        f'"https://x-access-token:${{GITHUB_TOKEN}}@github.com/{repo_slug}.git" /tmp/repo && '
        "cd /tmp/repo && "
        "pip install --no-cache-dir -q -r requirements.txt pytest && "
        f'export GITHUB_REPOSITORY="{repo_slug}" && '
        f'export SELF_ENGINEER_MODEL="{primary_model}" && '
        f'export SELF_ENGINEER_FALLBACK_MODEL="{fallback_model}" && '
        f"python scripts/self_engineer.py --issue {int(issue_number)} --create-pr --comment-on-fail"
    )

    build_body = {
        "steps": [
            {
                "id": "SelfEngineer",
                "name": "python:3.12-slim",
                "entrypoint": "bash",
                "args": ["-euo", "pipefail", "-c", script],
                "secretEnv": ["GEMINI_API_KEY", "GITHUB_TOKEN"],
            }
        ],
        "availableSecrets": {
            "secretManager": [
                {
                    "versionName": f"projects/{project_id}/secrets/{gemini_secret_name}/versions/latest",
                    "env": "GEMINI_API_KEY",
                },
                {
                    "versionName": f"projects/{project_id}/secrets/{github_secret_name}/versions/latest",
                    "env": "GITHUB_TOKEN",
                },
            ]
        },
        "timeout": "600s",
        "options": {"logging": "CLOUD_LOGGING_ONLY"},
    }

    post = request_fn or requests.post
    url = f"https://cloudbuild.googleapis.com/v1/projects/{project_id}/locations/{region}/builds"
    resp = post(
        url,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
        },
        json=build_body,
        timeout=20,
    )
    status = getattr(resp, "status_code", 200)
    if status >= 400:
        err_body = str(getattr(resp, "text", ""))[:300]
        raise GitHubIssueError(f"Cloud Build trigger HTTP {status}: {err_body}")
    data = resp.json() if hasattr(resp, "json") else {}
    meta = (data.get("metadata") or {}).get("build") or {}
    return {
        "ok": True,
        "build_id": meta.get("id", ""),
        "log_url": meta.get("logUrl", ""),
        "region": region,
    }
