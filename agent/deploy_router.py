"""Cloud Build deploy notification router for Watch Tower and client Slack threads.

Receives post-deploy webhooks from Cloud Build (``POST /webhooks/deploy-notify``),
parses Git commit trailers (``Slack-Thread:``, ``Slack-Mention:``, ``Client-Note:``),
and routes notifications cleanly:

- **Deploy succeeded + valid ``Slack-Thread`` in allowlist**:
  Replies directly to the client thread with a concise, friendly note AND posts
  the full technical deploy card (with version & changelog) to Watch Tower.
- **Deploy succeeded + no ``Slack-Thread``**:
  Posts the deploy card (with version & changelog) to Watch Tower only.
- **Deploy / build failed**:
  Posts a failure alert to Watch Tower only (never replies to client threads).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hmac
import json
import os
import re
from typing import Any
import urllib.error
import urllib.request


_SLACK_URL_RE = re.compile(
    r"https?://[^/\s]+/archives/([A-Z0-9]+)/p(\d{10})(\d{6})",
    re.I,
)
_CHANNEL_TS_RE = re.compile(
    r"^([A-Z0-9]+)[/:](\d{10}\.\d{6})$",
    re.I,
)
_CHANNEL_P_TS_RE = re.compile(
    r"^([A-Z0-9]+)[/:]p(\d{10})(\d{6})$",
    re.I,
)
_TRAILER_RE = re.compile(
    r"^\s*(Slack-Thread|Slack-Mention|Client-Note)\s*:\s*(.+?)\s*$",
    re.I,
)
_CONVENTIONAL_PREFIX_RE = re.compile(
    r"^(?:feat|fix|chore|refactor|perf|docs|style|test|build|ci)(?:\([^)]+\))?!?:\s*",
    re.I,
)


@dataclass
class DeployNotifyEvent:
    """Normalized deploy notification event from Cloud Build / CI."""

    service: str
    repo: str = ""
    branch: str = ""
    commit_sha: str = ""
    version: str = ""
    bump: str = ""
    status: str = "success"  # success | deploy_failed | build_failed
    build_id: str = ""
    author: str = ""
    commit_message: str = ""
    changelog: list[str] = field(default_factory=list)
    release_url: str = ""
    slack_threads: list[tuple[str, str]] = field(default_factory=list)
    slack_mentions: list[str] = field(default_factory=list)
    client_note: str = ""


def _get_header(headers: dict, name: str) -> str:
    target = name.lower()
    for key, value in (headers or {}).items():
        if str(key).lower() == target:
            return str(value)
    return ""


def verify_deploy_webhook_secret(
    expected_secret: str,
    headers: dict,
    *,
    query_token: str = "",
) -> bool:
    """Verify Cloud Build / CI deploy webhook secret via Bearer, X-Webhook-Secret, or ?token=."""
    if not expected_secret:
        return True
    candidates: list[str] = []
    auth = _get_header(headers, "Authorization").strip()
    if auth.lower().startswith("bearer "):
        candidates.append(auth[7:].strip())
    header_secret = _get_header(headers, "X-Webhook-Secret").strip()
    if header_secret:
        candidates.append(header_secret)
    if query_token:
        candidates.append(query_token.strip())
    return any(hmac.compare_digest(expected_secret, c) for c in candidates if c)


def parse_slack_thread(raw: str) -> tuple[str, str] | None:
    """Parse a Slack permalink URL or ``CHANNEL/TS`` into ``(channel_id, thread_ts)``."""
    text = (raw or "").strip().strip("<>")
    if not text:
        return None
    m = _SLACK_URL_RE.search(text)
    if m:
        return m.group(1).upper(), f"{m.group(2)}.{m.group(3)}"
    m = _CHANNEL_TS_RE.match(text)
    if m:
        return m.group(1).upper(), m.group(2)
    m = _CHANNEL_P_TS_RE.match(text)
    if m:
        return m.group(1).upper(), f"{m.group(2)}.{m.group(3)}"
    return None


def extract_commit_trailers(commit_message: str) -> dict[str, list[str]]:
    """Extract ``Slack-Thread``, ``Slack-Mention``, and ``Client-Note`` trailers from a commit body."""
    out: dict[str, list[str]] = {
        "slack_thread": [],
        "slack_mention": [],
        "client_note": [],
    }
    for line in (commit_message or "").splitlines():
        m = _TRAILER_RE.match(line)
        if not m:
            continue
        key = m.group(1).lower().replace("-", "_")
        val = m.group(2).strip()
        if val:
            out[key].append(val)
    return out


def _normalize_mention(raw: str) -> str:
    val = (raw or "").strip()
    if not val:
        return ""
    if val.startswith("<@") and val.endswith(">"):
        return val
    val = val.lstrip("@")
    if re.match(r"^[UW][A-Z0-9]+$", val, re.I):
        return f"<@{val.upper()}>"
    return val


def _normalize_status(raw: str) -> str:
    s = (raw or "success").strip().lower()
    if s in ("ok", "succeeded", "success", "passed"):
        return "success"
    if s in ("deploy_failed", "deploy_error"):
        return "deploy_failed"
    if s in ("build_failed", "build_error", "failed", "failure", "error"):
        return "build_failed"
    return s


def parse_deploy_notify_payload(payload: dict[str, Any]) -> DeployNotifyEvent:
    """Parse raw JSON payload from Cloud Build into a normalized ``DeployNotifyEvent``."""
    if not isinstance(payload, dict):
        payload = {}

    service = str(payload.get("service") or payload.get("service_name") or "").strip()
    repo = str(payload.get("repo") or payload.get("repo_name") or "").strip()
    if not service:
        service = repo or "unknown-service"

    commit_message = str(payload.get("commit_message") or "").strip()
    trailers = extract_commit_trailers(commit_message)

    raw_threads: list[str] = []
    explicit_thread = payload.get("slack_thread")
    if isinstance(explicit_thread, str) and explicit_thread.strip():
        raw_threads.append(explicit_thread.strip())
    elif isinstance(explicit_thread, list):
        raw_threads.extend(str(x).strip() for x in explicit_thread if str(x).strip())
    raw_threads.extend(trailers["slack_thread"])

    parsed_threads: list[tuple[str, str]] = []
    seen_threads: set[tuple[str, str]] = set()
    for item in raw_threads:
        parsed = parse_slack_thread(item)
        if parsed and parsed not in seen_threads:
            seen_threads.add(parsed)
            parsed_threads.append(parsed)

    raw_mentions: list[str] = []
    explicit_mention = payload.get("slack_mention")
    if isinstance(explicit_mention, str) and explicit_mention.strip():
        raw_mentions.append(explicit_mention.strip())
    elif isinstance(explicit_mention, list):
        raw_mentions.extend(str(x).strip() for x in explicit_mention if str(x).strip())
    raw_mentions.extend(trailers["slack_mention"])

    mentions: list[str] = []
    for item in raw_mentions:
        for part in re.split(r"[\s,]+", item):
            norm = _normalize_mention(part)
            if norm and norm not in mentions:
                mentions.append(norm)

    client_note = str(payload.get("client_note") or "").strip()
    if not client_note and trailers["client_note"]:
        client_note = " ".join(trailers["client_note"]).strip()

    raw_changelog = payload.get("changelog")
    changelog: list[str] = []
    if isinstance(raw_changelog, list):
        changelog = [str(item).strip() for item in raw_changelog if str(item).strip()]
    elif isinstance(raw_changelog, str) and raw_changelog.strip():
        changelog = [
            line.strip().lstrip("-*•").strip()
            for line in raw_changelog.splitlines()
            if line.strip()
        ]

    commit_sha = str(payload.get("commit_sha") or payload.get("short_sha") or "").strip()

    return DeployNotifyEvent(
        service=service,
        repo=repo,
        branch=str(payload.get("branch") or "").strip(),
        commit_sha=commit_sha,
        version=str(payload.get("version") or "").strip(),
        bump=str(payload.get("bump") or "").strip().lower(),
        status=_normalize_status(str(payload.get("status") or "success")),
        build_id=str(payload.get("build_id") or "").strip(),
        author=str(payload.get("author") or "").strip(),
        commit_message=commit_message,
        changelog=changelog,
        release_url=str(payload.get("release_url") or "").strip(),
        slack_threads=parsed_threads,
        slack_mentions=mentions,
        client_note=client_note,
    )


def _commit_subject(commit_message: str) -> str:
    first = (commit_message or "").splitlines()[0].strip() if commit_message else ""
    return _CONVENTIONAL_PREFIX_RE.sub("", first).strip() or first


def build_client_reply_text(event: DeployNotifyEvent) -> str:
    """Build a concise, friendly Indonesian Slack thread reply for clients."""
    greeting = "Halo"
    if event.slack_mentions:
        greeting = f"Halo {' '.join(event.slack_mentions)}"

    summary = event.client_note or _commit_subject(event.commit_message) or f"Pembaruan layanan {event.service}"
    version_tag = f" (`{event.version}`)" if event.version else ""

    lines = [
        f"{greeting}, perbaikan untuk *{event.service}*{version_tag} sudah selesai dan berhasil di-deploy.",
        "",
        f"*Ringkasan perubahan:* {summary}",
    ]
    if event.changelog and not event.client_note:
        preview = event.changelog[:5]
        lines.append("")
        lines.append("*Changelog:*")
        for item in preview:
            lines.append(f"• {item}")
        if len(event.changelog) > len(preview):
            lines.append(f"• _...dan {len(event.changelog) - len(preview)} perubahan lainnya_")

    lines.append("")
    lines.append("Silakan dicoba kembali ya (refresh halaman jika masih ter-cache). Kabari jika masih ada kendala!")
    return "\n".join(lines)


def build_watch_tower_blocks(
    event: DeployNotifyEvent,
    *,
    replied_threads: list[tuple[str, str]] | None = None,
) -> tuple[str, list[dict]]:
    """Build a rich Slack Block Kit deploy report (version + changelog) for Watch Tower."""
    version_label = f"`{event.version}`" if event.version else "_untagged_"
    if event.bump:
        version_label += f" ({event.bump})"

    if event.status == "success":
        header = f":white_check_mark: *Deploy Berhasil — {event.service}*"
        fallback = f"Deploy Berhasil: {event.service} {event.version or event.commit_sha}".strip()
    elif event.status == "deploy_failed":
        header = f":warning: *Build Berhasil, Deploy Gagal — {event.service}*"
        fallback = f"Deploy Gagal: {event.service} {event.commit_sha}".strip()
    else:
        header = f":x: *Build Gagal — {event.service}*"
        fallback = f"Build Gagal: {event.service} {event.commit_sha}".strip()

    fields = [
        {"type": "mrkdwn", "text": f"*Service:*\n`{event.service}`"},
        {"type": "mrkdwn", "text": f"*Version:*\n{version_label}"},
        {"type": "mrkdwn", "text": f"*Repo / Branch:*\n`{event.repo or '-'}` (`{event.branch or '-'}`)"},
        {"type": "mrkdwn", "text": f"*Commit / Author:*\n`{(event.commit_sha[:8] if event.commit_sha else '-')}` · {event.author or '-'}"},
    ]

    blocks: list[dict] = [
        {"type": "section", "text": {"type": "mrkdwn", "text": header}},
        {"type": "section", "fields": fields},
    ]

    if event.changelog:
        max_items = 15
        shown = event.changelog[:max_items]
        changelog_text = "\n".join(f"• {line}" for line in shown)
        if len(event.changelog) > max_items:
            changelog_text += f"\n• _...+{len(event.changelog) - max_items} perubahan lainnya_"
        if len(changelog_text) > 2800:
            changelog_text = changelog_text[:2790] + "\n..."
        blocks.append(
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"*Changelog:*\n{changelog_text}"},
            }
        )
    elif event.commit_message:
        subject = event.commit_message.splitlines()[0].strip()
        blocks.append(
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"*Commit:*\n• {subject}"},
            }
        )

    context_parts: list[str] = []
    if event.build_id:
        context_parts.append(f"Build ID: `{event.build_id}`")
    if event.release_url:
        context_parts.append(f"<{event.release_url}|GitHub Tag/Release>")
    if replied_threads:
        thread_refs = ", ".join(f"<#{ch}> (`{ts}`)" for ch, ts in replied_threads)
        context_parts.append(f"Client thread dibalas: {thread_refs}")

    if context_parts:
        blocks.append(
            {
                "type": "context",
                "elements": [{"type": "mrkdwn", "text": " · ".join(context_parts)}],
            }
        )

    return fallback, blocks


def _github_token_for_repo(repo: str, settings=None) -> str:
    """Resolve a GitHub token for ``owner/name`` from environment / repos.yaml."""
    candidates: list[str] = []
    try:
        from .repo_registry import get_repo_registry

        registry = get_repo_registry(getattr(settings, "repos_path", "repos.yaml") if settings else "repos.yaml")
        spec = registry.resolve(repo)
        if spec is not None:
            read_tok, issue_tok = registry.resolve_tokens(spec)
            candidates.extend([read_tok, issue_tok])
    except Exception:  # noqa: BLE001
        pass
    if settings is not None:
        candidates.extend([
            str(getattr(settings, "git_token", "") or ""),
            str(getattr(settings, "github_issue_token", "") or ""),
        ])
    candidates.extend([
        os.environ.get("GITHUB_READ_TOKEN", ""),
        os.environ.get("GITHUB_ISSUE_TOKEN", ""),
        os.environ.get("GIT_TOKEN", ""),
    ])
    for tok in candidates:
        if tok and tok.strip():
            return tok.strip()
    return ""


def _gh_get_json(url: str, token: str, timeout: float = 8.0) -> dict[str, Any] | None:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "ai-agent-gcp-deploy-notify",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, ValueError, TimeoutError):
        return None


def enrich_deploy_event_from_github(
    event: DeployNotifyEvent,
    *,
    settings=None,
    fetch_json=_gh_get_json,
) -> DeployNotifyEvent:
    """Fill missing commit_message, author, version, changelog, and trailers from GitHub API.

    Cloud Build GitHub triggers download a source tarball without ``.git/``, so
    commit metadata and tags are often empty in the raw Cloud Build payload.
    """
    if not event.repo or "/" not in event.repo:
        return event

    token = _github_token_for_repo(event.repo, settings=settings)

    if event.commit_sha and (not event.commit_message or not event.author):
        commit_data = fetch_json(
            f"https://api.github.com/repos/{event.repo}/commits/{event.commit_sha}",
            token,
        )
        if isinstance(commit_data, dict):
            commit_obj = commit_data.get("commit") or {}
            if not event.commit_message:
                event.commit_message = str(commit_obj.get("message") or "").strip()
            if not event.author:
                author_obj = commit_obj.get("author") or {}
                event.author = str(author_obj.get("name") or "").strip()

    if not event.version or not event.changelog:
        rel_data = fetch_json(
            f"https://api.github.com/repos/{event.repo}/releases/latest",
            token,
        )
        if isinstance(rel_data, dict):
            tag_name = str(rel_data.get("tag_name") or "").strip()
            if tag_name and not event.version:
                event.version = tag_name
            html_url = str(rel_data.get("html_url") or "").strip()
            if html_url and not event.release_url:
                event.release_url = html_url
            body = str(rel_data.get("body") or "").strip()
            if body and not event.changelog:
                event.changelog = [
                    line.strip().lstrip("-*•").strip()
                    for line in body.splitlines()
                    if line.strip().startswith(("-", "*", "•"))
                ]

    if not event.changelog and event.commit_message:
        subject = event.commit_message.splitlines()[0].strip()
        short_sha = event.commit_sha[:8] if event.commit_sha else ""
        if subject:
            event.changelog = [f"{subject} (`{short_sha}`)" if short_sha else subject]

    if event.commit_message:
        trailers = extract_commit_trailers(event.commit_message)
        existing_threads = set(event.slack_threads)
        for raw_t in trailers["slack_thread"]:
            parsed = parse_slack_thread(raw_t)
            if parsed and parsed not in existing_threads:
                existing_threads.add(parsed)
                event.slack_threads.append(parsed)
        for raw_m in trailers["slack_mention"]:
            for part in re.split(r"[\s,]+", raw_m):
                norm = _normalize_mention(part)
                if norm and norm not in event.slack_mentions:
                    event.slack_mentions.append(norm)
        if not event.client_note and trailers["client_note"]:
            event.client_note = " ".join(trailers["client_note"]).strip()

    if len(event.commit_sha) > 12:
        event.commit_sha = event.commit_sha[:8]

    return event
