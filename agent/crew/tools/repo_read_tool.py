"""Strictly read-only Git repository inspection tool (NO branches, PRs, or writes)."""

from __future__ import annotations

import base64
import json
import re
from urllib.parse import quote

import requests
from pydantic import BaseModel, Field

ALLOWED_READ_ACTIONS = frozenset({"read_file", "list_directory", "search_code"})
_MAX_FILE_CHARS = 12000
_SAFE_REF_RE = re.compile(r"^[A-Za-z0-9._/-]{1,120}$")


class RepoReadError(RuntimeError):
    """Raised when a read-only Git repository API call fails or is invalid."""


def _validate_rel_path(path: str, *, allow_empty: bool = False) -> str:
    clean = (path or "").strip()
    if not clean:
        if allow_empty:
            return ""
        raise ValueError("path must not be empty")
    if clean.startswith("/") or "\\" in clean or ".." in clean.split("/"):
        raise ValueError(f"unsafe repository path: {path!r}")
    return clean.strip("/")


def _validate_ref(ref: str) -> str:
    clean = (ref or "").strip()
    if not clean:
        return ""
    if ".." in clean or not _SAFE_REF_RE.match(clean):
        raise ValueError(f"unsafe git ref: {ref!r}")
    return clean


class ReadOnlyRepoClient:
    """HTTP GET-only client for GitHub REST API v3 and GitLab REST API v4."""

    def __init__(
        self,
        provider: str,
        repo: str,
        token: str,
        base_branch: str = "main",
        api_base_url: str = "",
        request_fn=None,
    ):
        self.provider = (provider or "github").strip().lower()
        if self.provider not in ("github", "gitlab"):
            raise ValueError(f"unsupported git provider: {self.provider!r}")
        self.repo = (repo or "").strip().strip("/")
        self.token = (token or "").strip()
        self.base_branch = (base_branch or "main").strip()
        if api_base_url:
            self.api_base_url = api_base_url.rstrip("/")
        elif self.provider == "github":
            self.api_base_url = "https://api.github.com"
        else:
            self.api_base_url = "https://gitlab.com/api/v4"
        self._request_fn = request_fn or requests.request

    @property
    def is_configured(self) -> bool:
        return bool(self.repo and self.token)

    def _headers(self) -> dict[str, str]:
        if self.provider == "github":
            return {
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            }
        return {
            "PRIVATE-TOKEN": self.token,
            "Accept": "application/json",
        }

    def _get(self, url: str, params: dict | None = None) -> dict | list:
        if not self.is_configured:
            raise RepoReadError("GIT_REPO and GIT_TOKEN must be configured for repo inspection")
        resp = self._request_fn(
            "GET",
            url,
            headers=self._headers(),
            params=params or {},
            timeout=15,
        )
        status = getattr(resp, "status_code", 200)
        if status >= 400:
            body = str(getattr(resp, "text", ""))[:300]
            raise RepoReadError(f"{self.provider} API HTTP {status}: {body}")
        return resp.json()

    def read_file(
        self,
        path: str,
        ref: str | None = None,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> dict:
        safe_path = _validate_rel_path(path, allow_empty=False)
        branch = _validate_ref(ref or "") or self.base_branch

        if self.provider == "github":
            url = f"{self.api_base_url}/repos/{self.repo}/contents/{quote(safe_path, safe='/')}"
            data = self._get(url, params={"ref": branch})
            if isinstance(data, list):
                raise RepoReadError(f"{safe_path!r} is a directory, not a file")
            encoded = data.get("content", "")
            raw_text = base64.b64decode(encoded.encode("ascii")).decode(
                "utf-8", errors="replace"
            )
        else:
            encoded_repo = quote(self.repo, safe="")
            encoded_path = quote(safe_path, safe="")
            url = f"{self.api_base_url}/projects/{encoded_repo}/repository/files/{encoded_path}"
            data = self._get(url, params={"ref": branch})
            encoded = data.get("content", "")
            raw_text = base64.b64decode(encoded.encode("ascii")).decode(
                "utf-8", errors="replace"
            )

        lines = raw_text.splitlines()
        total_lines = len(lines)
        start = max(1, int(start_line)) if start_line else 1
        end = min(total_lines, int(end_line)) if end_line else total_lines
        sliced = lines[start - 1 : end]
        numbered = "\n".join(
            f"{lineno}: {line}" for lineno, line in enumerate(sliced, start=start)
        )
        truncated = False
        if len(numbered) > _MAX_FILE_CHARS:
            numbered = numbered[: _MAX_FILE_CHARS - 3] + "..."
            truncated = True
        return {
            "path": safe_path,
            "ref": branch,
            "total_lines": total_lines,
            "start_line": start,
            "end_line": end,
            "truncated": truncated,
            "content": numbered,
        }

    def list_directory(self, path: str = "", ref: str | None = None) -> dict:
        safe_path = _validate_rel_path(path, allow_empty=True)
        branch = _validate_ref(ref or "") or self.base_branch

        if self.provider == "github":
            suffix = f"/{quote(safe_path, safe='/')}" if safe_path else ""
            url = f"{self.api_base_url}/repos/{self.repo}/contents{suffix}"
            data = self._get(url, params={"ref": branch})
            items = data if isinstance(data, list) else [data]
            entries = [
                {
                    "name": item.get("name", ""),
                    "path": item.get("path", ""),
                    "type": item.get("type", ""),
                }
                for item in items[:100]
            ]
        else:
            encoded_repo = quote(self.repo, safe="")
            url = f"{self.api_base_url}/projects/{encoded_repo}/repository/tree"
            params = {"ref": branch, "per_page": 100}
            if safe_path:
                params["path"] = safe_path
            data = self._get(url, params=params)
            entries = [
                {
                    "name": item.get("name", ""),
                    "path": item.get("path", ""),
                    "type": item.get("type", ""),
                }
                for item in (data if isinstance(data, list) else [])[:100]
            ]
        return {"path": safe_path or ".", "ref": branch, "entries": entries}

    def search_code(self, query: str, limit: int = 10) -> dict:
        clean = (query or "").strip()
        if not clean:
            raise ValueError("search query must not be empty")
        clamped = min(max(1, int(limit)), 20)

        if self.provider == "github":
            url = f"{self.api_base_url}/search/code"
            data = self._get(
                url,
                params={"q": f"{clean} repo:{self.repo}", "per_page": clamped},
            )
            items = data.get("items", []) if isinstance(data, dict) else []
            matches = [
                {
                    "path": item.get("path", ""),
                    "name": item.get("name", ""),
                    "url": item.get("html_url", ""),
                }
                for item in items[:clamped]
            ]
        else:
            encoded_repo = quote(self.repo, safe="")
            url = f"{self.api_base_url}/projects/{encoded_repo}/search"
            data = self._get(
                url,
                params={"scope": "blobs", "search": clean, "per_page": clamped},
            )
            matches = [
                {
                    "path": item.get("path", item.get("filename", "")),
                    "ref": item.get("ref", ""),
                    "snippet": str(item.get("data", ""))[:300],
                }
                for item in (data if isinstance(data, list) else [])[:clamped]
            ]
        return {"query": clean, "count": len(matches), "matches": matches}


def run_repo_read_action(
    action: str,
    path: str = "",
    query: str = "",
    ref: str = "",
    start_line: int | None = None,
    end_line: int | None = None,
    limit: int = 10,
    repo_key: str = "",
    client: ReadOnlyRepoClient | None = None,
    settings=None,
) -> str:
    """Dispatch a strictly read-only repository inspection action as JSON."""
    act = (action or "").strip().lower()
    if act not in ALLOWED_READ_ACTIONS:
        return json.dumps(
            {
                "ok": False,
                "error": (
                    f"action {action!r} is refused: repo_read_tool is strictly "
                    "read-only (allowed: read_file, list_directory, search_code). "
                    "Branch creation, PR opening, and writes are disabled."
                ),
            }
        )

    if client is None:
        if settings is None:
            return json.dumps({"ok": False, "error": "repo client not configured"})
        from ...repo_registry import RepoRegistry

        registry = RepoRegistry.from_settings(settings)
        resolved = registry.resolve(repo_key) if repo_key else None
        if resolved is not None:
            client = ReadOnlyRepoClient(
                provider=resolved.provider,
                repo=resolved.repo,
                token=resolved.resolve_read_token(getattr(settings, "git_token", "")),
                base_branch=resolved.default_branch,
                api_base_url=resolved.api_base_url
                or getattr(settings, "git_api_base_url", ""),
            )
        else:
            client = ReadOnlyRepoClient(
                provider=getattr(settings, "git_provider", "github"),
                repo=getattr(settings, "git_repo", ""),
                token=getattr(settings, "git_token", ""),
                base_branch=getattr(settings, "git_base_branch", "main"),
                api_base_url=getattr(settings, "git_api_base_url", ""),
            )
    if not client.is_configured:
        return json.dumps(
            {
                "ok": False,
                "error": (
                    "repository inspection is not configured "
                    "(set repos.yaml + org token env var, or GIT_REPO and GIT_TOKEN)"
                ),
            }
        )

    try:
        if act == "read_file":
            res = client.read_file(
                path,
                ref=ref or None,
                start_line=start_line,
                end_line=end_line,
            )
        elif act == "list_directory":
            res = client.list_directory(path, ref=ref or None)
        else:
            res = client.search_code(query, limit=limit)
    except (ValueError, RepoReadError) as exc:
        return json.dumps({"ok": False, "error": str(exc)})

    return json.dumps(
        {"ok": True, "action": act, "repo": client.repo, **res},
        ensure_ascii=False,
    )


class RepoReadToolInput(BaseModel):
    action: str = Field(
        ...,
        description="Read-only action: 'read_file', 'list_directory', or 'search_code'.",
    )
    repo_key: str = Field(
        default="",
        description=(
            "Optional repository key or alias from repos.yaml "
            "(e.g. 'go-ho', 'ho-new', 'outlet', 'go-outlet', 'salon_pos'). "
            "Leave empty to use the default GIT_REPO."
        ),
    )
    path: str = Field(default="", description="Relative file or directory path in the repo.")
    query: str = Field(default="", description="Code search query (for action='search_code').")
    ref: str = Field(default="", description="Optional branch/tag/commit SHA (defaults to repo default branch).")
    start_line: int | None = Field(default=None, description="Optional 1-based start line for read_file.")
    end_line: int | None = Field(default=None, description="Optional 1-based end line for read_file.")
    limit: int = Field(default=10, description="Max matches for search_code (1 to 20).")


class _FallbackRepoReadTool:
    name: str = "repo_read_tool"
    description: str = (
        "Strictly read-only multi-repo code inspection tool. Supports "
        "'read_file', 'list_directory', and 'search_code' across configured "
        "repositories (pass repo_key such as 'go-ho', 'ho-new', 'outlet', "
        "'go-outlet', or 'salon_pos') — never creates branches, commits, or PRs."
    )
    args_schema: type[BaseModel] = RepoReadToolInput

    def __init__(self, settings, client: ReadOnlyRepoClient | None = None):
        self._settings = settings
        self._client = client

    def _run(
        self,
        action: str,
        repo_key: str = "",
        path: str = "",
        query: str = "",
        ref: str = "",
        start_line: int | None = None,
        end_line: int | None = None,
        limit: int = 10,
    ) -> str:
        return run_repo_read_action(
            action=action,
            repo_key=repo_key,
            path=path,
            query=query,
            ref=ref,
            start_line=start_line,
            end_line=end_line,
            limit=limit,
            client=self._client,
            settings=self._settings,
        )

    def run(self, **kwargs) -> str:
        return self._run(**kwargs)


def build_repo_read_tool(settings, client: ReadOnlyRepoClient | None = None):
    """Build a CrewAI-compatible ``repo_read_tool`` instance."""
    try:
        from crewai.tools import BaseTool as CrewBaseTool
    except ImportError:
        return _FallbackRepoReadTool(settings, client=client)

    class CrewRepoReadTool(CrewBaseTool):
        name: str = "repo_read_tool"
        description: str = _FallbackRepoReadTool.description
        args_schema: type[BaseModel] = RepoReadToolInput

        def _run(
            self,
            action: str,
            repo_key: str = "",
            path: str = "",
            query: str = "",
            ref: str = "",
            start_line: int | None = None,
            end_line: int | None = None,
            limit: int = 10,
        ) -> str:
            return _FallbackRepoReadTool(settings, client=client)._run(
                action=action,
                repo_key=repo_key,
                path=path,
                query=query,
                ref=ref,
                start_line=start_line,
                end_line=end_line,
                limit=limit,
            )

    return CrewRepoReadTool()
