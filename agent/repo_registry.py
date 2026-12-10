"""Multi-org repository registry for read-only RCA inspection and approved GitHub Issues.

Loads repository metadata from ``repos.yaml`` (no secrets in YAML — tokens are
resolved from environment variable names per org/account) with backward-compatible
fallback to legacy ``GIT_REPO`` / ``GIT_TOKEN`` settings.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml


def _norm(value: str) -> str:
    return (value or "").strip().lower().replace("_", "-")


@dataclass(frozen=True)
class RepoConfig:
    """Configuration for a single Git repository (across any GitHub org/account)."""

    key: str
    repo: str
    provider: str = "github"
    default_branch: str = "main"
    aliases: tuple[str, ...] = field(default_factory=tuple)
    read_token_env: str = ""
    issue_token_env: str = ""
    api_base_url: str = ""
    local_path_hint: str = ""
    test_command: str = ""
    default_labels: tuple[str, ...] = ("devops-agent", "approved")

    def resolve_read_token(self, fallback: str = "") -> str:
        """Resolve read-only API token from env vars, falling back to *fallback*."""
        if self.read_token_env:
            val = os.environ.get(self.read_token_env, "").strip()
            if val:
                return val
        if self.issue_token_env:
            val = os.environ.get(self.issue_token_env, "").strip()
            if val:
                return val
        return (fallback or "").strip()

    def resolve_issue_token(self, fallback: str = "") -> str:
        """Resolve issue-write API token from env vars, falling back to *fallback*."""
        if self.issue_token_env:
            val = os.environ.get(self.issue_token_env, "").strip()
            if val:
                return val
        return (fallback or "").strip()


class RepoRegistry:
    """Lookup table mapping service hints/aliases to :class:`RepoConfig`."""

    def __init__(
        self,
        repos: dict[str, RepoConfig] | None = None,
        *,
        fallback_repo: RepoConfig | None = None,
    ):
        self._repos: dict[str, RepoConfig] = dict(repos or {})
        self._fallback = fallback_repo
        self._lookup: dict[str, RepoConfig] = {}
        for cfg in self._repos.values():
            self._lookup[_norm(cfg.key)] = cfg
            self._lookup[_norm(cfg.repo)] = cfg
            if "/" in cfg.repo:
                self._lookup[_norm(cfg.repo.split("/", 1)[1])] = cfg
            for alias in cfg.aliases:
                clean = _norm(alias)
                if clean and clean not in self._lookup:
                    self._lookup[clean] = cfg

    @classmethod
    def from_settings(cls, settings=None, path: str | None = None) -> RepoRegistry:
        """Load registry from ``repos.yaml`` (when present) + legacy single-repo fallback."""
        repos_path = path or (getattr(settings, "repos_path", "") if settings else "") or "repos.yaml"
        loaded: dict[str, RepoConfig] = {}

        if repos_path and os.path.exists(repos_path):
            with open(repos_path, encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
            if not isinstance(raw, dict):
                raise ValueError(f"invalid repos registry YAML in {repos_path}")
            entries = raw.get("repos") or {}
            if not isinstance(entries, dict):
                raise ValueError(f"'repos' must be a mapping in {repos_path}")
            for key, spec in entries.items():
                if not isinstance(spec, dict):
                    continue
                repo_slug = str(spec.get("repo") or "").strip().strip("/")
                if not repo_slug:
                    continue
                aliases = tuple(
                    str(a).strip() for a in (spec.get("aliases") or []) if str(a).strip()
                )
                labels = tuple(
                    str(lbl).strip()
                    for lbl in (spec.get("default_labels") or ["devops-agent", "approved"])
                    if str(lbl).strip()
                )
                loaded[str(key).strip()] = RepoConfig(
                    key=str(key).strip(),
                    repo=repo_slug,
                    provider=str(spec.get("provider") or "github").strip().lower(),
                    default_branch=str(spec.get("default_branch") or "main").strip() or "main",
                    aliases=aliases,
                    read_token_env=str(spec.get("read_token_env") or "").strip(),
                    issue_token_env=str(spec.get("issue_token_env") or "").strip(),
                    api_base_url=str(spec.get("api_base_url") or "").strip(),
                    local_path_hint=str(spec.get("local_path_hint") or "").strip(),
                    test_command=str(spec.get("test_command") or "").strip(),
                    default_labels=labels,
                )

        fallback_repo = None
        if settings is not None:
            legacy_repo = str(getattr(settings, "git_repo", "") or "").strip().strip("/")
            if legacy_repo:
                fallback_repo = RepoConfig(
                    key="default",
                    repo=legacy_repo,
                    provider=str(getattr(settings, "git_provider", "github") or "github").strip().lower(),
                    default_branch=str(getattr(settings, "git_base_branch", "main") or "main").strip() or "main",
                    api_base_url=str(getattr(settings, "git_api_base_url", "") or "").strip(),
                )

        return cls(loaded, fallback_repo=fallback_repo)

    def list_keys(self) -> list[str]:
        return sorted(self._repos.keys())

    def all_repos(self) -> list[RepoConfig]:
        return [self._repos[k] for k in self.list_keys()]

    def resolve(self, hint: str | None = None) -> RepoConfig | None:
        """Resolve a repo by key, alias, or ``owner/repo``. Returns fallback if *hint* is empty."""
        clean = _norm(hint or "")
        if not clean or clean in ("none", "none specified", "unknown"):
            return self._fallback
        if clean in self._lookup:
            return self._lookup[clean]
        # Substring fallback for hints like "go-outlet-prod" or "backend-ho service"
        for token, cfg in self._lookup.items():
            if len(token) >= 3 and (token in clean or clean in token):
                return cfg
        return self._fallback

    def describe_for_prompt(self) -> str:
        """Compact summary of registered repos for LLM prompts."""
        if not self._repos:
            if self._fallback is not None:
                return f"- default: {self._fallback.repo}"
            return "(no repositories configured)"
        lines = []
        for cfg in self.all_repos():
            alias_str = f" (aliases: {', '.join(cfg.aliases)})" if cfg.aliases else ""
            lines.append(f"- `{cfg.key}` -> `{cfg.repo}`{alias_str}")
        return "\n".join(lines)
