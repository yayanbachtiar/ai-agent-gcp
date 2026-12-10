"""Tests for multi-org repository registry and multi-repo repo_read_tool."""

from __future__ import annotations

import base64
import json

from agent.crew.tools.repo_read_tool import run_repo_read_action
from agent.repo_registry import RepoRegistry
from config import Settings


def test_default_repos_yaml_loads_multi_org_repos():
    settings = Settings(repos_path="repos.yaml")
    reg = RepoRegistry.from_settings(settings)

    assert "backend-api" in reg.list_keys()
    assert "web-app" in reg.list_keys()

    api = reg.resolve("api")
    assert api is not None
    assert api.repo == "your-org/backend-api"
    assert api.read_token_env == "GITHUB_READ_TOKEN"
    assert api.issue_token_env == "GITHUB_ISSUE_TOKEN"

    web = reg.resolve("frontend")
    assert web is not None
    assert web.repo == "your-org/web-app"


def test_repo_registry_falls_back_to_legacy_git_repo(tmp_path):
    settings = Settings(
        repos_path=str(tmp_path / "missing.yaml"),
        git_provider="github",
        git_repo="legacy-org/legacy-repo",
        git_base_branch="develop",
    )
    reg = RepoRegistry.from_settings(settings)
    resolved = reg.resolve("unknown-service")
    assert resolved is not None
    assert resolved.repo == "legacy-org/legacy-repo"
    assert resolved.default_branch == "develop"


def test_repo_token_resolution_per_org(monkeypatch):
    monkeypatch.setenv("GITHUB_READ_TOKEN", "tok-read-1")
    monkeypatch.setenv("GITHUB_ISSUE_TOKEN", "tok-issue-1")

    reg = RepoRegistry.from_settings(Settings(repos_path="repos.yaml"))
    api = reg.resolve("backend-api")

    assert api is not None
    assert api.resolve_read_token("fallback") == "tok-read-1"
    assert api.resolve_issue_token("fallback") == "tok-issue-1"

    # Falls back to issue_token_env when read_token_env is unset.
    monkeypatch.delenv("GITHUB_READ_TOKEN", raising=False)
    assert api.resolve_read_token("fallback") == "tok-issue-1"


def test_repo_read_tool_uses_repo_key_from_registry(monkeypatch):
    monkeypatch.setenv("GITHUB_READ_TOKEN", "tok-read-123")
    captured: dict = {}

    class FakeResp:
        status_code = 200
        text = ""

        def json(self):
            return {
                "content": base64.b64encode(b"line1\nline2\nline3\n").decode("ascii")
            }

    def fake_request(method, url, headers=None, params=None, timeout=15):
        captured["method"] = method
        captured["url"] = url
        captured["headers"] = headers
        captured["params"] = params
        return FakeResp()

    monkeypatch.setattr("requests.request", fake_request)

    raw = run_repo_read_action(
        action="read_file",
        repo_key="web-app",
        path="src/main.ts",
        start_line=1,
        end_line=2,
        settings=Settings(repos_path="repos.yaml"),
    )
    data = json.loads(raw)
    assert data["ok"] is True
    assert data["repo"] == "your-org/web-app"
    assert "repos/your-org/web-app/contents/src/main.ts" in captured["url"]
    assert captured["headers"]["Authorization"] == "Bearer tok-read-123"
    assert "1: line1" in data["content"]
