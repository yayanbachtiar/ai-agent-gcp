"""Tests for Phase 2 Self-Improving Engineer Agent (scripts/self_engineer.py)."""

from __future__ import annotations

import json

import pytest

from scripts.self_engineer import (
    apply_edits,
    extract_candidate_files,
    is_allowed_edit_path,
    parse_patch_response,
    run_self_engineer,
)


class _FakeLLM:
    def __init__(self, responses: list[str], cost_per_call: float = 0.01):
        self._responses = list(responses)
        self._idx = 0
        self._cost = cost_per_call
        self.models_called: list[str] = []
        self.last_usage: dict = {}

    def generate(self, _prompt: str) -> str:
        out = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        self.last_usage = {"cost_usd": self._cost}
        return out


def test_is_allowed_edit_path_enforces_guardrails():
    assert is_allowed_edit_path("agent/intent.py") is True
    assert is_allowed_edit_path("tests/test_intent.py") is True
    assert is_allowed_edit_path("knowledge/pos/note.md") is True
    assert is_allowed_edit_path("checks.rhs.yaml") is True
    assert is_allowed_edit_path("policies.yaml") is True

    # Forbidden security/infra/approval-gate paths
    assert is_allowed_edit_path("app.py") is False
    assert is_allowed_edit_path("config.py") is False
    assert is_allowed_edit_path("agent/approvals.py") is False
    assert is_allowed_edit_path("agent/tokens.py") is False
    assert is_allowed_edit_path("agent/guardrails.py") is False
    assert is_allowed_edit_path(".github/workflows/self-engineer.yml") is False
    assert is_allowed_edit_path("cloudbuild.yaml") is False
    assert is_allowed_edit_path("scripts/self_engineer.py") is False
    assert is_allowed_edit_path("../secrets.txt") is False
    assert is_allowed_edit_path("/etc/passwd") is False


def test_extract_candidate_files_filters_existing_allowed(tmp_path):
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent" / "intent.py").write_text("# intent", encoding="utf-8")
    (tmp_path / "app.py").write_text("# app", encoding="utf-8")

    body = "Check `agent/intent.py`, `app.py`, and `agent/missing.py`."
    found = extract_candidate_files(body, str(tmp_path))
    assert found == ["agent/intent.py"]


def test_apply_edits_modifies_existing_and_creates_new_test(tmp_path):
    (tmp_path / "agent").mkdir()
    target = tmp_path / "agent" / "sample.py"
    target.write_text("def greet():\n    return 'hi'\n", encoding="utf-8")

    changed = apply_edits(
        [
            {
                "path": "agent/sample.py",
                "search": "    return 'hi'",
                "replace": "    return 'hello'",
            },
            {
                "path": "tests/test_sample.py",
                "content": "def test_ok():\n    assert True\n",
            },
        ],
        str(tmp_path),
    )
    assert changed == ["agent/sample.py", "tests/test_sample.py"]
    assert "return 'hello'" in target.read_text(encoding="utf-8")
    assert (tmp_path / "tests" / "test_sample.py").exists()


def test_apply_edits_rejects_forbidden_path(tmp_path):
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(PermissionError):
        apply_edits(
            [{"path": "app.py", "search": "x = 1", "replace": "x = 2"}],
            str(tmp_path),
        )


def test_parse_patch_response_extracts_fenced_json():
    raw = '```json\n{"summary": "fix", "edits": [{"path": "agent/x.py", "search": "a", "replace": "b"}]}\n```'
    parsed = parse_patch_response(raw)
    assert parsed["summary"] == "fix"
    assert len(parsed["edits"]) == 1


def test_run_self_engineer_retries_with_fallback_model_and_passes(tmp_path):
    (tmp_path / "agent").mkdir()
    target = tmp_path / "agent" / "calc.py"
    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    bad_patch = json.dumps({
        "summary": "wrong fix",
        "commit_message": "fix: attempt 1",
        "edits": [{"path": "agent/calc.py", "search": "return a - b", "replace": "return a * b"}],
    })
    good_patch = json.dumps({
        "summary": "fix add operator",
        "commit_message": "fix: use addition in calc.add",
        "edits": [{"path": "agent/calc.py", "search": "return a - b", "replace": "return a + b"}],
    })

    models_seen: list[str] = []
    calls = {"n": 0}

    def _factory(model_name: str):
        models_seen.append(model_name)
        resp = bad_patch if calls["n"] == 0 else good_patch
        calls["n"] += 1
        return _FakeLLM([resp], cost_per_call=0.02)

    def _runner(_root: str) -> tuple[bool, str]:
        txt = target.read_text(encoding="utf-8")
        return ("return a + b" in txt), ("1 passed" if "return a + b" in txt else "1 failed")

    def _reset(root: str) -> None:
        target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    res = run_self_engineer(
        issue_number=42,
        issue_title="Fix add bug",
        issue_body="Bug in `agent/calc.py`",
        repo_root=str(tmp_path),
        primary_model="gemini-3-flash",
        fallback_model="gemini-4-hydrogen",
        max_iters=3,
        max_cost_usd=0.30,
        llm_factory=_factory,
        test_runner=_runner,
        reset_fn=_reset,
    )
    assert res.ok is True
    assert res.iterations == 2
    assert models_seen == ["gemini-3-flash", "gemini-4-hydrogen"]
    assert res.model_used == "gemini-4-hydrogen"
    assert res.cost_usd == pytest.approx(0.04)


def test_run_self_engineer_stops_on_cost_cap(tmp_path):
    (tmp_path / "agent").mkdir()
    target = tmp_path / "agent" / "calc.py"
    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    bad_patch = json.dumps({
        "summary": "wrong",
        "edits": [{"path": "agent/calc.py", "search": "return a - b", "replace": "return a * b"}],
    })

    def _factory(_model_name: str):
        return _FakeLLM([bad_patch], cost_per_call=0.20)

    def _reset(_root: str) -> None:
        target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    res = run_self_engineer(
        issue_number=99,
        issue_title="Hard bug",
        issue_body="Bug in `agent/calc.py`",
        repo_root=str(tmp_path),
        max_iters=3,
        max_cost_usd=0.15,
        llm_factory=_factory,
        test_runner=lambda _r: (False, "failed"),
        reset_fn=_reset,
    )
    assert res.ok is False
    assert "cost cap" in res.error


def test_commit_push_and_open_draft_pr(tmp_path):
    from scripts.self_engineer import SelfEngineerResult, commit_push_and_open_draft_pr

    cmds: list[list[str]] = []

    def _fake_run(cmd, **_kwargs):
        cmds.append(cmd)
        return None

    posted: list[dict] = []

    class _FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"html_url": "https://github.com/example-org/ai-agent-gcp/pull/101"}

    def _fake_post(url, headers=None, json=None, timeout=None):
        posted.append({"url": url, "json": json})
        return _FakeResp()

    res = SelfEngineerResult(
        ok=True,
        summary="Fix parser",
        commit_message="fix: parser",
        changed_files=["agent/intent.py"],
        cost_usd=0.02,
        model_used="gemini-3-flash",
    )
    pr_url = commit_push_and_open_draft_pr(
        repo="example-org/ai-agent-gcp",
        issue_number=42,
        result=res,
        token="tok",
        repo_root=str(tmp_path),
        run_cmd=_fake_run,
        request_fn=_fake_post,
    )
    assert pr_url.endswith("/pull/101")
    assert posted[0]["json"]["draft"] is True
    assert posted[0]["json"]["head"] == "fix/issue-42"
    assert any(c[:2] == ["git", "push"] for c in cmds)


def test_trigger_self_engineer_cloudbuild():
    from agent.github_issues import trigger_self_engineer_cloudbuild

    captured: dict = {}

    class _FakeResp:
        status_code = 200

        def json(self):
            return {"metadata": {"build": {"id": "cb-123", "logUrl": "https://console.cloud.google.com/build/cb-123"}}}

    def _fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["body"] = json
        return _FakeResp()

    out = trigger_self_engineer_cloudbuild(
        42,
        "example-org/ai-agent-gcp",
        project_id="your-gcp-project",
        region="asia-southeast2",
        request_fn=_fake_post,
        token_fn=lambda: "gcp-tok",
    )
    assert out["ok"] is True
    assert out["build_id"] == "cb-123"
    assert "locations/asia-southeast2/builds" in captured["url"]
    assert captured["body"]["steps"][0]["secretEnv"] == ["GEMINI_API_KEY", "GITHUB_TOKEN"]

