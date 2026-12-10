"""Isolated Self-Improving Engineer Agent for ``ai-agent-gcp``.

Runs inside GitHub Actions on issues labeled ``approved`` and
``self-improve``. Strictly enforces path guardrails, file count limits,
iteration limits, and USD cost caps, and only produces a Draft PR after
``pytest -q`` passes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

# Ensure repo root is importable when invoked as `python scripts/self_engineer.py`.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from agent.llm import GeminiClient, estimate_cost_usd  # noqa: E402

DEFAULT_PRIMARY_MODEL = "gemini-3-flash"
DEFAULT_FALLBACK_MODEL = "gemini-4-hydrogen"
DEFAULT_MAX_ITERS = 3
DEFAULT_MAX_COST_USD = 0.30
DEFAULT_MAX_FILES = 5

ALLOWED_EDIT_PREFIXES: tuple[str, ...] = (
    "agent/",
    "tests/",
    "knowledge/",
)
ALLOWED_EXACT_FILES: frozenset[str] = frozenset({
    "checks.rhs.yaml",
    "policies.yaml",
})
FORBIDDEN_PREFIXES: tuple[str, ...] = (
    ".github/",
    "scripts/",
    "deploy/",
    "data/",
)
FORBIDDEN_EXACT_FILES: frozenset[str] = frozenset({
    "app.py",
    "server.py",
    "worker.py",
    "config.py",
    "cloudbuild.yaml",
    "Dockerfile",
    "Dockerfile.worker",
    "agent/approvals.py",
    "agent/tokens.py",
    "agent/guardrails.py",
    "agent/firestore_store.py",
})

_FILE_PATH_RE = re.compile(r"([A-Za-z0-9_./-]+\.(?:py|md|yaml|yml))")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)


def normalize_relpath(path: str) -> str:
    """Normalize a repository-relative path with forward slashes."""
    clean = (path or "").strip().replace("\\", "/")
    while clean.startswith("./"):
        clean = clean[2:]
    return clean


def is_allowed_edit_path(path: str) -> bool:
    """Return True only for paths the self-engineer is permitted to modify."""
    rel = normalize_relpath(path)
    if not rel or rel.startswith("/") or ".." in rel.split("/"):
        return False
    if rel in FORBIDDEN_EXACT_FILES:
        return False
    if any(rel.startswith(prefix) for prefix in FORBIDDEN_PREFIXES):
        return False
    if rel in ALLOWED_EXACT_FILES:
        return True
    return any(rel.startswith(prefix) for prefix in ALLOWED_EDIT_PREFIXES)


def extract_candidate_files(issue_body: str, repo_root: str) -> list[str]:
    """Extract existing allowed file paths mentioned in the issue body."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _FILE_PATH_RE.findall(issue_body or ""):
        rel = normalize_relpath(match)
        if rel in seen or not is_allowed_edit_path(rel):
            continue
        full = os.path.join(repo_root, rel)
        if os.path.isfile(full):
            seen.add(rel)
            found.append(rel)
        if len(found) >= 8:
            break
    return found


def read_context_files(paths: list[str], repo_root: str, max_chars_per_file: int = 12000) -> dict[str, str]:
    """Read allowed repository files for prompt context."""
    out: dict[str, str] = {}
    for rel in paths:
        if not is_allowed_edit_path(rel):
            continue
        full = os.path.join(repo_root, rel)
        if not os.path.isfile(full):
            continue
        try:
            with open(full, encoding="utf-8") as fh:
                text = fh.read()
        except OSError:
            continue
        if len(text) > max_chars_per_file:
            text = text[:max_chars_per_file] + "\n# ... [truncated]"
        out[rel] = text
    return out


def parse_patch_response(raw_text: str) -> dict[str, Any]:
    """Parse JSON patch plan from LLM output."""
    text = (raw_text or "").strip()
    m = _JSON_FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("LLM patch response must be a JSON object")
    edits = data.get("edits")
    if not isinstance(edits, list) or not edits:
        raise ValueError("LLM patch response must include a non-empty 'edits' list")
    return data


def apply_edits(
    edits: list[dict[str, Any]],
    repo_root: str,
    *,
    max_files: int = DEFAULT_MAX_FILES,
) -> list[str]:
    """Apply validated search/replace or new-file edits under *repo_root*.

    All edits are validated before writing any file.
    """
    staged: dict[str, str] = {}
    touched: list[str] = []

    for item in edits:
        if not isinstance(item, dict):
            raise ValueError("each edit must be an object")
        rel = normalize_relpath(str(item.get("path") or ""))
        if not is_allowed_edit_path(rel):
            raise PermissionError(f"path not allowed for self-engineer: {rel!r}")

        full = os.path.join(repo_root, rel)
        if rel not in staged:
            if len(touched) >= max_files:
                raise ValueError(f"exceeded max_files limit ({max_files})")
            touched.append(rel)
            if os.path.isfile(full):
                with open(full, encoding="utf-8") as fh:
                    staged[rel] = fh.read()
            else:
                staged[rel] = ""

        if "content" in item and item.get("search") is None:
            if os.path.isfile(full) and staged[rel] != "":
                raise ValueError(f"full-file 'content' only allowed for new files: {rel}")
            staged[rel] = str(item["content"])
            continue

        search = str(item.get("search") or "")
        replace = str(item.get("replace") or "")
        if not search:
            raise ValueError(f"empty 'search' block for {rel}")
        count = staged[rel].count(search)
        if count == 0:
            raise ValueError(f"search block not found in {rel}")
        if count > 1:
            raise ValueError(f"search block matched {count} times in {rel}; must be unique")
        staged[rel] = staged[rel].replace(search, replace, 1)

    for rel, new_text in staged.items():
        full = os.path.join(repo_root, rel)
        parent = os.path.dirname(full)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(full, "w", encoding="utf-8") as fh:
            fh.write(new_text)

    return touched


def default_test_runner(repo_root: str) -> tuple[bool, str]:
    """Run ``pytest -q`` in *repo_root* with shell=False."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=repo_root,
        shell=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, output[-4000:]


def _build_prompt(
    issue_number: int,
    issue_title: str,
    issue_body: str,
    file_contents: dict[str, str],
    last_error: str = "",
) -> str:
    files_block = []
    for rel, content in file_contents.items():
        files_block.append(f"### FILE: {rel}\n```\n{content}\n```")
    joined_files = "\n\n".join(files_block) if files_block else "_No preloaded files._"

    retry_note = ""
    if last_error:
        retry_note = (
            "\n\n## Previous Attempt Failed\n"
            f"```\n{last_error[-2500:]}\n```\n"
            "Fix the error above and return a complete corrected JSON patch."
        )

    return (
        f"You are the self-improving engineer for `ai-agent-gcp`.\n"
        f"Resolve GitHub Issue #{issue_number}: {issue_title}\n\n"
        f"## Issue Body\n{issue_body}\n\n"
        f"## Relevant Files\n{joined_files}\n"
        f"{retry_note}\n\n"
        "## Rules\n"
        "- Only edit files under `agent/`, `tests/`, `knowledge/`, `checks.rhs.yaml`, or `policies.yaml`.\n"
        "- Never touch `app.py`, `config.py`, `agent/approvals.py`, `agent/tokens.py`, `agent/guardrails.py`, or `.github/`.\n"
        "- Add or update unit tests under `tests/` to cover the fix.\n"
        "- Return ONLY valid JSON with keys:\n"
        '  {"summary": "...", "commit_message": "fix: ...", '
        '"edits": [{"path": "agent/...", "search": "exact existing snippet", "replace": "new snippet"}]}\n'
        "- For a brand-new test file, you may use `{\"path\": \"tests/test_...py\", \"content\": \"...\"}`.\n"
    )


@dataclass
class SelfEngineerResult:
    ok: bool
    summary: str = ""
    commit_message: str = ""
    changed_files: list[str] = field(default_factory=list)
    iterations: int = 0
    cost_usd: float = 0.0
    model_used: str = ""
    test_output: str = ""
    error: str = ""


def run_self_engineer(
    *,
    issue_number: int,
    issue_title: str,
    issue_body: str,
    repo_root: str = _REPO_ROOT,
    primary_model: str = DEFAULT_PRIMARY_MODEL,
    fallback_model: str = DEFAULT_FALLBACK_MODEL,
    max_iters: int = DEFAULT_MAX_ITERS,
    max_cost_usd: float = DEFAULT_MAX_COST_USD,
    max_files: int = DEFAULT_MAX_FILES,
    llm_factory: Callable[[str], Any] | None = None,
    test_runner: Callable[[str], tuple[bool, str]] = default_test_runner,
    reset_fn: Callable[[str], None] | None = None,
) -> SelfEngineerResult:
    """Iteratively generate a guarded patch and verify it with ``pytest -q``."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if llm_factory is None:
        if not api_key:
            return SelfEngineerResult(ok=False, error="GEMINI_API_KEY is not set")
        llm_factory = lambda model_name: GeminiClient(api_key, model=model_name)

    def _reset(root: str) -> None:
        if reset_fn is not None:
            reset_fn(root)
            return
        subprocess.run(["git", "checkout", "--", "."], cwd=root, check=False, capture_output=True)
        subprocess.run(["git", "clean", "-fd", "tests/", "agent/", "knowledge/"], cwd=root, check=False, capture_output=True)

    candidate_paths = extract_candidate_files(issue_body, repo_root)
    total_cost = 0.0
    last_error = ""
    last_test_output = ""
    model_used = primary_model

    for idx in range(1, max(1, max_iters) + 1):
        if total_cost >= max_cost_usd:
            _reset(repo_root)
            return SelfEngineerResult(
                ok=False,
                iterations=idx - 1,
                cost_usd=round(total_cost, 6),
                model_used=model_used,
                error=f"cost cap reached (${total_cost:.4f} >= ${max_cost_usd:.4f})",
            )

        active_model = primary_model if idx == 1 else (fallback_model or primary_model)
        model_used = active_model
        file_contents = read_context_files(candidate_paths, repo_root)
        prompt = _build_prompt(issue_number, issue_title, issue_body, file_contents, last_error)

        client = llm_factory(active_model)
        raw_reply = client.generate(prompt)
        usage = getattr(client, "last_usage", None) or {}
        if usage:
            if "cost_usd" in usage:
                total_cost += float(usage["cost_usd"] or 0.0)
            else:
                est = estimate_cost_usd(
                    active_model,
                    int(usage.get("input_tokens", 0)),
                    int(usage.get("output_tokens", 0)),
                    int(usage.get("cached_tokens", 0)),
                )
                total_cost += float(est["cost_usd"])

        _reset(repo_root)
        try:
            plan = parse_patch_response(raw_reply)
            changed = apply_edits(plan["edits"], repo_root, max_files=max_files)
        except Exception as exc:  # noqa: BLE001
            _reset(repo_root)
            last_error = f"Patch error: {exc}"
            continue

        passed, test_out = test_runner(repo_root)
        last_test_output = test_out
        if passed:
            return SelfEngineerResult(
                ok=True,
                summary=str(plan.get("summary") or f"Fix issue #{issue_number}").strip(),
                commit_message=str(plan.get("commit_message") or f"fix: resolve issue #{issue_number}").strip(),
                changed_files=changed,
                iterations=idx,
                cost_usd=round(total_cost, 6),
                model_used=active_model,
                test_output=test_out,
            )
        last_error = f"pytest failed:\n{test_out}"

    _reset(repo_root)
    return SelfEngineerResult(
        ok=False,
        iterations=max(1, max_iters),
        cost_usd=round(total_cost, 6),
        model_used=model_used,
        test_output=last_test_output,
        error=last_error or "failed to produce passing patch",
    )


def _github_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _load_github_issue(repo: str, issue_number: int, token: str) -> dict[str, Any]:
    import requests

    resp = requests.get(
        f"https://api.github.com/repos/{repo}/issues/{issue_number}",
        headers=_github_headers(token),
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()


def comment_on_issue(
    repo: str,
    issue_number: int,
    body: str,
    token: str,
    *,
    request_fn=None,
) -> dict[str, Any]:
    """Post a status comment on a GitHub issue."""
    import requests

    post = request_fn or requests.post
    resp = post(
        f"https://api.github.com/repos/{repo}/issues/{issue_number}/comments",
        headers=_github_headers(token),
        json={"body": body},
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json() if hasattr(resp, "json") else {}


def commit_push_and_open_draft_pr(
    *,
    repo: str,
    issue_number: int,
    result: SelfEngineerResult,
    token: str,
    repo_root: str = _REPO_ROOT,
    base_branch: str = "main",
    run_cmd=subprocess.run,
    request_fn=None,
) -> str:
    """Commit staged changes to ``fix/issue-<N>``, push, and open a Draft PR."""
    import requests

    branch = f"fix/issue-{issue_number}"
    run_cmd(["git", "config", "user.name", "ai-agent-gcp[bot]"], cwd=repo_root, check=True)
    run_cmd(["git", "config", "user.email", "ai-agent-gcp[bot]@users.noreply.github.com"], cwd=repo_root, check=True)
    run_cmd(["git", "checkout", "-B", branch], cwd=repo_root, check=True)
    run_cmd(["git", "add", "-A"], cwd=repo_root, check=True)
    commit_msg = result.commit_message or f"fix: resolve issue #{issue_number}"
    run_cmd(["git", "commit", "-m", commit_msg], cwd=repo_root, check=True)

    remote_url = f"https://x-access-token:{token}@github.com/{repo}.git"
    run_cmd(["git", "push", remote_url, f"HEAD:{branch}", "--force-with-lease"], cwd=repo_root, check=True)

    pr_body = (
        f"Automated Draft PR by `ai-agent-gcp` Self-Engineer.\n\n"
        f"Closes #{issue_number}\n\n"
        f"- **Summary:** {result.summary}\n"
        f"- **Model:** `{result.model_used}`\n"
        f"- **Estimated Cost:** `${result.cost_usd:.4f}`\n"
        f"- **Changed Files:** `{', '.join(result.changed_files)}`\n"
        f"- **Verification:** `pytest -q` passed"
    )
    post = request_fn or requests.post
    resp = post(
        f"https://api.github.com/repos/{repo}/pulls",
        headers=_github_headers(token),
        json={
            "title": f"fix: resolve #{issue_number}",
            "head": branch,
            "base": base_branch,
            "body": pr_body,
            "draft": True,
        },
        timeout=20,
    )
    resp.raise_for_status()
    pr_data = resp.json() if hasattr(resp, "json") else {}
    return str(pr_data.get("html_url") or "")


def _write_github_output(outputs: dict[str, str]) -> None:
    out_path = os.environ.get("GITHUB_OUTPUT", "").strip()
    if not out_path:
        return
    with open(out_path, "a", encoding="utf-8") as fh:
        for k, v in outputs.items():
            clean = str(v).replace("\n", " ").strip()
            fh.write(f"{k}={clean}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run guarded self-engineer for a GitHub issue.")
    parser.add_argument("--issue", type=int, required=True, help="GitHub issue number")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--model", default=os.environ.get("SELF_ENGINEER_MODEL", DEFAULT_PRIMARY_MODEL))
    parser.add_argument("--fallback-model", default=os.environ.get("SELF_ENGINEER_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL))
    parser.add_argument("--max-iters", type=int, default=DEFAULT_MAX_ITERS)
    parser.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD)
    parser.add_argument("--create-pr", action="store_true", help="Commit, push branch, and open a Draft PR via GitHub API")
    parser.add_argument("--comment-on-fail", action="store_true", help="Comment failure details on the GitHub issue")
    args = parser.parse_args(argv)

    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not args.repo or not token:
        print("GITHUB_REPOSITORY and GITHUB_TOKEN are required", file=sys.stderr)
        return 1

    issue = _load_github_issue(args.repo, args.issue, token)
    res = run_self_engineer(
        issue_number=args.issue,
        issue_title=str(issue.get("title") or ""),
        issue_body=str(issue.get("body") or ""),
        primary_model=args.model,
        fallback_model=args.fallback_model,
        max_iters=args.max_iters,
        max_cost_usd=args.max_cost_usd,
    )
    pr_url = ""
    if res.ok and args.create_pr:
        pr_url = commit_push_and_open_draft_pr(
            repo=args.repo,
            issue_number=args.issue,
            result=res,
            token=token,
        )
        if pr_url:
            comment_on_issue(
                args.repo,
                args.issue,
                f"Draft PR opened by Self-Engineer: {pr_url} (model `{res.model_used}`, cost `${res.cost_usd:.4f}`).",
                token,
            )
    elif not res.ok and args.comment_on_fail:
        comment_on_issue(
            args.repo,
            args.issue,
            f"Self-Engineer could not produce a passing patch automatically (cost `${res.cost_usd:.4f}`): {res.error[:400]}",
            token,
        )

    _write_github_output({
        "ok": "true" if res.ok else "false",
        "summary": res.summary,
        "commit_message": res.commit_message,
        "changed_files": ",".join(res.changed_files),
        "cost_usd": f"{res.cost_usd:.4f}",
        "model_used": res.model_used,
        "pr_url": pr_url,
        "error": res.error[:500],
    })
    print(json.dumps({**res.__dict__, "pr_url": pr_url}, ensure_ascii=False, indent=2))
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
