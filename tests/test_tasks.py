"""Task-request intent, LLM breakdown, and the handoff flow.

The handoff transport is injected via ``notify``, so no network is touched.
"""

import json

from agent.intent import classify_intent, route_intent
from agent.tasks import (
    _parse_breakdown,
    breakdown_request,
    format_task_details,
    handle_task_request,
)
from agent.tools import ToolContext
from config import Settings


# ---------------------------------------------------------------------------
# Intent: task_request (EN + ID) — and what it must NOT steal
# ---------------------------------------------------------------------------

def test_task_requests_en():
    assert classify_intent("Please add a dark mode toggle") == "task_request"
    assert classify_intent("We need an export button for orders") == "task_request"
    assert classify_intent("Can you add SSO login?") == "task_request"
    assert classify_intent("Found a bug in the checkout page") == "task_request"
    assert classify_intent("Checkout error when paying with QRIS") == "task_request"
    assert classify_intent("Feature request: monthly sales report") == "task_request"


def test_task_requests_id():
    assert classify_intent("tolong tambahkan fitur export CSV") == "task_request"
    assert classify_intent("minta fitur laporan bulanan") == "task_request"
    assert classify_intent("Aplikasi crash saat buka pesanan") == "task_request"
    assert classify_intent("Tombol simpan rusak") == "task_request"
    assert classify_intent("Ada bug di halaman login") == "task_request"
    assert classify_intent("bisakah ditambah kolom catatan?") == "task_request"


def test_task_request_does_not_steal_other_intents():
    # Approval-tier action requests stay approval-tier.
    assert classify_intent("please restart the api service") == "action_request"
    assert classify_intent("Fix the login bug") == "action_request"
    assert classify_intent("Can you deploy to production?") == "action_request"
    # Order lookups stay order lookups.
    assert classify_intent("Where is order ORD-123?") == "order_lookup"
    assert classify_intent("Check order ORD-123 for fraud") == "order_lookup"
    # Status checks stay status checks (bare "error" is not a task).
    assert classify_intent("Is the API up?") == "status_check"
    assert classify_intent("cek log error terbaru") == "status_check"
    assert classify_intent("The site is down") == "status_check"
    # Questions, greetings, other.
    assert classify_intent("How do I cancel a booking?") == "question"
    assert classify_intent("Hi") == "greeting"
    assert classify_intent("Thanks, that helped") == "other"


def test_task_request_routing():
    route = route_intent("task_request")
    assert route["fast_path"] == "task_request"
    assert "propose_restart" not in route["tools"]
    assert "propose_deploy" not in route["tools"]


# ---------------------------------------------------------------------------
# Breakdown: JSON parsing + fallback
# ---------------------------------------------------------------------------

class FakeLLM:
    """Scripted LLM: returns the given replies in order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, prompt, system_instruction=None):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else ""


_GOOD_JSON = json.dumps({
    "title": "Add CSV export for orders",
    "type": "feature",
    "summary": "The client wants to export orders as CSV from the dashboard.",
    "scope": "Orders list page only.",
    "acceptance_criteria": ["CSV downloads with all visible columns"],
    "open_questions": ["Which columns must be included?"],
    "suggested_steps": ["Add export button", "Wire CSV download endpoint"],
    "missing_info": False,
    "clarifying_question": None,
})

_HANDOFF_JSON = json.dumps({
    "summary": "The client wants a CSV export of the orders list.",
    "context": "Platform: Outlet dashboard. They need the visible columns exported.",
})


def test_breakdown_parses_valid_json():
    bd = breakdown_request("Please add CSV export", FakeLLM([_GOOD_JSON]))
    assert bd["title"] == "Add CSV export for orders"
    assert bd["type"] == "feature"
    assert bd["acceptance_criteria"] == ["CSV downloads with all visible columns"]
    assert bd["missing_info"] is False


def test_breakdown_tolerates_fenced_json():
    bd = breakdown_request("x", FakeLLM(["```json\n" + _GOOD_JSON + "\n```"]))
    assert bd["title"] == "Add CSV export for orders"


def test_breakdown_falls_back_on_invalid_json():
    bd = breakdown_request("Please add CSV export", FakeLLM(["not json at all"]))
    assert bd["title"] == "Please add CSV export"
    assert bd["summary"] == "Please add CSV export"
    assert bd["missing_info"] is False  # fallback still produces a usable note


def test_breakdown_falls_back_when_llm_errors():
    class BrokenLLM:
        def generate(self, prompt, system_instruction=None):
            raise RuntimeError("boom")

    bd = breakdown_request("Please add CSV export", BrokenLLM())
    assert bd["title"] == "Please add CSV export"


def test_parse_breakdown_missing_info_flag():
    raw = json.dumps({
        "title": "Vague request",
        "type": "question",
        "summary": "Unclear.",
        "scope": "",
        "acceptance_criteria": [],
        "open_questions": [],
        "suggested_steps": [],
        "missing_info": True,
        "clarifying_question": "What exactly should the report contain?",
    })
    bd = _parse_breakdown(raw, "do the thing")
    assert bd["missing_info"] is True
    assert bd["clarifying_question"] == "What exactly should the report contain?"


def test_task_details_contain_breakdown():
    bd = _parse_breakdown(_GOOD_JSON, "Please add CSV export")
    details = "\n".join(format_task_details(bd))
    assert "Add CSV export for orders" in details
    assert "CSV downloads with all visible columns" in details
    assert "Which columns must be included?" in details


# ---------------------------------------------------------------------------
# handle_task_request: breakdown -> summary -> notify
# ---------------------------------------------------------------------------

class IssueRecorder:
    """Records GitHub issue payloads instead of calling GitHub API."""

    def __init__(self, *, fail_with: Exception | None = None):
        self.specs = []
        self.fail_with = fail_with

    def __call__(self, spec, *, settings=None, registry=None):
        if self.fail_with is not None:
            raise self.fail_with
        self.specs.append(spec)
        return {
            "ok": True,
            "returncode": 0,
            "repo": spec["repo"],
            "issue_number": 42,
            "issue_url": f"https://github.com/{spec['repo']}/issues/42",
            "title": spec["title"],
        }


def _settings(tmp_path, *, with_repos: bool = True):
    repos_file = tmp_path / "repos.yaml"
    if with_repos:
        repos_file.write_text(
            "repos:\n"
            "  outlet:\n"
            "    provider: github\n"
            "    repo: example-org/outlet\n"
            "    aliases: [outlet-web]\n"
            "    default_labels: [ai-agent-gcp]\n",
            encoding="utf-8",
        )
    else:
        repos_file.write_text("repos: {}\n", encoding="utf-8")
    return Settings(
        audit_log_path=str(tmp_path / "audit.log"),
        docs_dir="knowledge",
        repos_path=str(repos_file),
    )


def test_handle_task_request_posts_github_issue_with_summary_and_context(tmp_path):
    recorder = IssueRecorder()
    ctx = ToolContext(_settings(tmp_path), store=None)
    reply = handle_task_request(
        "Please add CSV export for orders in outlet",
        ctx, FakeLLM([_GOOD_JSON, _HANDOFF_JSON]),
        lang="en", user_id="U123",
        channel_id="C1", thread_ts="1234.5678",
        create_issue_fn=recorder,
    )
    assert "Logged as a GitHub Issue" in reply
    assert "example-org/outlet" in reply
    assert "#42" in reply
    assert "https://github.com/example-org/outlet/issues/42" in reply
    assert "Add CSV export for orders" in reply
    assert len(recorder.specs) == 1
    spec = recorder.specs[0]
    assert spec["repo"] == "example-org/outlet"
    assert spec["title"] == "[feature] Add CSV export for orders"
    assert "feature" in spec["labels"]
    body = spec["body"]
    # The LLM-written conclusion + context are present.
    assert "The client wants a CSV export of the orders list." in body
    assert "Platform: Outlet dashboard" in body
    # The structured breakdown is included too.
    assert "CSV downloads with all visible columns" in body
    assert "U123" in body
    assert "1234.5678" in body
    audit = (tmp_path / "audit.log").read_text()
    assert "task_created" in audit
    assert "github_issue" in audit


def test_handle_task_request_clarifies_when_vague(tmp_path):
    vague = json.dumps({
        "title": "Vague request", "type": "question", "summary": "Unclear.",
        "scope": "", "acceptance_criteria": [], "open_questions": [],
        "suggested_steps": [], "missing_info": True,
        "clarifying_question": "What exactly should the report contain?",
    })
    recorder = IssueRecorder()
    ctx = ToolContext(_settings(tmp_path), store=None)
    reply = handle_task_request(
        "do the thing", ctx, FakeLLM([vague]),
        lang="en", user_id="U123",
        create_issue_fn=recorder,
    )
    assert reply == "What exactly should the report contain?"
    assert recorder.specs == []  # no issue created for a vague request


def test_handle_task_request_without_repo_still_replies(tmp_path):
    ctx = ToolContext(_settings(tmp_path, with_repos=False), store=None)
    reply = handle_task_request(
        "Please add CSV export for orders",
        ctx, FakeLLM([_GOOD_JSON, _HANDOFF_JSON]),
        lang="en", user_id="U123",
    )
    assert "Logged as a task" in reply
    audit = (tmp_path / "audit.log").read_text()
    assert "task_created" in audit
    assert "no target repository configured" in audit


def test_handle_task_request_issue_failure_does_not_raise(tmp_path):
    recorder = IssueRecorder(fail_with=RuntimeError("github api down"))
    ctx = ToolContext(_settings(tmp_path), store=None)
    reply = handle_task_request(
        "Please add CSV export for orders",
        ctx, FakeLLM([_GOOD_JSON, _HANDOFF_JSON]),
        lang="en", user_id="U123",
        create_issue_fn=recorder,
    )
    assert "Logged as a task" in reply  # client is never left hanging
    assert "github api down" in (tmp_path / "audit.log").read_text()


def test_handle_task_request_llm_summary_falls_back(tmp_path):
    recorder = IssueRecorder()
    ctx = ToolContext(_settings(tmp_path), store=None)
    # Breakdown works, handoff summary returns junk -> fallback keeps the message.
    reply = handle_task_request(
        "Please add CSV export for orders",
        ctx, FakeLLM([_GOOD_JSON, "not json"]),
        lang="en", user_id="U123",
        create_issue_fn=recorder,
    )
    assert "Logged as a GitHub Issue" in reply
    assert len(recorder.specs) == 1
    assert "Please add CSV export for orders" in recorder.specs[0]["body"]
