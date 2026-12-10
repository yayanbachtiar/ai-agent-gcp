"""Progress tracker unit + turn-integration tests.

A recording fake stands in for Slack's chat_postMessage / chat_update, so
these tests prove the turn reports each step — and that a Slack failure
never breaks the turn — without touching the network.
"""

import json

from agent.approvals import ApprovalStore
from agent.memory import ThreadMemory
from agent.progress import ProgressTracker
from app import _deliver_reply, run_agent_turn
from config import Settings


class FakeSlack:
    """Records posts/updates; optionally fails like a Slack outage."""

    def __init__(self, fail_post=False, fail_update=False):
        self.posts: list[str] = []
        self.updates: list[tuple[str, str]] = []
        self.fail_post = fail_post
        self.fail_update = fail_update

    def post(self, text):
        if self.fail_post:
            raise RuntimeError("slack post boom")
        self.posts.append(text)
        return "123.456"

    def update(self, ts, text):
        if self.fail_update:
            raise RuntimeError("slack update boom")
        self.updates.append((ts, text))


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def generate(self, prompt, system_instruction=None):
        return self.replies.pop(0) if self.replies else "ok"


class Recorder:
    def __init__(self, delivered=True):
        self.messages = []
        self.delivered = delivered

    def __call__(self, text):
        self.messages.append(text)
        return self.delivered


def _tracker(slack=None):
    slack = slack if slack is not None else FakeSlack()
    return ProgressTracker(post=slack.post, update=slack.update), slack


def _turn_args(tmp_path):
    settings = Settings(
        audit_log_path=str(tmp_path / "audit.log"),
        docs_dir="knowledge",
    )
    store = ApprovalStore(str(tmp_path / "approvals.db"))
    memory = ThreadMemory()
    return settings, store, memory


# ---------------------------------------------------------------------------
# Tracker unit tests
# ---------------------------------------------------------------------------

def test_tracker_renders_steps_in_order():
    tracker, slack = _tracker()
    tracker.start("Checking services")
    assert slack.posts == ["⏳ Checking services"]
    tracker.step("Searching the docs")
    assert slack.updates[-1] == (
        "123.456",
        "✓ Checking services\n⏳ Searching the docs",
    )
    tracker.done()
    assert slack.updates[-1] == (
        "123.456",
        "✓ Checking services\n✓ Searching the docs",
    )
    assert tracker.posted is True
    assert tracker.steps == [
        {"label": "Checking services", "state": "done"},
        {"label": "Searching the docs", "state": "done"},
    ]


def test_tracker_fail_marks_the_active_step():
    tracker, slack = _tracker()
    tracker.start("Running healthcheck")
    tracker.fail()
    assert slack.updates[-1][1] == "✗ Running healthcheck"
    assert tracker.steps[0]["state"] == "failed"


def test_tracker_finish_replaces_the_message():
    tracker, slack = _tracker()
    tracker.start("Thinking")
    assert tracker.finish("All services are up.") is True
    assert slack.updates[-1] == ("123.456", "All services are up.")


def test_tracker_step_before_start_posts_the_message():
    tracker, slack = _tracker()
    tracker.step("Thinking")
    assert slack.posts == ["⏳ Thinking"]
    assert tracker.posted is True


def test_tracker_survives_slack_errors():
    tracker, slack = _tracker(FakeSlack(fail_post=True))
    tracker.start("Checking services")
    tracker.step("Searching the docs")
    tracker.done()
    assert tracker.posted is False
    assert tracker.finish("answer") is False  # no message to replace

    tracker2, slack2 = _tracker(FakeSlack(fail_update=True))
    tracker2.start("Checking services")
    assert tracker2.posted is True
    assert tracker2.finish("answer") is False  # update failed: caller posts fresh
    assert tracker2.steps[0]["state"] == "active"


def test_tracker_without_posters_records_but_posts_nothing():
    tracker = ProgressTracker()
    tracker.start("Checking services")
    tracker.step("Searching the docs")
    tracker.done()
    assert tracker.posted is False
    assert tracker.finish("answer") is False
    assert [s["label"] for s in tracker.steps] == [
        "Checking services",
        "Searching the docs",
    ]


# ---------------------------------------------------------------------------
# Turn integration tests
# ---------------------------------------------------------------------------

def test_healthcheck_turn_reports_its_step(tmp_path):
    tracker, slack = _tracker()
    settings, store, memory = _turn_args(tmp_path)
    reply = run_agent_turn(
        "is the api up?",
        thread_key="t1", user_id="U999", channel_id="C1",
        llm=FakeLLM(["All services are up."]),
        store=store, memory=memory, settings=settings,
        progress=tracker,
    )
    assert reply == "All services are up."
    assert slack.posts == ["⏳ Checking services"]
    assert tracker.steps == [{"label": "Checking services", "state": "done"}]
    assert tracker.finish(reply) is True


def test_unknown_question_reports_search_then_escalation(tmp_path):
    tracker, slack = _tracker()
    settings, store, memory = _turn_args(tmp_path)
    reply = run_agent_turn(
        "apa itu quantum computing",
        thread_key="t1", user_id="U999", channel_id="C1",
        llm=FakeLLM([json.dumps({
            "summary": "The client asked a question the docs do not cover.",
            "context": "Platform: unknown. No runbook matched the question.",
        })]),
        store=store, memory=memory, settings=settings,
        notify=Recorder(), progress=tracker,
    )
    assert "teruskan ke approver" in reply.lower()
    assert [s["label"] for s in tracker.steps] == [
        "Mencari di dokumen",
        "Meneruskan ke Approver",
    ]
    assert all(s["state"] == "done" for s in tracker.steps)


def test_order_lookup_turn_reports_its_step(tmp_path):
    tracker, slack = _tracker()
    settings, store, memory = _turn_args(tmp_path)
    reply = run_agent_turn(
        "where is order ORD-123?",
        thread_key="t1", user_id="U999", channel_id="C1",
        llm=FakeLLM(["The order was not found in the database."]),
        store=store, memory=memory, settings=settings,
        progress=tracker,
    )
    assert tracker.steps[0] == {"label": "Looking up the order", "state": "done"}
    assert "ORD-123" in reply or "order" in reply.lower()


def test_general_turn_reports_each_tool_call(tmp_path):
    tracker, slack = _tracker()
    settings, store, memory = _turn_args(tmp_path)
    reply = run_agent_turn(
        "please restart the api service",
        thread_key="t1", user_id="U999", channel_id="C1",
        llm=FakeLLM([
            json.dumps({"tool": "healthcheck", "args": {}}),
            "All good.",
        ]),
        store=store, memory=memory, settings=settings,
        progress=tracker,
    )
    assert reply == "All good."
    assert [s["label"] for s in tracker.steps] == [
        "Thinking",
        "Running healthcheck",
    ]
    assert all(s["state"] == "done" for s in tracker.steps)


def test_turn_without_progress_behaves_as_before(tmp_path):
    settings, store, memory = _turn_args(tmp_path)
    reply = run_agent_turn(
        "is the api up?",
        thread_key="t1", user_id="U999", channel_id="C1",
        llm=FakeLLM(["All services are up."]),
        store=store, memory=memory, settings=settings,
    )
    assert reply == "All services are up."


# ---------------------------------------------------------------------------
# Delivery helper tests
# ---------------------------------------------------------------------------

def test_deliver_reply_replaces_progress_message_when_posted():
    tracker, slack = _tracker()
    tracker.start("Thinking")
    said = []

    def say(text, thread_ts=None):
        said.append((text, thread_ts))

    _deliver_reply(tracker, "final answer", say, "t1")
    assert said == []
    assert slack.updates[-1] == ("123.456", "final answer")


def test_deliver_reply_posts_fresh_when_no_progress_message():
    tracker = ProgressTracker()  # never posts
    said = []

    def say(text, thread_ts=None):
        said.append((text, thread_ts))

    _deliver_reply(tracker, "final answer", say, "t1")
    assert said == [("final answer", "t1")]


def test_deliver_reply_posts_fresh_when_progress_update_fails():
    tracker, slack = _tracker(FakeSlack(fail_update=True))
    tracker.start("Thinking")
    said = []

    def say(text, thread_ts=None):
        said.append((text, thread_ts))

    _deliver_reply(tracker, "final answer", say, "t1")
    assert said == [("final answer", "t1")]
