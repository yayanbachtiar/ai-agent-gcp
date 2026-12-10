"""End-to-end run_agent_turn tests: KB misses, escalations, task handoffs.

A FakeLLM plus a recording notify callback prove the whole flow: client
message -> classification -> handoff (with an LLM-written summary + context)
-> reply in the channel.
"""

import json

from agent.approvals import ApprovalStore
from agent.memory import ThreadMemory
from app import run_agent_turn
from config import Settings


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, prompt, system_instruction=None):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else "ok"


class Recorder:
    """Records handoffs; the return value means 'delivered'."""

    def __init__(self, delivered=True):
        self.messages = []
        self.delivered = delivered

    def __call__(self, text):
        self.messages.append(text)
        return self.delivered


_GOOD_JSON = json.dumps({
    "title": "Add CSV export for orders",
    "type": "feature",
    "summary": "The client wants to export orders as CSV from the dashboard.",
    "scope": "Orders list page only.",
    "acceptance_criteria": ["CSV downloads with all visible columns"],
    "open_questions": ["Which columns must be included?"],
    "suggested_steps": ["Add export button"],
    "missing_info": False,
    "clarifying_question": None,
})

_HANDOFF_JSON = json.dumps({
    "summary": "The client wants a CSV export of the orders list.",
    "context": "Platform: Outlet dashboard. They need the visible columns exported.",
})

_ESCALATION_JSON = json.dumps({
    "summary": "The client asked a question the docs do not cover.",
    "context": "Platform: unknown. No runbook matched the question.",
})


def _turn_args(tmp_path):
    settings = Settings(
        audit_log_path=str(tmp_path / "audit.log"),
        docs_dir="knowledge",
    )
    store = ApprovalStore(str(tmp_path / "approvals.db"))
    memory = ThreadMemory()
    return settings, store, memory


def test_task_request_end_to_end(tmp_path, monkeypatch):
    import agent.tasks as tasks_mod

    created_issues = []

    def fake_create_issue(spec, *, settings=None, registry=None):
        created_issues.append(spec)
        return {
            "ok": True,
            "returncode": 0,
            "repo": spec["repo"],
            "issue_number": 101,
            "issue_url": f"https://github.com/{spec['repo']}/issues/101",
            "title": spec["title"],
        }

    monkeypatch.setattr(tasks_mod, "create_github_issue", fake_create_issue)
    recorder = Recorder()
    settings, store, memory = _turn_args(tmp_path)
    reply = run_agent_turn(
        "Please add CSV export for orders",
        thread_key="t1", user_id="U999", channel_id="C1",
        llm=FakeLLM([_GOOD_JSON, _HANDOFF_JSON]),
        store=store, memory=memory,
        settings=settings, notify=recorder,
    )
    assert "Logged as a GitHub Issue" in reply
    assert "Add CSV export for orders" in reply
    assert recorder.messages == []  # no longer sent to Telegram
    assert len(created_issues) == 1
    assert "The client wants a CSV export of the orders list." in created_issues[0]["body"]
    # Both turns are in thread memory.
    assert len(memory.get_history("t1")) == 2
    assert "task_created" in (tmp_path / "audit.log").read_text()


def test_task_request_end_to_end_indonesian(tmp_path, monkeypatch):
    import agent.tasks as tasks_mod

    created_issues = []

    def fake_create_issue(spec, *, settings=None, registry=None):
        created_issues.append(spec)
        return {
            "ok": True,
            "returncode": 0,
            "repo": spec["repo"],
            "issue_number": 102,
            "issue_url": f"https://github.com/{spec['repo']}/issues/102",
            "title": spec["title"],
        }

    monkeypatch.setattr(tasks_mod, "create_github_issue", fake_create_issue)
    recorder = Recorder()
    indonesian_json = json.dumps({
        "title": "Tambah export CSV untuk pesanan",
        "type": "feature",
        "summary": "Klien ingin mengekspor pesanan sebagai CSV dari dashboard.",
        "scope": "Halaman daftar pesanan saja.",
        "acceptance_criteria": ["CSV terunduh dengan semua kolom"],
        "open_questions": [],
        "suggested_steps": ["Tambah tombol export"],
        "missing_info": False,
        "clarifying_question": None,
    })
    indonesian_handoff = json.dumps({
        "summary": "Klien ingin export CSV daftar pesanan.",
        "context": "Platform: Outlet dashboard. Butuh semua kolom yang tampil.",
    })
    settings, store, memory = _turn_args(tmp_path)
    reply = run_agent_turn(
        "tolong tambahkan fitur export CSV",
        thread_key="t1", user_id="U999", channel_id="C1",
        llm=FakeLLM([indonesian_json, indonesian_handoff]), store=store, memory=memory,
        settings=settings, notify=recorder,
    )
    assert "Sudah dicatat sebagai GitHub Issue" in reply
    assert recorder.messages == []  # no longer sent to Telegram
    assert len(created_issues) == 1
    assert "Klien ingin export CSV daftar pesanan." in created_issues[0]["body"]


def test_non_task_message_does_not_send_handoff(tmp_path):
    recorder = Recorder()
    settings, store, memory = _turn_args(tmp_path)
    reply = run_agent_turn(
        "Thanks, that helped",
        thread_key="t1", user_id="U999", channel_id="C1",
        llm=FakeLLM(["You're welcome!"]), store=store, memory=memory,
        settings=settings, notify=recorder,
    )
    assert reply == "You're welcome!"
    assert recorder.messages == []


def test_vague_task_request_asks_one_question(tmp_path):
    vague = json.dumps({
        "title": "Vague request", "type": "question", "summary": "Unclear.",
        "scope": "", "acceptance_criteria": [], "open_questions": [],
        "suggested_steps": [], "missing_info": True,
        "clarifying_question": "What exactly should the report contain?",
    })
    recorder = Recorder()
    settings, store, memory = _turn_args(tmp_path)
    reply = run_agent_turn(
        "please add the thing",
        thread_key="t1", user_id="U999", channel_id="C1",
        llm=FakeLLM([vague]), store=store, memory=memory,
        settings=settings, notify=recorder,
    )
    assert reply == "What exactly should the report contain?"
    assert recorder.messages == []


def test_unknown_question_escalates_with_summary_and_context(tmp_path):
    recorder = Recorder()
    settings, store, memory = _turn_args(tmp_path)
    # A query the knowledge base genuinely has no answer for.
    reply = run_agent_turn(
        "apa itu quantum computing",
        thread_key="t1", user_id="U999", channel_id="C1",
        llm=FakeLLM([_ESCALATION_JSON]), store=store, memory=memory,
        settings=settings, notify=recorder,
    )
    assert "teruskan ke approver" in reply
    assert len(recorder.messages) == 1
    message = recorder.messages[0]
    assert "ESKALASI" in message
    assert "The client asked a question the docs do not cover." in message
    assert "Platform: unknown" in message
    assert "apa itu quantum computing" in message
    assert "escalation_created" in (tmp_path / "audit.log").read_text()


def test_unknown_question_does_not_promise_escalation_when_unsent(tmp_path):
    recorder = Recorder(delivered=False)
    settings, store, memory = _turn_args(tmp_path)
    reply = run_agent_turn(
        "apa itu quantum computing",
        thread_key="t1", user_id="U999", channel_id="C1",
        llm=FakeLLM([_ESCALATION_JSON]), store=store, memory=memory,
        settings=settings, notify=recorder,
    )
    # Honest reply: it must not claim the question was forwarded.
    assert "belum bisa meneruskannya" in reply


def test_reminder_turn_saves_reminder_and_includes_slack_context(tmp_path):
    from app import _build_slack_message_context

    recorder = Recorder()
    settings, store, memory = _turn_args(tmp_path)
    tool_call = json.dumps({
        "tool": "create_reminder",
        "args": {
            "title": "Fix Employee App issues including update profile",
            "notes": "Looping in Aria Hamzah",
            "due": "",
        },
    })
    llm = FakeLLM([
        tool_call,
        "Siap mas, sudah saya catat ya: *Fix Employee App issues including update profile*. Mau diingatkan jam berapa?",
    ])
    msg_ctx = _build_slack_message_context(
        "di mari ya mas <@UARIA> <@UBOT> please remind me to fixing employee app issuesinclude update profile",
        "UYAYAN",
        bot_user_id="UBOT",
        approver_user_id="UYAYAN",
    )
    assert "Approver / Engineer" in msg_ctx
    assert "<@UARIA>" in msg_ctx
    assert "<@UBOT>" not in msg_ctx

    reply = run_agent_turn(
        "di mari ya mas please remind me to fixing employee app issuesinclude update profile",
        thread_key="t-rem",
        user_id="UYAYAN",
        channel_id="C1",
        llm=llm,
        store=store,
        memory=memory,
        settings=settings,
        notify=recorder,
        message_context=msg_ctx,
    )
    assert "Fix Employee App issues" in reply
    assert "Slack context:" in llm.prompts[0]
    assert len(recorder.messages) == 1
    assert "Reminder dicatat" in recorder.messages[0]
    reminders_file = tmp_path / "reminders.jsonl"
    assert reminders_file.exists()
    saved = json.loads(reminders_file.read_text().strip())
    assert saved["title"] == "Fix Employee App issues including update profile"
    assert saved["status"] == "open"
    assert "reminder_created" in (tmp_path / "audit.log").read_text()


def test_native_function_calling_and_cost_audit(tmp_path):
    class FakeNativeLLM:
        def __init__(self):
            self.calls = 0
            self.last_usage = None

        def generate_with_tools(self, contents, tools, system_instruction=None):
            self.calls += 1
            if self.calls == 1:
                usage = {
                    "model": "gemini-2.5-flash",
                    "input_tokens": 800,
                    "cached_tokens": 0,
                    "output_tokens": 60,
                    "total_tokens": 860,
                    "cost_usd": 0.00039,
                    "latency_ms": 180,
                }
                self.last_usage = usage
                return {
                    "text": "",
                    "tool_calls": [
                        {
                            "name": "create_reminder",
                            "args": {
                                "title": "Fix Employee App update profile",
                                "due": "besok pagi",
                            },
                        }
                    ],
                    "usage": usage,
                    "raw_content": {"role": "model", "parts": ["call"]},
                }
            usage = {
                "model": "gemini-2.5-flash",
                "input_tokens": 950,
                "cached_tokens": 0,
                "output_tokens": 100,
                "total_tokens": 1050,
                "cost_usd": 0.000535,
                "latency_ms": 210,
            }
            self.last_usage = usage
            return {
                "text": "Siap mas, sudah saya catat ya: *Fix Employee App update profile* untuk besok pagi.",
                "tool_calls": [],
                "usage": usage,
                "raw_content": None,
            }

    recorder = Recorder()
    settings, store, memory = _turn_args(tmp_path)
    llm = FakeNativeLLM()
    reply = run_agent_turn(
        "tolong ingetin saya besok pagi fix employee app update profile",
        thread_key="t-native",
        user_id="UYAYAN",
        channel_id="C1",
        llm=llm,
        store=store,
        memory=memory,
        settings=settings,
        notify=recorder,
    )
    assert "Fix Employee App update profile" in reply
    assert llm.calls == 2
    assert len(recorder.messages) == 1

    events = [
        json.loads(line)
        for line in (tmp_path / "audit.log").read_text().splitlines()
        if line.strip()
    ]
    llm_calls = [e for e in events if e["event"] == "llm_call"]
    summaries = [e for e in events if e["event"] == "turn_cost_summary"]
    assert len(llm_calls) == 2
    assert llm_calls[0]["cost_usd"] == 0.00039
    assert llm_calls[1]["cost_usd"] == 0.000535
    assert len(summaries) == 1
    assert summaries[0]["llm_calls"] == 2
    assert summaries[0]["total_tokens"] == 1910
    assert summaries[0]["cost_usd"] == 0.000925
