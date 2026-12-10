"""Handoff summary: LLM JSON parsing, fallback, and message rendering."""

import json

from agent.handoff import format_handoff, summarize_for_handoff


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def generate(self, prompt, system_instruction=None):
        self.prompts.append(prompt)
        return self.reply


def test_summary_parses_json():
    reply = json.dumps({"summary": "Needs salary setup.", "context": "Platform: HO."})
    out = summarize_for_handoff("bagaimana cara setup salary?", FakeLLM(reply))
    assert out["summary"] == "Needs salary setup."
    assert out["context"] == "Platform: HO."


def test_summary_tolerates_fenced_json():
    reply = "```json\n" + json.dumps({"summary": "S", "context": "C"}) + "\n```"
    out = summarize_for_handoff("x", FakeLLM(reply))
    assert out == {"summary": "S", "context": "C"}


def test_summary_falls_back_on_garbage():
    out = summarize_for_handoff("asal pertanyaan", FakeLLM("not json"))
    assert out["summary"] == "asal pertanyaan"
    assert out["context"] == "(no further context)"


def test_summary_falls_back_when_llm_raises():
    class Broken:
        def generate(self, prompt, system_instruction=None):
            raise RuntimeError("boom")

    out = summarize_for_handoff("asal pertanyaan", Broken())
    assert out["summary"] == "asal pertanyaan"


def test_prompt_includes_history_and_kb_context():
    llm = FakeLLM(json.dumps({"summary": "S", "context": "C"}))
    summarize_for_handoff("q", llm, history="Conversation so far:\nClient: earlier",
                          kb_context="[doc — section]\ntext")
    prompt = llm.prompts[0]
    assert "Client: earlier" in prompt
    assert "[doc — section]" in prompt


def test_format_handoff_contains_summary_context_and_original():
    message = format_handoff(
        "escalation",
        {"summary": "Client needs salary setup.", "context": "Platform: HO."},
        "bagaimana cara setup salary?",
        user_id="U123",
        channel_id="C1",
        thread_ts="1234.5678",
        lang="id",
        extra_lines=["", "Task: Setup salary", "Type: question"],
    )
    assert "ESKALASI" in message
    assert "Kesimpulan:" in message
    assert "Konteks:" in message
    assert "Pesan asli:" in message
    assert "Client needs salary setup." in message
    assert "Platform: HO." in message
    assert "bagaimana cara setup salary?" in message
    assert "<@U123>" in message
    assert "1234.5678" in message
    assert "Task: Setup salary" in message
