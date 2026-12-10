"""Second-brain loader + turn-integration tests.

The loader is pointed at a scratch directory so tests never depend on the
real repo files; the turn test proves the soul text reaches the LLM's
system prompt, and that a turn without a second brain is unchanged.
"""

from agent.approvals import ApprovalStore
from agent.memory import ThreadMemory
from agent.second_brain import SecondBrain
from app import run_agent_turn
from config import Settings


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.system_instructions: list[str | None] = []

    def generate(self, prompt, system_instruction=None):
        self.system_instructions.append(system_instruction)
        return self.replies.pop(0) if self.replies else "ok"


def _brain(tmp_path, soul="# Soul\nMARKER-SOUL-OPSBOT"):
    (tmp_path / "soul.md").write_text(soul, encoding="utf-8")
    memory_dir = tmp_path / "memory"
    (memory_dir / "incidents").mkdir(parents=True)
    (memory_dir / "decisions.md").write_text("# Decisions\n", encoding="utf-8")
    (memory_dir / "people.md").write_text("# People\n", encoding="utf-8")
    (memory_dir / "incidents" / "README.md").write_text("# Incidents\n", encoding="utf-8")
    (memory_dir / "incidents" / "2026-11-23-mention-only.md").write_text(
        "# 2026-11-23 — mention-only\n", encoding="utf-8"
    )
    return SecondBrain(
        soul_path=str(tmp_path / "soul.md"),
        memory_dir=str(memory_dir),
    )


def _turn_args(tmp_path):
    settings = Settings(
        audit_log_path=str(tmp_path / "audit.log"),
        docs_dir="knowledge",
    )
    store = ApprovalStore(str(tmp_path / "approvals.db"))
    memory = ThreadMemory()
    return settings, store, memory


# ---------------------------------------------------------------------------
# Loader unit tests
# ---------------------------------------------------------------------------

def test_soul_loads_and_is_cached(tmp_path):
    brain = _brain(tmp_path)
    assert "MARKER-SOUL-OPSBOT" in brain.soul_text()
    # Edits after the first read do not change the cached soul — a deploy
    # (restart) picks them up.
    (tmp_path / "soul.md").write_text("# Soul\nCHANGED", encoding="utf-8")
    assert "MARKER-SOUL-OPSBOT" in brain.soul_text()


def test_missing_files_read_as_empty(tmp_path):
    brain = SecondBrain(
        soul_path=str(tmp_path / "no-soul.md"),
        memory_dir=str(tmp_path / "no-memory"),
    )
    assert brain.soul_text() == ""
    assert brain.decisions_text() == ""
    assert brain.people_text() == ""
    assert brain.incident_files() == []
    assert brain.incident_text("2026-11-23-mention-only.md") == ""


def test_memory_files_load(tmp_path):
    brain = _brain(tmp_path)
    assert brain.decisions_text().startswith("# Decisions")
    assert brain.people_text().startswith("# People")
    assert brain.incident_files() == ["2026-11-23-mention-only.md"]
    assert "mention-only" in brain.incident_text("2026-11-23-mention-only.md")


def test_incident_text_rejects_path_traversal(tmp_path):
    brain = _brain(tmp_path)
    assert brain.incident_text("../decisions.md") == ""
    assert brain.incident_text("..") == ""
    assert brain.incident_text("") == ""


def test_real_repo_files_load():
    brain = SecondBrain()
    assert "OpsBot (DevOps & SRE Assistant)" in brain.soul_text()


# ---------------------------------------------------------------------------
# Turn integration tests
# ---------------------------------------------------------------------------

def test_turn_with_second_brain_injects_soul_into_system_prompt(tmp_path):
    brain = _brain(tmp_path)
    llm = FakeLLM(["All services are up."])
    settings, store, memory = _turn_args(tmp_path)
    reply = run_agent_turn(
        "is the api up?",
        thread_key="t1", user_id="U999", channel_id="C1",
        llm=llm, store=store, memory=memory, settings=settings,
        second_brain=brain,
    )
    assert reply == "All services are up."
    assert len(llm.system_instructions) == 1
    assert "MARKER-SOUL-OPSBOT" in (llm.system_instructions[0] or "")


def test_turn_without_second_brain_is_unchanged(tmp_path):
    llm = FakeLLM(["All services are up."])
    settings, store, memory = _turn_args(tmp_path)
    reply = run_agent_turn(
        "is the api up?",
        thread_key="t1", user_id="U999", channel_id="C1",
        llm=llm, store=store, memory=memory, settings=settings,
    )
    assert reply == "All services are up."
    assert "MARKER-SOUL-OPSBOT" not in (llm.system_instructions[0] or "")


def test_turn_with_empty_soul_adds_nothing(tmp_path):
    brain = SecondBrain(
        soul_path=str(tmp_path / "no-soul.md"),
        memory_dir=str(tmp_path / "no-memory"),
    )
    llm = FakeLLM(["All services are up."])
    settings, store, memory = _turn_args(tmp_path)
    reply = run_agent_turn(
        "is the api up?",
        thread_key="t1", user_id="U999", channel_id="C1",
        llm=llm, store=store, memory=memory, settings=settings,
        second_brain=brain,
    )
    assert reply == "All services are up."
    assert llm.system_instructions[0] is not None
    assert "Soul" not in (llm.system_instructions[0] or "")
