"""Thread memory tests: per-thread history, trimming, isolation."""

from agent.memory import ThreadMemory


def test_empty_thread_has_no_context():
    memory = ThreadMemory()
    assert memory.get_history("t1") == []
    assert memory.get_context("t1") == ""


def test_turns_are_kept_in_order():
    memory = ThreadMemory()
    memory.add_turn("t1", "user", "Is the API up?")
    memory.add_turn("t1", "assistant", "Yes, all endpoints return 200.")
    memory.add_turn("t1", "user", "And the web app?")
    history = memory.get_history("t1")
    assert [t["text"] for t in history] == [
        "Is the API up?",
        "Yes, all endpoints return 200.",
        "And the web app?",
    ]
    context = memory.get_context("t1")
    assert "Client: Is the API up?" in context
    assert "Assistant: Yes, all endpoints return 200." in context


def test_history_is_trimmed_to_max_turns():
    memory = ThreadMemory(max_turns=2)
    for i in range(6):
        memory.add_turn("t1", "user", f"q{i}")
    history = memory.get_history("t1")
    assert len(history) == 4  # 2 turns = 4 messages
    assert history[0]["text"] == "q2"
    assert history[-1]["text"] == "q5"


def test_threads_are_isolated():
    memory = ThreadMemory()
    memory.add_turn("t1", "user", "about the API")
    memory.add_turn("t2", "user", "about billing")
    assert memory.get_history("t1")[0]["text"] == "about the API"
    assert memory.get_history("t2")[0]["text"] == "about billing"
    assert memory.thread_count() == 2


def test_clear_removes_a_thread():
    memory = ThreadMemory()
    memory.add_turn("t1", "user", "hello")
    memory.clear("t1")
    assert memory.get_history("t1") == []
