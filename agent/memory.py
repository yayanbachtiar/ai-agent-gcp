"""Short-term thread memory: the last N turns per Slack thread.

In-memory only (Phase 1). A restart clears it — that is acceptable for a
support triage bot, and it keeps the behaviour deterministic and testable.
The key is the Slack thread id (``thread_ts``), falling back to the message
``ts`` for top-level messages.
"""

from __future__ import annotations

from collections import deque


class ThreadMemory:
    """Per-thread conversation history, capped at ``max_turns`` turns."""

    def __init__(self, max_turns: int = 6, max_context_chars: int = 3200):
        self.max_turns = max_turns
        self.max_context_chars = max_context_chars
        self._threads: dict[str, deque] = {}
        self._summaries: dict[str, str] = {}

    def add_turn(self, thread_id: str, role: str, text: str) -> None:
        """Append one turn (role is 'user' or 'assistant')."""
        history = self._threads.setdefault(thread_id, deque(maxlen=self.max_turns * 2))
        if len(history) == history.maxlen:
            evicted = history[0]
            self._append_summary(thread_id, evicted)
        history.append({"role": role, "text": text})

    def _append_summary(self, thread_id: str, turn: dict) -> None:
        speaker = "Client" if turn.get("role") == "user" else "Assistant"
        snippet = " ".join(str(turn.get("text") or "").split())[:140]
        if not snippet:
            return
        prev = self._summaries.get(thread_id, "")
        line = f"- {speaker}: {snippet}"
        combined = f"{prev}\n{line}".strip() if prev else line
        # Keep rolling summary compact (max ~800 chars, dropping oldest lines).
        if len(combined) > 800:
            lines = combined.splitlines()
            while len("\n".join(lines)) > 800 and len(lines) > 1:
                lines.pop(0)
            combined = "\n".join(lines)
        self._summaries[thread_id] = combined

    def get_history(self, thread_id: str) -> list[dict]:
        """Ordered turns for a thread (empty list when unknown)."""
        return list(self._threads.get(thread_id, []))

    def get_context(self, thread_id: str) -> str:
        """History formatted for the LLM prompt (empty string when none)."""
        history = self.get_history(thread_id)
        summary = self._summaries.get(thread_id, "")
        if not history and not summary:
            return ""
        lines: list[str] = []
        if summary:
            lines.append("Earlier thread summary:")
            lines.append(summary)
        if history:
            lines.append("Conversation so far in this thread:")
            for turn in history:
                speaker = "Client" if turn["role"] == "user" else "Assistant"
                lines.append(f"{speaker}: {turn['text']}")
        formatted = "\n".join(lines)
        if self.max_context_chars > 0 and len(formatted) > self.max_context_chars:
            # Preserve the most recent turns by clipping from the top.
            formatted = "... [earlier turns truncated]\n" + formatted[-(self.max_context_chars - 32):]
        return formatted

    def clear(self, thread_id: str) -> None:
        self._threads.pop(thread_id, None)
        self._summaries.pop(thread_id, None)

    def thread_count(self) -> int:
        return len(self._threads)
