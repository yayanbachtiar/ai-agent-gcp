"""Progressive status updates for one agent turn.

Roamies-style "shows its work": a single message is posted in the thread
when a turn starts, updated as each step finishes, and finally replaced by
the answer. Everything is best-effort — a Slack failure never breaks the
turn, and with no ``post``/``update`` callables the tracker is a silent
no-op, so existing callers keep working unchanged.
"""

from __future__ import annotations


class ProgressTracker:
    """One in-thread status message, updated step by step.

    ``post(text)`` must return the new message's ``ts`` (or None), and
    ``update(ts, text)`` must update that message. Both are optional;
    without them every method still records steps but posts nothing, and
    :meth:`finish` returns False.
    """

    def __init__(self, post=None, update=None):
        self._post = post
        self._update = update
        self._ts = None
        self._steps: list[dict] = []

    @property
    def posted(self) -> bool:
        """True once the status message exists in Slack."""
        return self._ts is not None

    @property
    def steps(self) -> list[dict]:
        """Recorded steps as ``{"label": str, "state": str}`` copies."""
        return [dict(s) for s in self._steps]

    def _render(self) -> str:
        marks = {"active": "⏳", "done": "✓", "failed": "✗"}
        return "\n".join(f"{marks[s['state']]} {s['label']}" for s in self._steps)

    def _push(self) -> None:
        if self._ts is None or self._update is None:
            return
        try:
            self._update(self._ts, self._render())
        except Exception:  # noqa: BLE001 - progress must never break the turn
            pass

    def start(self, label: str) -> None:
        """Post the status message with the first active step."""
        if self._ts is not None:
            self.step(label)
            return
        if self._steps:
            # A previous start() never reached Slack (the post failed, or
            # there is no poster): keep the recorded steps, close the
            # active one, and retry posting with the new step.
            for s in self._steps:
                if s["state"] == "active":
                    s["state"] = "done"
            self._steps.append({"label": label, "state": "active"})
        else:
            self._steps = [{"label": label, "state": "active"}]
        if self._post is None:
            return
        try:
            self._ts = self._post(self._render())
        except Exception:  # noqa: BLE001 - progress must never break the turn
            self._ts = None

    def step(self, label: str) -> None:
        """Finish the active step and start a new one.

        When no message exists yet (the turn fell through to the general
        path without a fast-path start), this posts it instead.
        """
        if self._ts is None:
            self.start(label)
            return
        for s in self._steps:
            if s["state"] == "active":
                s["state"] = "done"
        self._steps.append({"label": label, "state": "active"})
        self._push()

    def done(self) -> None:
        """Mark the active step done (no-op when nothing is active)."""
        for s in self._steps:
            if s["state"] == "active":
                s["state"] = "done"
        self._push()

    def fail(self) -> None:
        """Mark the active step failed (no-op when nothing is active)."""
        for s in self._steps:
            if s["state"] == "active":
                s["state"] = "failed"
        self._push()

    def finish(self, final_text: str) -> bool:
        """Replace the status message with the final reply.

        Returns True when the message was replaced, so the caller knows
        not to post the reply a second time.
        """
        if self._ts is None or self._update is None:
            return False
        try:
            self._update(self._ts, final_text)
        except Exception:  # noqa: BLE001 - the caller falls back to a fresh post
            return False
        return True
