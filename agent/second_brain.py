"""Second brain: soul + memory files, loaded selectively.

Layout (repo root):

- ``soul.md`` — who the assistant is (persona, voice, values). Read every turn;
  it is short and it shapes every reply.
- ``memory/decisions.md``, ``memory/people.md``, ``memory/incidents/`` —
  long-term memory. Read on demand, not every turn, to keep prompts small.
- ``memory/_raw/`` — immutable source material. The agent never writes
  here, and nothing in this module writes anywhere.

Files are plain Markdown so they are reviewable in a PR like code.
A missing file reads as empty — the agent keeps working.
"""

from __future__ import annotations

import os

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class SecondBrain:
    """Reads the soul and memory files from the repo.

    ``soul_path`` / ``memory_dir`` are injectable so tests can point at a
    scratch directory. The soul is cached after the first read — the file
    only changes by a deploy, so a restart picks up edits.
    """

    def __init__(self, soul_path: str | None = None, memory_dir: str | None = None):
        self.soul_path = soul_path or os.path.join(_REPO_ROOT, "soul.md")
        self.memory_dir = memory_dir or os.path.join(_REPO_ROOT, "memory")
        self._soul_cache: str | None = None

    def _read(self, path: str) -> str:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return fh.read().strip()
        except (OSError, UnicodeDecodeError):
            return ""

    def soul_text(self) -> str:
        """The soul file, cached. Empty when the file is missing."""
        if self._soul_cache is None:
            self._soul_cache = self._read(self.soul_path)
        return self._soul_cache

    def decisions_text(self) -> str:
        return self._read(os.path.join(self.memory_dir, "decisions.md"))

    def people_text(self) -> str:
        return self._read(os.path.join(self.memory_dir, "people.md"))

    def incident_files(self) -> list[str]:
        """Incident entry filenames (newest first), excluding the index."""
        incidents_dir = os.path.join(self.memory_dir, "incidents")
        try:
            names = sorted(os.listdir(incidents_dir), reverse=True)
        except OSError:
            return []
        return [n for n in names if n.endswith(".md") and n != "README.md"]

    def incident_text(self, filename: str) -> str:
        """One incident entry by filename. Empty when it does not exist."""
        if os.path.sep in filename or filename in {"", ".", ".."}:
            return ""
        return self._read(
            os.path.join(self.memory_dir, "incidents", filename)
        )
