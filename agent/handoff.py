"""LLM-written handoff notes: a conclusion + context for the approver.

Before anything is sent to Telegram, the LLM turns the raw Slack message (plus
the thread history and any knowledge-base context we have) into two short
fields:

- ``summary``  — what the client actually needs, in one or two sentences.
- ``context``  — the background the engineer needs to act: platform, what was
  already tried, the specific symptom.

The fallback is deterministic: if the LLM fails or returns something that is
not JSON, we send the original message instead of dropping it.
"""

from __future__ import annotations

import json
import re

_LABELS = {
    "en": {"conclusion": "Conclusion", "context": "Context", "original": "Original message"},
    "id": {"conclusion": "Kesimpulan", "context": "Konteks", "original": "Pesan asli"},
}


def _prompt(text: str, history: str, kb_context: str, lang: str) -> str:
    language = "Indonesian" if lang == "id" else "English"
    prompt = (
        "You prepare a handoff note for the engineer who will handle a client's "
        "message from a Slack support channel. Reply with ONLY a JSON object:\n"
        '{"summary": "1-2 sentences: what the client needs", '
        '"context": "2-4 sentences: background the engineer needs — which '
        'platform/app, the specific symptom, what was already tried, and why '
        'the support bot could not answer"}\n\n'
        "Rules:\n"
        "- Write in " + language + ".\n"
        "- Be concrete. Use only facts from the message, the thread context, "
        "and the knowledge-base context. Never invent endpoints, files, or "
        "systems.\n"
        "- If the message is about one of the platforms (HO, Outlet dashboard, "
        "POS/salon_pos, Employee App), name it explicitly.\n"
        "- Do not add advice or proposed fixes; that is the engineer's job.\n"
    )
    if kb_context:
        prompt += f"\nKnowledge-base context (may be empty):\n{kb_context}\n"
    if history:
        prompt += f"\n{history}\n"
    prompt += f"\nClient message:\n{text}\n"
    return prompt


def _fallback(text: str, history: str) -> dict:
    return {
        "summary": (text or "").strip()[:500] or "(empty message)",
        "context": history.strip()[:500] or "(no further context)",
    }


def summarize_for_handoff(
    text: str,
    llm,
    history: str = "",
    kb_context: str = "",
    lang: str = "en",
) -> dict:
    """Ask the LLM for a handoff summary. Never raises."""
    try:
        raw = llm.generate(_prompt(text, history, kb_context, lang))
    except Exception:  # noqa: BLE001 - a failed LLM call must not lose the message
        return _fallback(text, history)

    candidate = (raw or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.S)
    if fence:
        candidate = fence.group(1)
    try:
        parsed = json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        block = re.search(r"\{.*\}", candidate, re.S)
        try:
            parsed = json.loads(block.group(0)) if block else None
        except (json.JSONDecodeError, TypeError):
            parsed = None
    if not isinstance(parsed, dict):
        return _fallback(text, history)

    summary = str(parsed.get("summary") or "").strip()
    context = str(parsed.get("context") or "").strip()
    if not summary:
        return _fallback(text, history)
    return {"summary": summary[:800], "context": (context or "(no further context)")[:1200]}


def format_handoff(
    kind: str,
    summary: dict,
    text: str,
    user_id: str,
    channel_id: str,
    thread_ts: str = "",
    lang: str = "en",
    extra_lines: list[str] | None = None,
) -> str:
    """Render the plain-text Telegram handoff message."""
    labels = _LABELS.get(lang, _LABELS["en"])
    header = {
        "escalation": {
            "en": "ESCALATION — the bot could not answer from the docs",
            "id": "ESKALASI — bot tidak menemukan jawaban di dokumen",
        },
        "task": {
            "en": "NEW TASK from the client",
            "id": "TASK BARU dari klien",
        },
    }.get(kind, {}).get(lang) or kind.upper()

    lines = [
        header,
        "",
        f"From: <@{user_id}>" if user_id and user_id != "?" else "From: client channel",
        f"Slack channel: {channel_id}",
    ]
    if thread_ts:
        lines.append(f"Thread: {thread_ts}")
    if extra_lines:
        lines.extend(extra_lines)
    lines += [
        "",
        f"{labels['conclusion']}:",
        summary.get("summary", ""),
        "",
        f"{labels['context']}:",
        summary.get("context", ""),
        "",
        f"{labels['original']}:",
        (text or "").strip(),
    ]
    return "\n".join(lines)
