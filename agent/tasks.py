"""Break down client requests into tasks and post them as GitHub repository issues.

Flow: the client posts a request in the channel →
the LLM breaks it down into a structured task (title, type, target_repo, summary,
scope, acceptance criteria, open questions, suggested steps) → the LLM writes a
handoff summary + context → a GitHub Issue is created in the target repository
via :func:`agent.github_issues.create_github_issue` → the client gets a
confirmation with the issue link in the channel.

If the request is too vague to break down, no issue is created: the agent asks
ONE clarifying question in the channel instead.
"""

from __future__ import annotations

import json
import re

from . import audit as audit_mod
from .github_issues import create_github_issue
from .handoff import summarize_for_handoff
from .intent import extract_service_hint
from .repo_registry import RepoRegistry
from .tools import answer_from_docs

_BREAKDOWN_KEYS = (
    "title",
    "type",
    "target_repo",
    "summary",
    "scope",
    "acceptance_criteria",
    "open_questions",
    "suggested_steps",
    "missing_info",
    "clarifying_question",
)


def _breakdown_prompt(
    text: str,
    kb_context: str,
    history: str,
    lang: str,
    repo_choices: str = "",
) -> str:
    language = "Indonesian" if lang == "id" else "English"
    prompt = (
        "You break down a client's request into a structured task for the "
        "engineer who will implement it. Reply with ONLY a JSON object, no "
        "markdown fences, no extra text, with exactly these keys:\n"
        '{"title": "short task title", '
        '"type": "bug" | "feature" | "improvement" | "question", '
        '"target_repo": "repo key from the list below, or empty string if unsure", '
        '"summary": "2-3 sentences: what is wanted and why", '
        '"scope": "what is in scope, in one or two sentences", '
        '"acceptance_criteria": ["checkable outcome 1", "..."], '
        '"open_questions": ["anything unclear that the engineer must ask"], '
        '"suggested_steps": ["concrete step 1", "..."], '
        '"missing_info": true or false, '
        '"clarifying_question": "one question to ask the client, or null"}\n\n'
        "Rules:\n"
        "- Write everything in " + language + ".\n"
        "- Base suggested_steps on the knowledge-base context when it is "
        "relevant; never invent architecture or endpoints that are not in "
        "the context.\n"
        "- Set missing_info=true and give a clarifying_question ONLY when "
        "the request has no clear ask (too vague to act on). A request "
        "with a clear ask gets missing_info=false even if some details "
        "are open — put those in open_questions instead.\n"
    )
    if repo_choices:
        prompt += f"\nAvailable target repositories:\n{repo_choices}\n"
    if kb_context:
        prompt += f"\nKnowledge-base context (may be empty):\n{kb_context}\n"
    if history:
        prompt += f"\n{history}\n"
    prompt += f"\nClient request:\n{text}\n"
    return prompt


def _fallback_breakdown(text: str) -> dict:
    """Plain-text fallback when the LLM does not return valid JSON.

    Still produces a usable note (title + full request as summary) so a
    parsing failure never loses the client's request.
    """
    first_line = (text or "").strip().splitlines()[0] if (text or "").strip() else "Client request"
    return {
        "title": first_line[:100],
        "type": "feature",
        "target_repo": "",
        "summary": (text or "").strip(),
        "scope": "",
        "acceptance_criteria": [],
        "open_questions": ["Requirements need clarification — confirm details with the client."],
        "suggested_steps": [],
        "missing_info": False,
        "clarifying_question": None,
    }


def _parse_breakdown(raw: str, original_text: str) -> dict:
    """Parse the LLM's breakdown JSON, with a plain-text fallback."""
    text = (raw or "").strip()
    # Tolerate ```json fences.
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fence.group(1) if fence else text
    parsed = None
    try:
        parsed = json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        # Try the first {...} block inside a longer reply.
        block = re.search(r"\{.*\}", candidate, re.S)
        if block:
            try:
                parsed = json.loads(block.group(0))
            except (json.JSONDecodeError, TypeError):
                parsed = None
    if not isinstance(parsed, dict) or "title" not in parsed:
        return _fallback_breakdown(original_text)
    breakdown = {key: parsed.get(key) for key in _BREAKDOWN_KEYS}
    breakdown["title"] = str(breakdown["title"] or "Client request")[:120]
    breakdown["type"] = breakdown["type"] if breakdown["type"] in ("bug", "feature", "improvement", "question") else "feature"
    breakdown["target_repo"] = str(breakdown.get("target_repo") or "").strip()
    breakdown["summary"] = str(breakdown["summary"] or original_text)
    breakdown["scope"] = str(breakdown["scope"] or "")
    for key in ("acceptance_criteria", "open_questions", "suggested_steps"):
        value = breakdown[key]
        breakdown[key] = [str(item) for item in value] if isinstance(value, list) else []
    breakdown["missing_info"] = bool(breakdown["missing_info"])
    question = breakdown["clarifying_question"]
    breakdown["clarifying_question"] = str(question).strip() if question else None
    return breakdown


def breakdown_request(
    text: str,
    llm,
    kb_context: str = "",
    history: str = "",
    lang: str = "en",
    repo_choices: str = "",
) -> dict:
    """Ask the LLM for a structured breakdown of a client request."""
    prompt = _breakdown_prompt(text, kb_context, history, lang, repo_choices=repo_choices)
    try:
        raw = llm.generate(prompt)
    except Exception:  # noqa: BLE001 - a failed LLM call falls back to raw text
        return _fallback_breakdown(text)
    return _parse_breakdown(raw, text)


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items) if items else "- (none yet)"


def format_task_details(breakdown: dict) -> list[str]:
    """Task-specific lines appended to the Telegram handoff."""
    return [
        "",
        f"Task: {breakdown.get('title', 'Client request')}",
        f"Type: {breakdown.get('type', 'feature')}",
        "",
        "Scope:",
        breakdown.get("scope") or "(not specified)",
        "",
        "Acceptance criteria:",
        _bullets(breakdown.get("acceptance_criteria") or []),
        "",
        "Open questions:",
        _bullets(breakdown.get("open_questions") or []),
        "",
        "Suggested steps:",
        _bullets(breakdown.get("suggested_steps") or []),
    ]


_LOGGED_ISSUE_REPLY = {
    "en": "Logged as a GitHub Issue in `{repo}` (#{issue_number}): {issue_url}\n• {title}\n{summary}",
    "id": "Sudah dicatat sebagai GitHub Issue di `{repo}` (#{issue_number}): {issue_url}\n• {title}\n{summary}",
}

_LOGGED_FALLBACK_REPLY = {
    "en": "Logged as a task (could not post GitHub Issue: {error}).\n• {title}\n{summary}",
    "id": "Sudah dicatat sebagai task (gagal membuat GitHub Issue: {error}).\n• {title}\n{summary}",
}

_VAGUE_FALLBACK_QUESTION = {
    "en": "Could you share a bit more detail — what should happen, and where?",
    "id": "Boleh dijelaskan sedikit lebih detail — apa yang seharusnya terjadi, dan di bagian mana?",
}


def _resolve_target_repo(reg: RepoRegistry, target_hint: str, text: str):
    """Resolve the target repository from LLM hint, service hint, or text."""
    if target_hint:
        cfg = reg.resolve(target_hint)
        if cfg is not None:
            return cfg
    svc = extract_service_hint(text)
    if svc:
        cfg = reg.resolve(svc)
        if cfg is not None:
            return cfg
    lower_text = (text or "").lower()
    for cfg in reg.all_repos():
        tokens = [cfg.key, *cfg.aliases]
        if any(tok and tok.lower() in lower_text for tok in tokens):
            return cfg
    return reg.resolve("") or (reg.all_repos()[0] if reg.all_repos() else None)


def _format_issue_body(
    breakdown: dict,
    handoff: dict,
    raw_text: str,
    *,
    user_id: str,
    channel_id: str,
    thread_ts: str,
) -> str:
    """Format a structured Markdown GitHub Issue body for a client task request."""
    ac_items = breakdown.get("acceptance_criteria") or []
    ac_lines = "\n".join(f"- [ ] {item}" for item in ac_items) if ac_items else "- [ ] (to be confirmed)"
    oq_lines = _bullets(breakdown.get("open_questions") or [])
    step_lines = _bullets(breakdown.get("suggested_steps") or [])

    parts = [
        f"## Summary\n{breakdown.get('summary') or raw_text}",
    ]
    conclusion = str(handoff.get("summary") or handoff.get("conclusion") or "").strip()
    context = str(handoff.get("context") or "").strip()
    if conclusion or context:
        parts.append(
            "## Handoff Context\n"
            + (f"- **Conclusion:** {conclusion}\n" if conclusion else "")
            + (f"- **Context:** {context}" if context else "")
        )
    parts.extend([
        f"## Scope\n{breakdown.get('scope') or '(not specified)'}",
        f"## Acceptance Criteria\n{ac_lines}",
        f"## Open Questions\n{oq_lines}",
        f"## Suggested Steps\n{step_lines}",
        "## Original Request\n" + (raw_text or "").strip(),
        (
            "## Metadata\n"
            f"- **Type:** `{breakdown.get('type', 'feature')}`\n"
            f"- **Requested by:** `{user_id}`\n"
            f"- **Channel:** `{channel_id}`\n"
            + (f"- **Thread:** `{thread_ts}`\n" if thread_ts else "")
        ),
    ])
    return "\n\n".join(parts).strip()


def handle_task_request(
    text: str,
    ctx,
    llm,
    history: str = "",
    lang: str = "en",
    notify=None,  # kept for signature compatibility; task requests now post to GitHub Issues
    user_id: str = "?",
    channel_id: str = "?",
    thread_ts: str = "",
    create_issue_fn=None,
) -> str:
    """Full task-request flow: breakdown → summary → GitHub Issue → reply.

    Returns the reply text for the client channel. Never raises: a GitHub API
    or LLM failure still leaves the client with a confirmation, and the
    failure is recorded in the audit log.
    """
    settings = ctx.settings
    reg = RepoRegistry.from_settings(settings)
    repo_choices = reg.describe_for_prompt()

    kb = answer_from_docs(text, docs_dir=settings.docs_dir, index_path=ctx.index_path)
    kb_context = kb["text"] if kb["found"] else ""
    breakdown = breakdown_request(
        text,
        llm,
        kb_context=kb_context,
        history=history,
        lang=lang,
        repo_choices=repo_choices,
    )

    # Too vague to act on: one clarifying question, no issue created.
    if breakdown.get("missing_info"):
        question = breakdown.get("clarifying_question") or _VAGUE_FALLBACK_QUESTION[lang]
        audit_mod.log_event(
            "task_needs_clarification",
            {"user": user_id, "title": breakdown.get("title", ""), "summary": question},
            log_path=settings.audit_log_path,
        )
        return question

    title = breakdown.get("title", "Client request")
    summary = breakdown.get("summary", text)
    task_type = breakdown.get("type", "feature")

    # The LLM writes the conclusion + context BEFORE the issue is created.
    handoff = summarize_for_handoff(
        text, llm, history=history, kb_context=kb_context, lang=lang
    )
    body = _format_issue_body(
        breakdown,
        handoff,
        text,
        user_id=user_id,
        channel_id=channel_id,
        thread_ts=thread_ts,
    )

    repo_cfg = _resolve_target_repo(reg, breakdown.get("target_repo", ""), text)
    issue_fn = create_issue_fn or create_github_issue
    issue_result = None
    send_error = None
    if repo_cfg is None:
        send_error = "no target repository configured"
    else:
        labels = list(dict.fromkeys([*(repo_cfg.default_labels or []), task_type]))
        spec = {
            "repo_key": repo_cfg.key,
            "repo": repo_cfg.repo,
            "title": f"[{task_type}] {title}",
            "body": body,
            "labels": labels,
        }
        try:
            issue_result = issue_fn(spec, settings=settings, registry=reg)
        except Exception as exc:  # noqa: BLE001 - never crash the turn
            send_error = str(exc)

    audit_mod.log_event(
        "task_created",
        {
            "user": user_id,
            "channel": channel_id,
            "thread": thread_ts,
            "summary": f"{title} (type={task_type})",
            "target": "github_issue" if issue_result else None,
            "repo": issue_result.get("repo") if issue_result else (repo_cfg.repo if repo_cfg else None),
            "issue_number": issue_result.get("issue_number") if issue_result else None,
            "issue_url": issue_result.get("issue_url") if issue_result else None,
            "error": send_error,
        },
        log_path=settings.audit_log_path,
    )

    if issue_result and issue_result.get("issue_url"):
        return _LOGGED_ISSUE_REPLY[lang].format(
            repo=issue_result.get("repo", ""),
            issue_number=issue_result.get("issue_number", "?"),
            issue_url=issue_result.get("issue_url", ""),
            title=title,
            summary=summary,
        )
    return _LOGGED_FALLBACK_REPLY[lang].format(
        error=send_error or "unknown error",
        title=title,
        summary=summary,
    )
