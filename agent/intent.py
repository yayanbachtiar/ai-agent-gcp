"""Deterministic intent classification + routing (no LLM call).

The agent classifies each incoming message first, then routes it to the
right tool. Classification is keyword/regex based so it is deterministic and
unit-testable. Priority order matters: an action request beats a status
check, which beats a plain question.

Intents:
- ``action_request`` — deploy / restart / fix / run something (approval tier).
- ``order_lookup`` — a question about a specific order id (lookup or
  fraud / missing-data check). Beats status_check and question.
- ``task_request`` — a feature request / bug report / work item the client
  wants logged as a task (breakdown + Telegram handoff to the approver).
  Beats status_check and question, but NEVER beats action_request or
  order_lookup — "fix the login bug" stays an approval-tier action
  request, and "check order 123" stays an order lookup.
- ``status_check`` — is it up, health, errors, logs.
- ``question`` — how/what/why, or any message ending in "?".
- ``greeting`` — hello/hi and nothing else.
- ``other`` — anything that matches none of the above.
"""

from __future__ import annotations

import re

# An order id mention: "order 12345", "order id ORD-2026-001",
# "pesanan 12345". The captured token must contain a digit, so
# "order status" does not match.
_ORDER_ID_RE = re.compile(
    r"\b(?:order|pesanan|orderan)\b[^A-Za-z0-9]{0,10}"
    r"([A-Za-z0-9][A-Za-z0-9_-]{0,63})",
    re.I,
)

_FRAUD_CHECK_WORDS = re.compile(
    r"\b(fraud|fraudulent|penipuan|mencurigakan|suspicious|missing|hilang"
    r"|mismatch|tidak cocok|duplicate|duplikat|ganda|orphan|valid|check|cek"
    r"|aman|palsu|aneh)\b",
    re.I,
)


def extract_order_id(text: str) -> str | None:
    """Return the order id mentioned in *text*, or None.

    Requires the word "order"/"pesanan" and a token containing a digit,
    so phrases like "order status" do not produce a false id.
    """
    match = _ORDER_ID_RE.search(text or "")
    if not match:
        return None
    token = match.group(1)
    if not any(ch.isdigit() for ch in token):
        return None
    return token


def is_fraud_or_check_query(text: str) -> bool:
    """True when the message asks for a fraud / validity / missing-data check."""
    return bool(_FRAUD_CHECK_WORDS.search(text or ""))

_REMINDER_PATTERNS = (
    re.compile(r"\b(?:please\s+)?remind\s+(?:me|us|him|her)\b", re.I),
    re.compile(r"\b(?:set|create|add|buat|pasang|catat)\s+(?:a\s+)?(?:reminder|pengingat)\b", re.I),
    re.compile(r"\b(?:tolong\s+)?(?:ingatkan|ingetin)\s+(?:saya|aku|gue|gw|kami|kita)\b", re.I),
    re.compile(r"\b(?:tolong\s+)?(?:catat|catet)\s+(?:dulu\s+|ya\s+|dong\s+)?(?:reminder|pengingat|to-?do)\b", re.I),
)

_ACTION_PATTERNS = (
    re.compile(r"\bdeploy\b", re.I),
    re.compile(r"\brestart\b", re.I),
    re.compile(r"\brollback\b", re.I),
    re.compile(r"\bscale\b|\bscaling\b|\bmin[-_ ]?instances\b|\bmax[-_ ]?instances\b", re.I),
    re.compile(r"\bfix\b|\bperbaiki\b|\brepair\b", re.I),
    re.compile(r"\brun\b|\bjalankan\b|\beksekusi\b", re.I),
    re.compile(r"\bupdate\b|\bupgrade\b|\bmerestart\b", re.I),
    re.compile(r"\bplease (restart|deploy|rollback|scale|fix|run|update)\b", re.I),
    re.compile(r"\btolong (restart|deploy|rollback|scale|perbaiki|jalankan|update)\b", re.I),
    re.compile(
        r"\b(?:simpan|catat|catet|tambahkan|tambah|masukkan|save|add)\s+(?:ini\s+)?(?:ke|di|to)\s+(?:kb|knowledge\s*base|runbook)\b",
        re.I,
    ),
)

_STATUS_PATTERNS = (
    re.compile(r"\bstatus\b", re.I),
    re.compile(r"\bhealth\b|\bhealth ?check\b", re.I),
    re.compile(r"\b(is|are)\b[^?.]{0,40}\b(up|down|online|offline)\b", re.I),
    re.compile(r"\bdown\b|\boffline\b|\bnot working\b|\btidak jalan\b|\bmasih jalan\b", re.I),
    re.compile(r"\berror\b|\blog\b|\blogs\b|\buptime\b", re.I),
    re.compile(r"\bcek\b.*\b(status|log|error|metrik|metrics|cpu|memory|ram|disk|latency|build|deploy|revision|redis|sql|db)\b", re.I),
    re.compile(r"\b(metrics|metrik|golden signals|latency|p95|p99|cpu|memory|disk|slow query|processlist|revisions?|cloud build|ci/?cd|billable)\b", re.I),
)

_QUESTION_PATTERNS = (
    re.compile(r"\?$"),
    re.compile(r"\b(how|what|why|when|where|which)\b", re.I),
    re.compile(r"\b(bagaimana|apa|kenapa|mengapa|kapan|dimana|bisakah|apakah)\b", re.I),
    re.compile(r"\bcara\b", re.I),
)

# A client request for work: feature request, bug report, or something to
# build/fix later. Deliberately narrow: a bare "error" or "fix" does NOT
# match (those are status_check / action_request, checked elsewhere).
# "bug" alone matches — a bug report is a work item even when phrased as
# a statement ("ada bug di checkout").
_TASK_PATTERNS = (
    re.compile(r"\bplease (add|create|build|implement|make)\b", re.I),
    re.compile(r"\bcan you (add|create|build|implement|make)\b", re.I),
    re.compile(r"\b(could you|would you) (add|create|build|implement|make)\b", re.I),
    re.compile(r"\b(we|i) (need|want)\b", re.I),
    re.compile(r"\bfeature request\b|\bnew feature\b|\bfitur baru\b", re.I),
    re.compile(r"\btolong (tambahkan|buatkan|buat|tambah|dibuatkan)\b", re.I),
    re.compile(r"\bminta (fitur|tambah|dibuat|dibuatkan)\b", re.I),
    re.compile(r"\btambahkan\b|\bbuatkan\b", re.I),
    re.compile(r"\b(bisakah|bisa) (ditambah|dibuat|ditambahkan)\b", re.I),
    re.compile(r"\bbug\b", re.I),
    re.compile(r"\berror (when|saat|ketika)\b", re.I),
    re.compile(r"\b(crash|rusak)\b", re.I),
    re.compile(r"\bgagal (saat|ketika|waktu)\b", re.I),
)

_GREETING_PATTERNS = (
    re.compile(r"^(hi|hello|hey|halo|hai|selamat (pagi|siang|sore|malam))\b", re.I),
)

# Introducing the assistant to a teammate or explaining how to mention it
# (e.g. "mas @Aria aku ada build assistant @ai-assistant bisa mention dia
# kalo misal tanya fitur, atau ada bug ya disini"). Must not be logged as a
# bug/feature task_request.
_INTRO_PATTERNS = (
    re.compile(r"\b(bisa|silakan|boleh)\s+(mention|tag)\s+(dia|bot|asisten|assistant)\b", re.I),
    re.compile(r"\b(aku|saya|kami)\s+(ada\s+)?(build|buat|bikin)\s+(ai\s+)?(assistant|asisten|bot)\b", re.I),
    re.compile(r"\b(kenalin|perkenalkan|ini\s+(ai\s+)?(assistant|asisten|bot))\b", re.I),
    re.compile(r"\b(kalo|kalau|jika)\s+(misal\w*\s+)?.*?\b(tanya\s+fitur|ada\s+bug)\b", re.I),
)

_EXPLICIT_CREW_PREFIX_RE = re.compile(
    r"^/(investigate|ops|incident|remediate|diagnose)\b", re.I
)

_ERROR_SUMMARY_PATTERNS = (
    re.compile(
        r"\b(collect|kumpulkan|kumpulin|rangkum|rangkuman|ringkas|ringkasan|rekap|recap|summary|summarize|daftar|list)\b"
        r".*\b(error|errors|alert|alerts|insiden|incident|incidents|rca)\b",
        re.I,
    ),
    re.compile(
        r"\b(error|errors|alert|alerts|insiden|incident|incidents|rca)\b"
        r".*\b(summary|rangkum|rangkuman|ringkas|ringkasan|rekap|recap|hari\s+ini|kemarin|today|yesterday|minggu\s+ini|apa\s+aja|apa\s+saja)\b",
        re.I,
    ),
    re.compile(
        r"\b(semua|all)\s+(error|errors|alert|alerts|insiden|incident|incidents)\b",
        re.I,
    ),
)

_HOURS_WINDOW_RE = re.compile(r"\b(\d{1,3})\s*(?:jam|hours?|hrs?)\b", re.I)

_INCIDENT_PATTERNS = (
    re.compile(r"\b(investigate|investigasi|diagnose|diagnosa)\b", re.I),
    re.compile(r"\b(root cause|akar masalah|stack ?trace|traceback)\b", re.I),
    re.compile(r"\b(cloud logging|gcp log|log explorer)\b", re.I),
    re.compile(r"\b(firebase|firestore|dead[ -]?letter|transaction_queue)\b", re.I),
    re.compile(r"\b(fraud pattern|pola fraud|anomal(?:y|ies)|anomali)\b", re.I),
    re.compile(r"\b(audit db|analisa error|analisis error)\b", re.I),
    re.compile(r"\b(500 error|http 500|rate ?limit|incident)\b", re.I),
)

_DEEP_FRAUD_RE = re.compile(
    r"\b(fraud|anomal(?:y|ies)|anomali|investigate|investigasi|audit|pattern)\b",
    re.I,
)

_SESSION_CLOSE_RE = re.compile(
    r"^(?:/(?:close|reset|end)|close investigation|end investigation|selesai investigasi|tutup investigasi)\b",
    re.I,
)

_SERVICE_HINT_RE = re.compile(
    r"\b(?:service|svc|layanan|app)\s+([a-z0-9][a-z0-9._-]{1,63})\b",
    re.I,
)


def is_session_close_command(text: str) -> bool:
    """True when *text* asks to close or reset an active investigation session."""
    return bool(_SESSION_CLOSE_RE.search((text or "").strip()))


def extract_service_hint(text: str) -> str | None:
    """Extract an optional service name hint (e.g. 'service pos-api') from *text*."""
    match = _SERVICE_HINT_RE.search(text or "")
    if not match:
        return None
    candidate = match.group(1).lower()
    if candidate in {"is", "are", "was", "down", "up", "error", "status", "check"}:
        return None
    return candidate


def extract_time_window(text: str) -> tuple[str, int | None]:
    """Extract ``(period, hours)`` for error summary / recap requests.

    Returns e.g. ``("today", None)``, ``("yesterday", None)``, ``("week", None)``,
    or ``("", 6)`` when a specific hour lookback is mentioned.
    """
    low = (text or "").lower()
    if re.search(r"\b(kemarin|yesterday)\b", low):
        return "yesterday", None
    if re.search(r"\b(minggu\s+ini|7\s*hari|this\s+week|last\s+7\s+days|seminggu)\b", low):
        return "week", None
    m = _HOURS_WINDOW_RE.search(low)
    if m:
        hours = min(max(1, int(m.group(1))), 168)
        return "", hours
    return "today", None


def classify_intent(text: str) -> str:
    """Classify a message into one of the intent labels."""
    clean = text.strip()
    if not clean:
        return "other"
    if _EXPLICIT_CREW_PREFIX_RE.search(clean):
        return "incident_investigation"
    for pattern in _INTRO_PATTERNS:
        if pattern.search(clean):
            return "greeting"
    for pattern in _REMINDER_PATTERNS:
        if pattern.search(clean):
            return "reminder"
    for pattern in _ACTION_PATTERNS:
        if pattern.search(clean):
            return "action_request"
    if extract_order_id(clean) is not None:
        return "order_lookup"
    for pattern in _ERROR_SUMMARY_PATTERNS:
        if pattern.search(clean):
            return "error_summary"
    for pattern in _TASK_PATTERNS:
        if pattern.search(clean):
            return "task_request"
    for pattern in _INCIDENT_PATTERNS:
        if pattern.search(clean):
            return "incident_investigation"
    for pattern in _STATUS_PATTERNS:
        if pattern.search(clean):
            return "status_check"
    for pattern in _QUESTION_PATTERNS:
        if pattern.search(clean):
            return "question"
    for pattern in _GREETING_PATTERNS:
        if pattern.search(clean):
            return "greeting"
    return "other"


def should_enqueue_crew(
    text: str,
    intent: str,
    crew_enabled: bool = True,
    has_active_session: bool = False,
) -> tuple[bool, str]:
    """Decide whether a webhook message should be offloaded to the CrewAI worker.

    Returns ``(should_enqueue, reason)``. Simple Q&A, greetings, healthchecks,
    and plain lookups stay on Cloud Run's fast path; active-session follow-ups,
    error summary recaps, and deep operational / incident queries are routed to
    Redis/CrewAI.
    """
    if not crew_enabled:
        return False, "crew_disabled"
    if has_active_session:
        return True, "active_session_followup"
    if intent == "error_summary":
        return True, "error_summary"
    if intent == "incident_investigation":
        return True, "incident_investigation"
    clean = (text or "").strip()
    if any(p.search(clean) for p in _INCIDENT_PATTERNS):
        return True, "ops_trigger"
    if intent == "order_lookup" and is_fraud_or_check_query(clean) and _DEEP_FRAUD_RE.search(clean):
        return True, "db_fraud_investigation"
    return False, "fast_path"


# Routing: what the agent should do for each intent. ``fast_path`` names a
# tool the dispatcher runs before (or instead of) a full LLM turn; ``tools``
# names the tools the LLM may use in that turn.
ROUTES = {
    "reminder": {
        "fast_path": None,
        "tools": ["create_reminder", "log_task", "answer_from_docs"],
        "note": "Reminder / follow-up note: save it with create_reminder (or log_task) and reply naturally like a teammate.",
    },
    "action_request": {
        "fast_path": None,
        "tools": ["healthcheck", "read_logs", "answer_from_docs",
                  "create_reminder", "log_task",
                  "propose_restart", "propose_deploy", "propose_run_command",
                  "propose_add_check", "propose_add_kb"],
        "note": "Action request: gather evidence, then PROPOSE — never execute. If the user is actually asking for a reminder or task log, use create_reminder or log_task.",
    },
    "status_check": {
        "fast_path": "healthcheck",
        "tools": ["healthcheck", "read_logs", "check_firebase_sync", "answer_from_docs"],
        "note": "Status check: run the health check first, then summarize.",
    },
    "order_lookup": {
        "fast_path": "order_lookup",
        "tools": ["lookup_order", "check_order", "check_firebase_sync", "answer_from_docs"],
        "note": "Order question: look the order up (or run the checks) first, then summarize.",
    },
    "task_request": {
        "fast_path": "task_request",
        "tools": ["answer_from_docs", "log_task"],
        "note": "Client request: break it down, send the summary + context to the approver on Telegram.",
    },
    "incident_investigation": {
        "fast_path": "crew_ops",
        "tools": ["gcp_log_tool", "firebase_sync_tool", "incident_history_tool", "readonly_db_tool", "kb_tool", "repo_read_tool"],
        "note": "Deep ops / incident investigation: offload to read-only CrewAI worker.",
    },
    "error_summary": {
        "fast_path": "error_summary",
        "tools": ["get_error_summary", "read_logs", "answer_from_docs"],
        "note": "Error summary / incident recap: collect recorded error alerts, RCAs, and Slack alert history, then summarize clearly by service and severity.",
    },
    "question": {
        "fast_path": "answer_from_docs",
        "tools": ["answer_from_docs", "healthcheck", "read_logs"],
        "note": "Question: answer from the knowledge base with citations.",
    },
    "greeting": {
        "fast_path": None,
        "tools": [],
        "note": "Greeting: reply briefly, offer help.",
    },
    "other": {
        "fast_path": None,
        "tools": ["answer_from_docs", "create_reminder", "log_task", "healthcheck", "read_logs", "propose_add_kb"],
        "note": "Unclear intent: reply naturally or ask a clarifying question.",
    },
}


def route_intent(intent: str) -> dict:
    """Routing decision for an intent label (unknown labels -> 'other')."""
    return ROUTES.get(intent, ROUTES["other"])


def detect_language(text: str) -> str:
    """Rough 'id' vs 'en' detection for reply language. Defaults to 'en'."""
    if re.search(
        r"\b(apa|bagaimana|kenapa|mengapa|bisakah|apakah|tolong|yang|dengan|untuk|dari|adalah|tidak|bisa|saya|kami|anda|kapan|dimana|berapa|mas|mbak|ingetin|ingatkan|catat|catet)\b",
        text.lower(),
    ):
        return "id"
    return "en"
