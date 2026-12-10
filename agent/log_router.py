"""Inbound error log router & automatic RCA builder for incident monitoring.

Accepts error payloads from multiple sources:
1. Direct application JSON webhooks (Go/Node/Flutter/generic services)
2. GCP Cloud Logging via Pub/Sub Push (base64-encoded ``LogEntry``)
3. GCP Cloud Monitoring Alerting webhooks (``incident`` envelope)

Provides:
- Secret verification (``X-Log-Webhook-Secret``, ``Authorization: Bearer``, or ``?token=``)
- Severity filtering (ERROR / CRITICAL / FATAL / HTTP >= 500)
- Deterministic error fingerprinting for Redis storm deduplication
- Slack Block Kit error alert card builder
- Automatic Root Cause Analysis (RCA) query & fallback Gemini+KB RCA generator
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from .crew.crew import OpsAdvisoryReport, OpsAdvisorySchema, parse_advisory_output
from .intent import extract_order_id, extract_service_hint
from .llm import estimate_cost_usd
from .retrieval import Retriever
from .tracing import traceable

_ACTIONABLE_LEVELS = frozenset(
    {"ERROR", "CRITICAL", "FATAL", "ALERT", "EMERGENCY", "SEVERE", "PANIC"}
)

_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I
)
_HEX_RE = re.compile(r"\b0x[0-9a-f]+\b|\b[0-9a-f]{16,}\b", re.I)
_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_NUM_RE = re.compile(r"\b\d{4,}\b")
_WS_RE = re.compile(r"\s+")


@dataclass
class LogAlertEvent:
    """Normalized error log event ready for Slack alerting and RCA."""

    service: str
    level: str
    message: str
    error: str = ""
    stack_trace: str = ""
    endpoint: str = ""
    status_code: int | None = None
    order_id: str | None = None
    trace_id: str = ""
    environment: str = "production"
    timestamp: str = ""
    event_id: str = ""
    source: str = "webhook"  # "webhook" | "gcp_pubsub" | "gcp_monitoring"
    channel_id: str = ""
    force: bool = False
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _get_header(headers: dict, name: str) -> str:
    target = name.lower()
    for key, value in (headers or {}).items():
        if str(key).lower() == target:
            return str(value)
    return ""


def verify_log_webhook_secret(
    expected_secret: str, headers: dict, query_token: str = ""
) -> bool:
    """Verify inbound log router secret via header, Bearer token, or query token."""
    secret = (expected_secret or "").strip()
    if not secret:
        return True

    header_secret = _get_header(headers, "X-Log-Webhook-Secret").strip()
    if header_secret and hmac.compare_digest(secret, header_secret):
        return True

    auth = _get_header(headers, "Authorization").strip()
    if auth.lower().startswith("bearer "):
        bearer = auth[7:].strip()
        if bearer and hmac.compare_digest(secret, bearer):
            return True

    token = (query_token or "").strip()
    if token and hmac.compare_digest(secret, token):
        return True

    return False


def _clip(text: str, limit: int = 1200) -> str:
    clean = (text or "").strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3] + "..."


def _parse_int(value) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _parse_gcp_pubsub_envelope(data: dict) -> LogAlertEvent | None:
    """Decode GCP Cloud Logging LogEntry wrapped in a Pub/Sub Push envelope."""
    msg = data.get("message")
    if not isinstance(msg, dict) or "data" not in msg:
        return None

    raw_b64 = msg.get("data", "")
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        return None

    try:
        decoded_bytes = base64.b64decode(raw_b64)
        decoded_text = decoded_bytes.decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return None

    try:
        entry = json.loads(decoded_text)
    except json.JSONDecodeError:
        entry = {"textPayload": decoded_text}

    if not isinstance(entry, dict):
        entry = {"textPayload": str(entry)}

    resource = entry.get("resource") or {}
    labels = (resource.get("labels") or {}) if isinstance(resource, dict) else {}
    entry_labels = entry.get("labels") or {}
    http_req = entry.get("httpRequest") or {}
    json_payload = entry.get("jsonPayload") if isinstance(entry.get("jsonPayload"), dict) else {}

    service = (
        str(
            labels.get("service_name")
            or labels.get("container_name")
            or labels.get("function_name")
            or json_payload.get("service")
            or entry_labels.get("service")
            or "gcp-service"
        ).strip()
    )
    # Prefer the LogEntry severity Cloud Logging derived from the line. Fall back to
    # a structured "level" field (zap-style loggers emit this), and only then treat
    # it as unclassified: Cloud Logging reports DEFAULT for lines whose severity it
    # could not map, and that must never be escalated as an error.
    level = str(entry.get("severity") or "").strip().upper()
    if level in ("", "DEFAULT"):
        level = str(
            json_payload.get("severity") or json_payload.get("level") or ""
        ).strip().upper()
    level = level or "DEFAULT"

    message = str(
        json_payload.get("message")
        or json_payload.get("msg")
        or json_payload.get("error")
        or entry.get("textPayload")
        or ""
    ).strip()
    error_detail = str(
        json_payload.get("error") or json_payload.get("err") or ""
    ).strip()
    if error_detail == message:
        error_detail = ""
    stack_trace = str(
        json_payload.get("stack_trace")
        or json_payload.get("stack")
        or json_payload.get("traceback")
        or ""
    ).strip()

    req_method = str(http_req.get("requestMethod") or "").strip()
    req_url = str(http_req.get("requestUrl") or "").strip()
    endpoint = f"{req_method} {req_url}".strip() if (req_method or req_url) else str(
        json_payload.get("endpoint") or json_payload.get("path") or ""
    ).strip()

    status_code = _parse_int(
        http_req.get("status")
        or json_payload.get("status_code")
        or json_payload.get("status")
    )
    trace_id = str(entry.get("trace") or json_payload.get("trace_id") or "").strip()
    if "/" in trace_id:
        trace_id = trace_id.rsplit("/", 1)[-1]

    combined = f"{message} {error_detail} {endpoint}"
    order_id = str(json_payload.get("order_id") or "").strip() or extract_order_id(combined)
    event_id = str(entry.get("insertId") or msg.get("messageId") or "").strip()
    timestamp = str(
        entry.get("timestamp")
        or msg.get("publishTime")
        or datetime.now(timezone.utc).isoformat()
    )

    return LogAlertEvent(
        service=service,
        level=level,
        message=message or "(empty GCP log entry)",
        error=error_detail,
        stack_trace=stack_trace,
        endpoint=endpoint,
        status_code=status_code,
        order_id=order_id,
        trace_id=trace_id,
        environment=str(
            entry_labels.get("env")
            or json_payload.get("environment")
            or "production"
        ),
        timestamp=timestamp,
        event_id=event_id,
        source="gcp_pubsub",
        metadata={"subscription": str(data.get("subscription") or "")},
    )


def _parse_gcp_monitoring_alert(data: dict) -> LogAlertEvent | None:
    """Parse GCP Cloud Monitoring Alerting webhook payload."""
    incident = data.get("incident")
    if not isinstance(incident, dict):
        return None

    state = str(incident.get("state") or "open").lower()
    level = "INFO" if state == "closed" else "CRITICAL"
    service = str(
        incident.get("resource_name")
        or (incident.get("resource") or {}).get("labels", {}).get("service_name")
        or incident.get("policy_name")
        or "gcp-monitoring"
    ).strip()
    summary = str(
        incident.get("summary")
        or incident.get("condition_name")
        or "Cloud Monitoring alert triggered"
    ).strip()
    url = str(incident.get("url") or "").strip()
    event_id = str(incident.get("incident_id") or "").strip()

    return LogAlertEvent(
        service=service,
        level=level,
        message=summary,
        error=str(incident.get("condition_name") or ""),
        endpoint=url,
        trace_id=event_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        event_id=f"gcpmon:{event_id}:{state}" if event_id else "",
        source="gcp_monitoring",
        metadata={"state": state, "url": url},
    )


def parse_log_alert_payload(data: dict) -> LogAlertEvent:
    """Normalize direct JSON, GCP Pub/Sub Push, or GCP Monitoring payloads."""
    if not isinstance(data, dict):
        raise ValueError("log alert payload must be a JSON object")

    pubsub_event = _parse_gcp_pubsub_envelope(data)
    if pubsub_event is not None:
        return pubsub_event

    monitoring_event = _parse_gcp_monitoring_alert(data)
    if monitoring_event is not None:
        return monitoring_event

    message = str(
        data.get("message")
        or data.get("msg")
        or data.get("error")
        or data.get("detail")
        or ""
    ).strip()
    error_detail = str(data.get("error") or data.get("err") or "").strip()
    if error_detail == message:
        error_detail = ""
    stack_trace = str(
        data.get("stack_trace")
        or data.get("stack")
        or data.get("traceback")
        or ""
    ).strip()
    endpoint = str(
        data.get("endpoint")
        or data.get("path")
        or data.get("route")
        or ""
    ).strip()
    method = str(data.get("method") or "").strip().upper()
    if method and endpoint and not endpoint.upper().startswith(method):
        endpoint = f"{method} {endpoint}"

    status_code = _parse_int(data.get("status_code") or data.get("status"))
    level = str(data.get("level") or data.get("severity") or "").strip().upper()
    if not level:
        # An HTTP 5xx is an error; anything else without an explicit level is not.
        # The previous fallback collapsed to "ERROR" in both branches, so every
        # unlabelled line paged the on-call.
        level = "ERROR" if status_code is not None and status_code >= 500 else "DEFAULT"
    combined = f"{message} {error_detail} {endpoint}"
    service = (
        str(data.get("service") or data.get("app") or "").strip()
        or extract_service_hint(combined)
        or "unknown-service"
    )
    order_id = str(data.get("order_id") or "").strip() or extract_order_id(combined)
    trace_id = str(
        data.get("trace_id") or data.get("request_id") or data.get("correlation_id") or ""
    ).strip()
    timestamp = str(
        data.get("timestamp") or datetime.now(timezone.utc).isoformat()
    )
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}

    return LogAlertEvent(
        service=service,
        level=level,
        message=message or "(no error message provided)",
        error=error_detail,
        stack_trace=stack_trace,
        endpoint=endpoint,
        status_code=status_code,
        order_id=order_id,
        trace_id=trace_id,
        environment=str(data.get("environment") or data.get("env") or "production"),
        timestamp=timestamp,
        event_id=str(data.get("event_id") or data.get("id") or "").strip(),
        source="webhook",
        channel_id=str(data.get("channel_id") or "").strip(),
        force=bool(data.get("force", False)),
        metadata=metadata,
    )


def is_actionable_error(event: LogAlertEvent) -> bool:
    """Return True if the log event should trigger a Slack alert and RCA."""
    if event.force:
        return True
    if (event.level or "").upper() in _ACTIONABLE_LEVELS:
        return True
    if event.status_code is not None and event.status_code >= 500:
        return True
    return False


def _normalize_signature_text(text: str) -> str:
    s = (text or "").lower().strip()
    s = _ISO_TS_RE.sub("<ts>", s)
    s = _UUID_RE.sub("<uuid>", s)
    s = _HEX_RE.sub("<hex>", s)
    s = _NUM_RE.sub("<num>", s)
    s = _WS_RE.sub(" ", s)
    return s[:200]


def compute_error_fingerprint(event: LogAlertEvent) -> str:
    """Compute a stable 16-char hash for grouping identical errors during storms."""
    parts = [
        (event.service or "").lower().strip(),
        _normalize_signature_text(event.endpoint),
        _normalize_signature_text(event.error or event.message),
        str(event.status_code or ""),
    ]
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def attach_deploy_correlation(
    event: LogAlertEvent,
    settings,
    *,
    hours: int | None = None,
    now: datetime | None = None,
    token_provider=None,
    http_client=None,
) -> dict:
    """Best-effort check for recent builds/commits on ``event.service``.

    Stores the correlation dict in ``event.metadata["deploy_correlation"]``
    when a recent deploy or commit is detected. Never raises.
    """
    if not event or not (event.service or "").strip() or settings is None:
        return {"correlated": False}
    try:
        from .devops.ci_status import correlate_recent_deploys

        result = correlate_recent_deploys(
            event.service,
            settings,
            hours=hours,
            now=now,
            token_provider=token_provider,
            http_client=http_client,
        )
    except Exception:  # noqa: BLE001 - correlation is best-effort
        return {"correlated": False}

    if result.get("correlated"):
        if not isinstance(event.metadata, dict):
            event.metadata = {}
        event.metadata["deploy_correlation"] = result
    return result


def build_log_alert_blocks(
    event: LogAlertEvent,
    job_id: str,
    *,
    auto_rca: bool = True,
) -> list[dict]:
    """Build a high-signal Slack Block Kit card for an incoming error log."""
    level_upper = (event.level or "ERROR").upper()
    emoji = ":fire:" if level_upper in ("CRITICAL", "FATAL", "EMERGENCY", "PANIC") else ":rotating_light:"
    header_text = _clip(f"{emoji} {level_upper} Detected — {event.service}", limit=140)

    fields = [
        {"type": "mrkdwn", "text": f"*Service:*\n`{event.service}`"},
        {"type": "mrkdwn", "text": f"*Environment:*\n`{event.environment}`"},
    ]
    if event.endpoint:
        fields.append({"type": "mrkdwn", "text": f"*Endpoint:*\n`{_clip(event.endpoint, 120)}`"})
    if event.status_code is not None:
        fields.append({"type": "mrkdwn", "text": f"*HTTP Status:*\n`{event.status_code}`"})
    if event.order_id:
        fields.append({"type": "mrkdwn", "text": f"*Order ID:*\n`{event.order_id}`"})
    if event.trace_id:
        fields.append({"type": "mrkdwn", "text": f"*Trace ID:*\n`{_clip(event.trace_id, 64)}`"})

    blocks: list[dict] = [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": header_text, "emoji": True},
        },
        {"type": "section", "fields": fields[:10]},
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*Error Message:*\n```{_clip(event.message, 900)}```",
            },
        },
    ]

    if event.error:
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"*Error Detail:*\n`{_clip(event.error, 600)}`",
                },
            }
        )

    if event.stack_trace:
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"*Stack Trace (excerpt):*\n```{_clip(event.stack_trace, 1000)}```",
                },
            }
        )

    corr = (
        (event.metadata or {}).get("deploy_correlation")
        if isinstance(event.metadata, dict)
        else None
    )
    if isinstance(corr, dict) and corr.get("correlated"):
        corr_lines = [
            f":rocket: *Recent Deploy / Change Correlation (last {corr.get('window_hours', 2)}h):*"
        ]
        for b in (corr.get("recent_builds") or [])[:2]:
            corr_lines.append(
                f"• Cloud Build `{b.get('id', '?')}` (`{b.get('status', '?')}`) "
                f"branch `{b.get('branch', '?')}` sha `{b.get('commit_sha', '?')}`"
            )
        for c in (corr.get("recent_commits") or [])[:2]:
            corr_lines.append(
                f"• Commit `{c.get('sha', '?')}` by {c.get('author', '?')}: "
                f"{_clip(c.get('message', ''), 90)}"
            )
        if corr.get("recommendation"):
            corr_lines.append(f"_{corr['recommendation']}_")
        blocks.append(
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": "\n".join(corr_lines)},
            }
        )

    footer_text = (
        f":mag: OpsBot sedang mengecek root cause & menyusun *RCA* di thread ini... (job `{job_id}` · `{event.timestamp}`)"
        if auto_rca
        else f"Job `{job_id}` · `{event.timestamp}`"
    )
    blocks.append(
        {
            "type": "context",
            "elements": [{"type": "mrkdwn", "text": footer_text}],
        }
    )
    return blocks


def build_related_log_reply(event: LogAlertEvent) -> str:
    """Build a compact in-thread Slack reply for additional log lines of the same error."""
    parts = [f":paperclip: *Related log entry* (`{(event.level or 'ERROR').upper()}` · `{event.service}`)"]
    meta_bits: list[str] = []
    if event.endpoint:
        meta_bits.append(f"Endpoint: `{_clip(event.endpoint, 120)}`")
    if event.status_code is not None:
        meta_bits.append(f"HTTP: `{event.status_code}`")
    if event.order_id:
        meta_bits.append(f"Order: `{event.order_id}`")
    if event.trace_id:
        meta_bits.append(f"Trace: `{_clip(event.trace_id, 48)}`")
    if meta_bits:
        parts.append(" · ".join(meta_bits))
    if event.message:
        parts.append(f"```{_clip(event.message, 900)}```")
    if event.error:
        parts.append(f"*Error Detail:* `{_clip(event.error, 500)}`")
    if event.stack_trace:
        parts.append(f"*Stack Trace:*\n```{_clip(event.stack_trace, 800)}```")
    return "\n".join(parts)


def build_reused_rca_reply(matched: dict, event: LogAlertEvent) -> str:
    """Build an in-thread Slack reply reusing a known RCA from incident memory."""
    prev_job = matched.get("job_id") or matched.get("id") or "-"
    severity = str(matched.get("severity") or "medium").upper()
    occurrences = int(matched.get("occurrence_count") or 1)
    root_cause = _clip(str(matched.get("suspected_root_cause") or ""), 700)
    rec_fix = _clip(str(matched.get("recommended_fix") or ""), 700)
    summary = _clip(str(matched.get("summary_and_impact") or ""), 400)

    lines = [
        f":brain: *Known Root Cause (Reused from Memory)* — `[{severity}]` `{event.service}`",
        f"Error ini memiliki root cause yang sama dengan insiden sebelumnya (`{prev_job}`, total terdeteksi: *{occurrences}x*), sehingga RCA baru tidak perlu dibuat ulang.",
    ]
    if summary:
        lines.append(f"\n*Ringkasan & Dampak:*\n{summary}")
    if root_cause:
        lines.append(f"\n*Root Cause:*\n{root_cause}")
    if rec_fix:
        lines.append(f"\n*Rekomendasi Perbaikan:*\n{rec_fix}")
    lines.append(
        "\n_Reply di thread ini dengan `@OpsBot` jika ingin investigasi ulang atau butuh konteks tambahan._"
    )
    return "\n".join(lines)


def build_rca_query(event: LogAlertEvent) -> str:
    """Build a detailed RCA investigation prompt from a normalized error log."""
    lines = [
        "AUTOMATIC ERROR ALERT — INVESTIGATE ROOT CAUSE & BUILD RCA (Root Cause Analysis):",
        f"- Service: {event.service}",
        f"- Level: {event.level}",
        f"- Environment: {event.environment}",
        f"- Timestamp: {event.timestamp}",
    ]
    if event.endpoint:
        lines.append(f"- Endpoint: {event.endpoint}")
    if event.status_code is not None:
        lines.append(f"- HTTP Status: {event.status_code}")
    if event.order_id:
        lines.append(f"- Order ID: {event.order_id}")
    if event.trace_id:
        lines.append(f"- Trace ID: {event.trace_id}")
    lines.append(f"- Error Message: {_clip(event.message, 1000)}")
    if event.error:
        lines.append(f"- Error Detail: {_clip(event.error, 800)}")
    if event.stack_trace:
        lines.append(f"- Stack Trace:\n{_clip(event.stack_trace, 1500)}")
    if event.metadata:
        lines.append(f"- Metadata: {_clip(json.dumps(event.metadata, default=str), 500)}")

    lines.append(
        "\nTugas: Cek log terkait di GCP Cloud Logging, korelasikan dengan database read-only & kode sumber, "
        "lalu susun RCA terstruktur dalam Bahasa Indonesia (Ringkasan & Dampak, Root Cause pasti/terduga, "
        "Rekomendasi Perbaikan + Langkah Pencegahan, dan pertanyaan lanjutan jika butuh konteks tambahan)."
    )
    return "\n".join(lines)


@traceable(name="log_router.generate_fallback_rca", run_type="chain")
def generate_fallback_rca(event: LogAlertEvent, llm, settings) -> OpsAdvisoryReport:
    """Fast-path Gemini + KB RCA generator when CrewAI is disabled or unavailable."""
    started = time.monotonic()
    kb_chunks = []
    docs_dir = getattr(settings, "docs_dir", "knowledge")
    try:
        kb_chunks = Retriever.from_docs_dir(docs_dir).search(
            f"{event.service} {event.message} {event.error} {event.endpoint}",
            top_k=3,
        )
    except Exception:  # noqa: BLE001 - KB is optional during fallback RCA
        kb_chunks = []
    kb_context = "\n\n".join(
        f"[{c.get('source', 'kb')}]\n{_clip(c.get('text', ''), 700)}" for c in kb_chunks
    ) or "(tidak ada dokumen KB relevan)"

    system = (
        "You are a Senior SRE & Incident Response Engineer. "
        "Susun Root Cause Analysis (RCA) yang tajam, teknis, dan actionable dalam Bahasa Indonesia "
        "berdasarkan error log dan dokumentasi internal yang tersedia. Jangan mengarang fakta yang tidak ada di log. "
        "Kembalikan HANYA JSON valid dengan keys: severity (low|medium|high|critical), "
        "summary_and_impact, suspected_root_cause, recommended_fix, clarifying_question."
    )
    prompt = (
        f"{build_rca_query(event)}\n\n"
        f"Dokumentasi / Runbook Internal:\n{kb_context}"
    )

    model_name = getattr(settings, "gemini_model", "gemini-2.5-flash")
    raw: str | dict | OpsAdvisorySchema
    if hasattr(llm, "generate_structured"):
        try:
            raw = llm.generate_structured(
                prompt, OpsAdvisorySchema, system_instruction=system
            )
        except Exception:  # noqa: BLE001 - fall back to plain text generation
            raw = llm.generate(prompt, system_instruction=system)
    else:
        raw = llm.generate(prompt, system_instruction=system)
    latency_ms = round((time.monotonic() - started) * 1000)

    usage = getattr(llm, "last_usage", None) or {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0) + int(usage.get("thoughts_tokens") or 0)
    tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
    cost_usd = float(
        estimate_cost_usd(model_name, input_tokens=in_tok, output_tokens=out_tok).get(
            "cost_usd", 0.0
        )
        or 0.0
    )

    return parse_advisory_output(
        raw,
        total_tokens=tot_tok,
        prompt_tokens=in_tok,
        completion_tokens=out_tok,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        model=model_name,
    )
