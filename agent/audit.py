"""Audit logging: every agent event goes to a local file AND a private
Slack channel.

File first, Slack second: the local JSONL file is the source of truth (it is
written even when Slack is unreachable), the channel post is a best-effort
mirror. Nothing in this module ever raises for a failed Slack post.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def format_event(event_type: str, details: dict) -> str:
    """One-line human-readable summary of an audit event."""
    bits = [f"[{event_type}]"]
    for key in ("user", "channel", "thread", "action", "action_id", "tool", "target", "model"):
        if details.get(key):
            bits.append(f"{key}={details[key]}")
    if details.get("total_tokens"):
        bits.append(f"tokens={details['total_tokens']}")
    if details.get("cost_usd") is not None:
        bits.append(f"cost=${float(details['cost_usd']):.6f}")
    if details.get("summary"):
        bits.append(str(details["summary"])[:200])
    if details.get("error"):
        bits.append(f"error={details['error']}")
    return " ".join(bits)


def log_event(
    event_type: str,
    details: dict | None = None,
    log_path: str = "data/audit.log",
    client=None,
    channel: str | None = None,
    firestore_sink=None,
) -> dict:
    """Append an audit event to the JSONL file and mirror it to Slack.

    ``client`` is an optional slack_sdk WebClient (or Bolt ``say``-compatible
    object with ``chat_postMessage``). When ``client``/``channel`` are absent,
    only the file is written. ``firestore_sink`` is an optional
    ``FirestoreAuditSink`` (Phase 3): when given, the event is ALSO written
    to the ``audit_events`` collection — the local file is always written
    first and remains the durable record. Returns the event record.
    """
    entry = {"ts": _now(), "event": event_type, **(details or {})}
    parent = os.path.dirname(os.path.abspath(log_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    if firestore_sink is not None:
        try:
            firestore_sink.write(entry)
        except Exception:  # noqa: BLE001 - Firestore mirror must never crash
            pass
    if client is not None and channel:
        try:
            client.chat_postMessage(channel=channel, text=format_event(event_type, entry))
        except Exception as exc:  # noqa: BLE001 - audit mirror must never crash
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "ts": _now(),
                            "event": "audit_mirror_failed",
                            "error": str(exc),
                        }
                    )
                    + "\n"
                )
    return entry


def read_events(log_path: str, limit: int = 100) -> list[dict]:
    """Read the most recent audit events (newest last)."""
    if not os.path.exists(log_path):
        return []
    with open(log_path, encoding="utf-8") as fh:
        lines = fh.readlines()
    events = []
    for line in lines[-limit:]:
        line = line.strip()
        if line:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events
