"""Approval store + Block Kit approval cards.

This module is the heart of the safety design: **approval is enforced in
code, not in the prompt**. Approval-tier actions only ever exist as rows in
this SQLite store with status ``pending`` until a human approves them, and
``tools.execute_action`` refuses to run anything whose status is not
``approved``. The LLM never sees an execute function at all.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone

STATUSES = ("pending", "approved", "denied", "executed")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS actions (
    id TEXT PRIMARY KEY,
    action TEXT NOT NULL,
    target TEXT NOT NULL,
    command TEXT NOT NULL,
    summary TEXT NOT NULL,
    requested_by TEXT NOT NULL,
    channel_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    decided_by TEXT,
    decided_at TEXT,
    result TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_dict(row: sqlite3.Row) -> dict:
    data = dict(row)
    data["command"] = json.loads(data["command"])
    if data.get("result"):
        data["result"] = json.loads(data["result"])
    return data


class ApprovalStore:
    """SQLite-backed store for pending/approved/denied/executed actions."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def propose(
        self,
        action: str,
        target: str,
        command: list[str],
        summary: str,
        requested_by: str,
        channel_id: str,
    ) -> dict:
        """Create a pending action. Returns the action record."""
        action_id = uuid.uuid4().hex[:12]
        self._conn.execute(
            "INSERT INTO actions (id, action, target, command, summary,"
            " requested_by, channel_id, status, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?)",
            (
                action_id,
                action,
                target,
                json.dumps(command),
                summary,
                requested_by,
                channel_id,
                _now(),
            ),
        )
        self._conn.commit()
        return self.get(action_id)

    def get(self, action_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM actions WHERE id = ?", (action_id,)
        ).fetchone()
        return _row_to_dict(row) if row else None

    def list_pending(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM actions WHERE status = 'pending' ORDER BY created_at"
        ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def approve(self, action_id: str, user_id: str) -> dict:
        """Mark a pending action approved. Raises ValueError if not pending."""
        action = self.get(action_id)
        if action is None:
            raise KeyError(f"unknown action: {action_id}")
        if action["status"] != "pending":
            raise ValueError(
                f"action {action_id} is {action['status']}, not pending"
            )
        self._conn.execute(
            "UPDATE actions SET status='approved', decided_by=?, decided_at=?"
            " WHERE id = ?",
            (user_id, _now(), action_id),
        )
        self._conn.commit()
        return self.get(action_id)

    def deny(self, action_id: str, user_id: str) -> dict:
        """Mark a pending action denied. Raises ValueError if not pending."""
        action = self.get(action_id)
        if action is None:
            raise KeyError(f"unknown action: {action_id}")
        if action["status"] != "pending":
            raise ValueError(
                f"action {action_id} is {action['status']}, not pending"
            )
        self._conn.execute(
            "UPDATE actions SET status='denied', decided_by=?, decided_at=?"
            " WHERE id = ?",
            (user_id, _now(), action_id),
        )
        self._conn.commit()
        return self.get(action_id)

    def mark_executed(self, action_id: str, result: dict) -> dict:
        """Record an execution result. Only valid from status 'approved'."""
        action = self.get(action_id)
        if action is None:
            raise KeyError(f"unknown action: {action_id}")
        if action["status"] != "approved":
            raise ValueError(
                f"action {action_id} is {action['status']}, not approved"
            )
        self._conn.execute(
            "UPDATE actions SET status='executed', result=? WHERE id = ?",
            (json.dumps(result), action_id),
        )
        self._conn.commit()
        return self.get(action_id)


# ---------------------------------------------------------------------------
# Block Kit cards
# ---------------------------------------------------------------------------
def _format_action_command(action: dict) -> tuple[str, str]:
    """Return (label, code_block_text) for the approval card preview."""
    cmd = list(action.get("command") or [])
    if action.get("action") == "add_check" and len(cmd) >= 2:
        try:
            spec = json.loads(cmd[1])
            sql = str(spec.get("sql", "")).strip()
            pass_when = spec.get("pass_when", "")
            cols = ", ".join(spec.get("evidence_columns") or [])
            preview = f"-- pass_when: {pass_when} | columns: {cols}\n{sql}"
            return "Proposed read-only SQL check:", preview
        except (ValueError, TypeError):
            pass
    if action.get("action") == "create_github_issue" and len(cmd) >= 2:
        try:
            spec = json.loads(cmd[1])
            lines = [
                f"Repo: {spec.get('repo', action.get('target', ''))}",
                f"Title: {spec.get('title', '')}",
            ]
            locs = spec.get("code_locations") or []
            if locs:
                loc_strs = []
                for loc in locs[:5]:
                    if isinstance(loc, dict):
                        f = loc.get("file", "")
                        ln = loc.get("line")
                        loc_strs.append(f"{f}:{ln}" if ln else str(f))
                    else:
                        loc_strs.append(str(loc))
                lines.append("Code: " + ", ".join(loc_strs))
            tasks = spec.get("task_breakdown") or []
            if tasks:
                lines.append("Breakdown:")
                for idx, step in enumerate(tasks[:5], start=1):
                    lines.append(f"  {idx}. {step}")
            return "Proposed GitHub Issue:", _clip("\n".join(lines), limit=1800)
        except (ValueError, TypeError):
            pass
    return "Command that would run:", " ".join(cmd)


def build_approval_card(action: dict, token: str | None = None) -> list[dict]:
    """Blocks for a pending approval request (Approve / Deny buttons).

    When *token* is given (HMAC-signed, Phase 3), the button values carry
    the token instead of the bare action id; otherwise they carry the id.
    """
    value = token or action["id"]
    cmd_label, command_text = _format_action_command(action)
    is_gh_issue = action.get("action") == "create_github_issue"
    header_text = (
        ":bug: Approval: Buat GitHub Issue"
        if is_gh_issue
        else ":warning: Approval requested"
    )
    approve_label = "Approve & Buat Issue" if is_gh_issue else "Approve"
    context_text = (
        "Klik Approve untuk membuat GitHub Issue (siap dikerjakan di Antigravity lokal). Tidak ada issue yang dibuat sebelum di-approve."
        if is_gh_issue
        else "Nothing runs until the approver taps Approve. This proposal was created by the support agent, not executed."
    )
    return [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": header_text},
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"*Action:* `{action['action']}`\n"
                    f"*Target:* `{action['target']}`\n"
                    f"*Summary:* {action['summary']}\n"
                    f"*Requested by:* <@{action['requested_by']}>"
                ),
            },
        },
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"*{cmd_label}*\n```{command_text}```"},
        },
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": context_text,
                }
            ],
        },
        {
            "type": "actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": approve_label},
                    "style": "primary",
                    "action_id": "approve_action",
                    "value": value,
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Deny"},
                    "style": "danger",
                    "action_id": "deny_action",
                    "value": value,
                },
            ],
        },
    ]


def build_approved_card(action: dict, token: str | None = None) -> list[dict]:
    """Blocks after approval: shows who approved + an Execute button."""
    _label, command_text = _format_action_command(action)
    value = token or action["id"]
    return [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": ":white_check_mark: Approved — ready to execute"},
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"*Action:* `{action['action']}` on `{action['target']}`\n"
                    f"*Approved by:* <@{action.get('decided_by', '?')}>\n"
                    f"*Command:* ```{command_text}```"
                ),
            },
        },
        {
            "type": "actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Execute now"},
                    "style": "primary",
                    "action_id": "execute_action",
                    "value": value,
                },
            ],
        },
    ]


def build_decided_card(action: dict) -> list[dict]:
    """Blocks for a denied or executed action (no buttons)."""
    if action["status"] == "denied":
        title = ":no_entry: Denied — nothing was executed"
        detail = f"Denied by <@{action.get('decided_by', '?')}>."
    elif action["status"] == "executed":
        result = action.get("result") or {}
        if action.get("action") == "create_github_issue" and result.get("issue_url"):
            title = ":white_check_mark: GitHub Issue Created"
            issue_num = result.get("issue_number", "?")
            issue_url = result["issue_url"]
            repo = result.get("repo") or action.get("target", "")
            detail = (
                f"Approved by <@{action.get('decided_by', '?')}>.\n"
                f"*Issue:* <{issue_url}|#{issue_num} — {result.get('title', '')}>\n"
                f"*Antigravity command:* `gh issue view {issue_num} -R {repo}`"
            )
        else:
            title = ":white_check_mark: Executed"
            detail = f"Return code: `{result.get('returncode', '?')}`."
    else:
        title = f"Status: {action['status']}"
        detail = ""
    return [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": title},
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*Action:* `{action['action']}` on `{action['target']}`\n{detail}",
            },
        },
    ]


def _clip(text: str, limit: int = 2600) -> str:
    clean = (text or "").strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3] + "..."


def build_advisory_report_blocks(report, job_id: str, turn_number: int = 1) -> list[dict]:
    """Build Slack Block Kit blocks for the 4-part read-only advisory report."""
    data = report.to_dict() if hasattr(report, "to_dict") else dict(report)
    severity = str(data.get("severity", "medium")).upper()
    summary = _clip(data.get("summary_and_impact", ""))
    root_cause = _clip(data.get("suspected_root_cause", ""))
    recommended_fix = _clip(data.get("recommended_fix", ""))
    clarifying = _clip(data.get("clarifying_question", ""), limit=1200)

    return [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": f":mag: Ops Advisory Report (Turn {turn_number} · {severity})",
            },
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*1. Summary & Impact*\n{summary}",
            },
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*2. Suspected Root Cause*\n{root_cause}",
            },
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*3. Recommended Fix / Mitigation*\n{recommended_fix}",
            },
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*4. Clarifying Question / Next Step*\n{clarifying}",
            },
        },
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": (
                        f"Job `{job_id}` · Read-only advisory (no changes applied)."
                        + (
                            f"\n:chart_with_upwards_trend: *Telemetry:* {int(data['total_tokens']):,} tokens"
                            + (
                                f" · Est. Cost: `${float(data['cost_usd']):.6f}`"
                                if data.get("cost_usd") is not None
                                else ""
                            )
                            + (
                                f" · {data['latency_ms'] / 1000:.1f}s"
                                if data.get("latency_ms")
                                else ""
                            )
                            if data.get("total_tokens")
                            else ""
                        )
                        + "\nReply in this thread to add context or drill deeper, or send `/close` to end."
                    ),
                }
            ],
        },
    ]
