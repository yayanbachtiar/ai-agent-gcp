"""Scheduled health digest (Phase 3).

The bot runs on an always-on instance (Cloud Run ``--min-instances 1``),
so it can run an in-process scheduler thread: once a day it runs the
health check and posts a short status summary to the client channel.

- ``next_run_time`` is pure and testable: given "now", a "HH:MM" time and
  a timezone name, it returns the next run (today if the time is still
  ahead, otherwise tomorrow).
- ``build_digest`` turns health-check results into the message text.
- ``start_digest_thread`` starts a daemon thread that sleeps until the
  next run, posts the digest, and repeats. It never crashes the bot: any
  failure is written to the audit log and the loop continues.
- Disabled by default (``DIGEST_ENABLED=false``).
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from . import audit as audit_mod

DEFAULT_TIME = "08:00"
DEFAULT_TIMEZONE = "Asia/Jakarta"


def aggregate_daily_metrics(log_path: str, hours: int = 24, now_dt: datetime | None = None) -> dict:
    """Aggregate incidents, tasks, reminders, and AI token/cost telemetry from audit log."""
    cutoff = (now_dt or datetime.now(timezone.utc)) - timedelta(hours=hours)
    events = audit_mod.read_events(log_path, limit=500)
    
    incidents = []
    task_count = 0
    reminder_count = 0
    proposal_count = 0
    total_tokens = 0
    total_cost_usd = 0.0
    llm_calls = 0

    for ev in events:
        ts_str = ev.get("ts")
        if not ts_str:
            continue
        try:
            ev_dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        except Exception:
            continue
        if ev_dt < cutoff:
            continue

        ev_type = ev.get("event")
        if ev_type == "crew_job_completed":
            incidents.append(ev)
        elif ev_type == "task_created":
            task_count += 1
        elif ev_type == "reminder_created":
            reminder_count += 1
        elif ev_type == "proposal_created":
            proposal_count += 1

        if ev_type == "llm_call":
            llm_calls += 1
            total_tokens += int(ev.get("total_tokens") or 0)
            total_cost_usd += float(ev.get("cost_usd") or 0.0)
        elif ev_type == "crew_job_completed":
            total_tokens += int(ev.get("total_tokens") or 0)
            total_cost_usd += float(ev.get("cost_usd") or 0.0)

    return {
        "period_hours": hours,
        "incidents": incidents,
        "incident_count": len(incidents),
        "task_count": task_count,
        "reminder_count": reminder_count,
        "proposal_count": proposal_count,
        "llm_calls": llm_calls,
        "total_tokens": total_tokens,
        "total_cost_usd": round(total_cost_usd, 6),
    }


def build_incidents_payload(
    settings,
    limit: int = 5,
    *,
    in_channel: bool = False,
    when: datetime | None = None,
) -> dict:
    """Build a Slack Block Kit card listing recent incident investigations."""
    from .incident_store import make_incident_store

    store_records: list[dict] = []
    try:
        store_records = make_incident_store(settings).query_incidents(hours=72, limit=limit)
    except Exception:  # noqa: BLE001
        store_records = []

    if store_records:
        recent = store_records[:limit]
    else:
        log_path = getattr(settings, "audit_log_path", "data/audit.log")
        metrics = aggregate_daily_metrics(log_path, hours=72, now_dt=when)
        recent = metrics["incidents"][-limit:]
        recent.reverse()

    if not recent:
        text = (
            "✅ *Status Insiden:* Tidak ada catatan insiden dalam 72 jam terakhir. "
            "Semua sistem terpantau berjalan normal."
        )
        blocks = [
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        ":white_check_mark: *Catatan Insiden & Investigasi (OpsBot)*\n"
                        "Tidak ada insiden tercatat dalam 72 jam terakhir. Sistem berjalan normal.\n"
                        "_Gunakan `/investigate <masalah>` jika menemukan kendala operasional._"
                    ),
                },
            }
        ]
        return {
            "response_type": "in_channel" if in_channel else "ephemeral",
            "text": text,
            "blocks": blocks,
        }

    blocks = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": f"🚨 Catatan Insiden & Investigasi Terkini ({len(recent)} Terakhir)",
                "emoji": True,
            },
        },
        {"type": "divider"},
    ]

    for item in recent:
        sev = str(item.get("severity") or "medium").upper()
        badge = ":red_circle:" if sev in ("HIGH", "CRITICAL") else ":large_yellow_circle:"
        job_id = item.get("job_id") or item.get("id") or "?"
        ts_raw = item.get("last_seen") or item.get("ts") or ""
        ts = str(ts_raw)[:16].replace("T", " ")
        tokens = int(item.get("total_tokens") or 0)
        cost = float(item.get("cost_usd") or 0.0)
        telemetry_str = f"{tokens:,} tok (${cost:.5f})" if tokens else "fast-path"

        service = item.get("service")
        count = int(item.get("occurrence_count") or 1)
        summary_line = (
            item.get("summary_and_impact")
            or item.get("message")
            or ""
        ).strip()
        if service:
            details = [
                f"{badge} *[{sev}] `{service}` · Job `{job_id}`* ({count}x) · `{ts} UTC`",
            ]
            if summary_line:
                details.append(f"• {summary_line[:180]}")
            details.append(f"• Telemetry: `{telemetry_str}`")
            section_text = "\n".join(details)
        else:
            platform = item.get("platform", "slack")
            channel = item.get("channel", "")
            section_text = (
                f"{badge} *[{sev}] Job `{job_id}`* · `{ts} UTC`\n"
                f"• Platform: `{platform}` ({channel})\n"
                f"• Telemetry: `{telemetry_str}`"
            )

        blocks.append({
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": section_text,
            },
        })

    blocks.append({"type": "divider"})
    blocks.append({
        "type": "context",
        "elements": [
            {
                "type": "mrkdwn",
                "text": (
                    "Ketik `/investigate <masalah>` untuk menjalankan investigasi mendalam baru. "
                    "Gunakan `/ops digest` untuk rekap komprehensif harian."
                ),
            }
        ],
    })

    return {
        "response_type": "in_channel" if in_channel else "ephemeral",
        "text": f"Ditemukan {len(recent)} catatan insiden terkini.",
        "blocks": blocks,
    }


def _format_devops_digest_section(devops_metrics: dict | None) -> str:
    """Format GCP 4 Golden Signals + FinOps billable time for the daily digest."""
    if not isinstance(devops_metrics, dict) or not devops_metrics.get("ok"):
        return ""

    lines = [
        f"*4. Infrastruktur, Golden Signals & FinOps (Window {devops_metrics.get('window_minutes', 60)}m):*"
    ]
    cloud_run = devops_metrics.get("cloud_run") or {}
    total_5xx = 0
    total_billable_s = 0.0
    flagged_svcs: list[str] = []
    for svc_name, data in cloud_run.items():
        if not isinstance(data, dict):
            continue
        total_5xx += int(data.get("http_5xx_count") or 0)
        if data.get("billable_instance_seconds") is not None:
            total_billable_s += float(data["billable_instance_seconds"])
        if data.get("status") in ("warning", "critical"):
            lat = data.get("latency_p95_ms")
            lat_str = f", p95={lat}ms" if lat is not None else ""
            flagged_svcs.append(
                f"`{svc_name}` ({data.get('status')}, 5xx={data.get('http_5xx_count', 0)}{lat_str})"
            )

    if cloud_run:
        bill_min = round(total_billable_s / 60.0, 1)
        lines.append(
            f"• Cloud Run ({len(cloud_run)} service): 5xx=*{total_5xx}* · Billable=*{bill_min} min*"
        )
        if flagged_svcs:
            lines.append(f"• Perlu perhatian: {', '.join(flagged_svcs[:4])}")

    sql = devops_metrics.get("cloud_sql")
    if isinstance(sql, dict):
        cpu_pct = f"{round(sql['cpu_utilization'] * 100)}%" if sql.get("cpu_utilization") is not None else "n/a"
        disk_pct = f"{round(sql['disk_utilization'] * 100)}%" if sql.get("disk_utilization") is not None else "n/a"
        conns = sql.get("active_connections") if sql.get("active_connections") is not None else "n/a"
        lines.append(
            f"• Cloud SQL (`{sql.get('instance', '?')}`): CPU=*{cpu_pct}* · Disk=*{disk_pct}* · Conns=*{conns}* ({sql.get('status', 'ok')})"
        )

    vm = devops_metrics.get("compute_vm")
    if isinstance(vm, dict):
        vcpu = f"{round(vm['cpu_utilization'] * 100)}%" if vm.get("cpu_utilization") is not None else "n/a"
        lines.append(
            f"• Compute VM (`{vm.get('instance', '?')}`): CPU=*{vcpu}* ({vm.get('status', 'ok')})"
        )

    return "\n".join(lines) if len(lines) > 1 else ""


def _format_finops_digest_section(
    billing_summary: dict | None,
    finops_advice: dict | None,
) -> str:
    """Format GCP monthly billing breakdown + FinOps optimization tips for the digest."""
    lines: list[str] = []
    if isinstance(billing_summary, dict) and billing_summary.get("ok"):
        cur = billing_summary.get("currency", "USD")
        net = float(billing_summary.get("net_cost") or 0.0)
        proj = float(billing_summary.get("projected_month_end_net_cost") or 0.0)
        month = billing_summary.get("invoice_month", "")
        budget_part = ""
        if billing_summary.get("budget_used_pct") is not None:
            budget_part = f" ({billing_summary['budget_used_pct']}% budget)"
        lines.append(
            f"• Billing GCP `{month}`: *{net:,.2f} {cur}*{budget_part} · Proyeksi akhir bulan: *{proj:,.2f} {cur}*"
        )
        top_svcs = billing_summary.get("top_services") or []
        if top_svcs:
            top_bits = [
                f"`{s['service']}` {s['net_cost']:,.2f} ({s['share_pct']}%)"
                for s in top_svcs[:3]
            ]
            lines.append(f"• Top Service: {' · '.join(top_bits)}")

    recs = (finops_advice or {}).get("recommendations") or []
    for rec in recs[:3]:
        msg = str(rec.get("message") or "").strip()
        if msg:
            lines.append(f"• :bulb: {msg}")

    if not lines:
        return ""
    return "*5. FinOps Billing & Optimalisasi:*\n" + "\n".join(lines)


def build_executive_digest_payload(
    settings,
    *,
    in_channel: bool = False,
    when: datetime | None = None,
    devops_metrics: dict | None = None,
    billing_summary: dict | None = None,
) -> dict:
    """Build a complete daily executive digest card with health + incidents + AI spending + DevOps + FinOps."""
    from .devops.finops import analyze_finops_optimization, fetch_gcp_billing_summary
    from .tools import healthcheck

    log_path = getattr(settings, "audit_log_path", "data/audit.log")
    metrics = aggregate_daily_metrics(log_path, hours=24, now_dt=when)
    urls = getattr(settings, "healthcheck_urls", []) or []
    health_results = healthcheck(urls) if urls else []

    if devops_metrics is None and getattr(settings, "gcp_project_id", "") and (
        getattr(settings, "gcp_cloud_run_services", None)
        or getattr(settings, "gcp_cloud_sql_instance", "")
        or getattr(settings, "gcp_redis_vm_name", "")
    ):
        try:
            from .devops.gcp_metrics import fetch_gcp_metrics

            devops_metrics = fetch_gcp_metrics(settings, now=when)
        except Exception:  # noqa: BLE001 - digest must never fail on metrics API
            devops_metrics = None

    if billing_summary is None and getattr(settings, "gcp_billing_bq_table", ""):
        try:
            billing_summary = fetch_gcp_billing_summary(settings, now=when)
        except Exception:  # noqa: BLE001 - digest must never fail on billing API
            billing_summary = None

    finops_advice = analyze_finops_optimization(
        devops_metrics=devops_metrics,
        billing_summary=billing_summary,
        ai_metrics=metrics,
        settings=settings,
    )

    total_urls = len(health_results)
    down_urls = [r for r in health_results if not r.get("ok")]

    stamp = (when or datetime.now(timezone.utc)).strftime("%d %b %Y %H:%M UTC")

    health_summary = "Tidak ada URL health check dikonfigurasi."
    if total_urls > 0:
        if not down_urls:
            health_summary = f":white_check_mark: Semua {total_urls} service aktif & sehat."
        else:
            health_summary = f":warning: {len(down_urls)}/{total_urls} service mengalami kendala."

    devops_section = _format_devops_digest_section(devops_metrics)
    body_text = (
        f"*1. Service Health Status:*\n{health_summary}\n\n"
        f"*2. Ringkasan Insiden & Tugas (24 Jam Terakhir):*\n"
        f"• Insiden/Investigasi: *{metrics['incident_count']}* kejadian\n"
        f"• Task / Bug Dilaporkan: *{metrics['task_count']}* task\n"
        f"• Reminder Terpasang: *{metrics['reminder_count']}* catatan\n"
        f"• Proposal Aksi Disetujui: *{metrics['proposal_count']}* proposal\n\n"
        f"*3. Penggunaan & Biaya AI (AI Agent GCP):*\n"
        f"• Total Panggilan AI: *{metrics['llm_calls']}* calls\n"
        f"• Total Token: *{metrics['total_tokens']:,}* tokens\n"
        f"• Total Estimasi Biaya: *${metrics['total_cost_usd']:.6f}* USD"
    )
    if devops_section:
        body_text = f"{body_text}\n\n{devops_section}"
    finops_section = _format_finops_digest_section(billing_summary, finops_advice)
    if finops_section:
        body_text = f"{body_text}\n\n{finops_section}"

    blocks = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": f"📊 OpsBot Daily Executive Digest ({stamp})",
                "emoji": True,
            },
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": body_text,
            },
        },
        {"type": "divider"},
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": (
                        "OpsBot AI Assistant · Otomatis diposting setiap 08:00 WIB. "
                        "Ketik `/ops incidents` untuk rincian insiden."
                    ),
                }
            ],
        },
    ]

    return {
        "response_type": "in_channel" if in_channel else "ephemeral",
        "text": f"OpsBot Daily Executive Digest ({stamp})",
        "blocks": blocks,
    }


def _parse_hh_mm(hh_mm: str) -> tuple[int, int]:
    parts = (hh_mm or "").strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"invalid DIGEST_TIME {hh_mm!r} — use HH:MM, e.g. 08:00")
    try:
        hour, minute = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise ValueError(f"invalid DIGEST_TIME {hh_mm!r} — use HH:MM, e.g. 08:00") from exc
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"invalid DIGEST_TIME {hh_mm!r} — hour 0-23, minute 0-59")
    return hour, minute


def next_run_time(now: datetime, hh_mm: str, tz_name: str) -> datetime:
    """Next run after *now* (aware datetime) for daily time *hh_mm* in *tz_name*.

    Returns an aware datetime in the target timezone. Today when the time
    is still ahead, otherwise tomorrow.
    """
    if now.tzinfo is None:
        raise ValueError("next_run_time requires an aware datetime")
    tz = ZoneInfo(tz_name)  # raises ZoneInfoNotFoundError on a bad name
    hour, minute = _parse_hh_mm(hh_mm)
    local_now = now.astimezone(tz)
    candidate = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate <= local_now:
        candidate += timedelta(days=1)
    return candidate


def build_digest(results: list[dict], when: datetime | None = None) -> str:
    """Compose the digest message from health-check results."""
    total = len(results)
    down = [r for r in results if not r.get("ok")]
    stamp = (when or datetime.now(timezone.utc)).strftime("%Y-%m-%d %H:%M UTC")
    if total == 0:
        return (
            f":wave: Daily health digest ({stamp})\n"
            "No health-check URLs are configured (HEALTHCHECK_URLS is empty), "
            "so there is nothing to report."
        )
    lines = [f":wave: Daily health digest ({stamp})"]
    if not down:
        lines.append(f"All {total} service(s) are up. :white_check_mark:")
    else:
        lines.append(f"{total - len(down)}/{total} service(s) up, {len(down)} down: :warning:")
        for r in down:
            detail = r.get("error") or f"HTTP {r.get('status')}"
            lines.append(f"• `{r.get('url')}` — {detail}")
    lines.append("Reply in this channel if anything looks wrong — the approver will be notified.")
    return "\n".join(lines)


def _digest_loop(settings, client, sleep=time.sleep, now_fn=None) -> None:
    """Loop forever: sleep until the next run, post the digest, repeat.

    Any failure is audit-logged and the loop continues (with a 60 s
    back-off when the failure happened before the sleep, so a bad config
    cannot spin the loop).
    """
    now_fn = now_fn or (lambda: datetime.now(timezone.utc))
    while True:
        try:
            target = next_run_time(now_fn(), settings.digest_time, settings.digest_timezone)
            delay = (target - now_fn()).total_seconds()
            sleep(max(delay, 0))
            payload = build_executive_digest_payload(settings, in_channel=True, when=now_fn())
            try:
                client.chat_postMessage(
                    channel=settings.client_channel_id,
                    text=payload["text"],
                    blocks=payload.get("blocks"),
                )
            except TypeError:
                client.chat_postMessage(
                    channel=settings.client_channel_id,
                    text=payload["text"],
                )
        except Exception as exc:  # noqa: BLE001 - digest must never kill the bot
            audit_mod.log_event(
                "digest_failed",
                {"error": str(exc)},
                log_path=settings.audit_log_path,
            )
            sleep(60)


def start_digest_thread(settings, client) -> threading.Thread | None:
    """Start the digest daemon thread, or None when disabled."""
    if not getattr(settings, "digest_enabled", False):
        return None
    thread = threading.Thread(
        target=_digest_loop,
        args=(settings, client),
        daemon=True,
        name="health-digest",
    )
    thread.start()
    return thread
