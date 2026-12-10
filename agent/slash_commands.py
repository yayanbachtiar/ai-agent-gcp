"""Direct deterministic Slack Slash Commands for FinOps, Billing, & DevOps Metrics.

Architecture Overview
---------------------
Unlike conversational ``@OpsBot`` turns (which invoke Gemini + tools), the slash
subcommands in this module bypass the LLM completely (**0 token cost**):

1. **Deterministic Parsing** (:func:`parse_devops_slash_command`):
   Splits ``/ops <subcommand> [args...] [share]`` into a normalized spec:
   - ``/ops billing [YYYYMM] [share]``
   - ``/ops metrics|latency|p95|p99 [service] [15m|1h|6h|24h] [share]``
   - ``/ops infra [all|db|redis] [share]``
   - ``/ops finops [share]``

2. **Channel Security Guardrail** (enforced by caller via
   ``agent.guardrails.is_devops_channel``):
   Internal billing and infrastructure data are strictly refused in client
   channels so financial/telemetry signals can never leak outside DevOps.

3. **Anti-Timeout Async Delivery** (:func:`post_slack_response_url`):
   Slack requires Slash Commands to return HTTP 200 within **3 seconds**.
   Because BigQuery Billing Export or Cloud Monitoring queries may take 1.5-4s
   on cache miss, the HTTP handler returns an immediate ephemeral ack
   (``"⏳ ..."``) in <50ms, then executes :func:`execute_devops_slash_command`
   in a background task and POSTs the resulting Block Kit card to Slack's
   ``response_url`` (honoring ``ephemeral`` vs ``in_channel`` via ``share``).
"""

from __future__ import annotations

import re
from typing import Any

import requests

from .devops.finops import analyze_finops_optimization, fetch_gcp_billing_summary
from .devops.gcp_metrics import fetch_gcp_metrics
from .devops.infra_health import check_infra_health
from .digest import aggregate_daily_metrics
from .tracing import traceable

# Valid subcommand aliases mapped to canonical command names.
_SUBCOMMAND_ALIASES: dict[str, str] = {
    "billing": "billing",
    "bill": "billing",
    "cost": "billing",
    "metrics": "metrics",
    "metric": "metrics",
    "latency": "metrics",
    "p50": "metrics",
    "p95": "metrics",
    "p99": "metrics",
    "infra": "infra",
    "finops": "finops",
}

# Patterns for deterministic CLI-style argument parsing.
_MONTH_RE = re.compile(r"^(20\d{2})[-/]?(0[1-9]|1[0-2])$")
_WINDOW_RE = re.compile(r"^(\d{1,4})(m|min|h|hr|d)$", re.I)
_SHARE_TOKENS = frozenset({"share", "public", "channel"})
_INFRA_TARGETS = frozenset({"all", "db", "mysql", "postgres", "redis"})


def _parse_window_minutes(token: str) -> int | None:
    """Convert shorthand duration token (e.g. ``15m``, ``6h``, ``1d``) to minutes."""
    m = _WINDOW_RE.match((token or "").strip())
    if not m:
        return None
    val = int(m.group(1))
    unit = m.group(2).lower()
    if unit in ("m", "min"):
        minutes = val
    elif unit in ("h", "hr"):
        minutes = val * 60
    else:
        minutes = val * 1440
    # Clamp to Cloud Monitoring helper bounds (5m .. 24h).
    return min(max(5, minutes), 1440)


def parse_devops_slash_command(raw_text: str) -> dict[str, Any] | None:
    """Parse ``/ops <subcommand> ...`` into a normalized command dict, or None.

    Returns ``None`` when *raw_text* is not a direct DevOps/FinOps subcommand
    (allowing the caller to fall through to ``help``/``digest``/``incidents``
    or the conversational RAG turn).
    """
    tokens = [tok.strip() for tok in (raw_text or "").strip().split() if tok.strip()]
    if not tokens:
        return None

    head = tokens[0].lower()
    cmd = _SUBCOMMAND_ALIASES.get(head)
    if not cmd:
        return None

    rest = tokens[1:]
    in_channel = False
    cleaned_args: list[str] = []
    for tok in rest:
        if tok.lower() in _SHARE_TOKENS:
            in_channel = True
        else:
            cleaned_args.append(tok)

    parsed: dict[str, Any] = {
        "command": cmd,
        "in_channel": in_channel,
        "raw_text": raw_text,
    }

    if cmd == "billing":
        month = ""
        for tok in cleaned_args:
            m = _MONTH_RE.match(tok)
            if m:
                month = f"{m.group(1)}{m.group(2)}"
                break
        parsed["month"] = month
        return parsed

    if cmd == "metrics":
        service = ""
        minutes: int | None = None
        for tok in cleaned_args:
            win = _parse_window_minutes(tok)
            if win is not None and minutes is None:
                minutes = win
            elif not service:
                service = tok
        parsed["service"] = service
        parsed["minutes"] = minutes
        return parsed

    if cmd == "infra":
        target = "all"
        for tok in cleaned_args:
            low = tok.lower()
            if low in _INFRA_TARGETS:
                target = "db" if low in ("mysql", "postgres") else low
                break
        parsed["target"] = target
        return parsed

    # cmd == "finops"
    return parsed


def build_ack_message(parsed: dict[str, Any]) -> str:
    """Short immediate ack text returned within Slack's 3-second deadline."""
    cmd = parsed.get("command", "")
    if cmd == "billing":
        month_label = parsed.get("month") or "bulan ini"
        return f":hourglass_flowing_sand: Mengambil ringkasan GCP Billing ({month_label}) dari BigQuery..."
    if cmd == "metrics":
        svc = parsed.get("service") or "semua service"
        win = f"{parsed['minutes']}m" if parsed.get("minutes") else "60m"
        return f":hourglass_flowing_sand: Mengambil Cloud Run metrics p50/p95/p99 untuk `{svc}` ({win})..."
    if cmd == "infra":
        return f":hourglass_flowing_sand: Mengecek kesehatan infrastruktur (`{parsed.get('target', 'all')}`)..."
    if cmd == "finops":
        return ":hourglass_flowing_sand: Menyusun ringkasan FinOps, billing, & rekomendasi optimalisasi..."
    return ":hourglass_flowing_sand: Mengambil data..."


def _status_emoji(status: str) -> str:
    low = (status or "").lower()
    if low == "critical":
        return ":red_circle:"
    if low == "warning":
        return ":large_yellow_circle:"
    if low == "ok":
        return ":large_green_circle:"
    return ":white_circle:"


def _fmt_ms(val: float | None) -> str:
    return f"{val:.0f}ms" if val is not None else "n/a"


def _fmt_pct(val: float | None) -> str:
    return f"{round(val * 100)}%" if val is not None else "n/a"


# ---------------------------------------------------------------------------
# Block Kit Payload Builders
# ---------------------------------------------------------------------------


def build_billing_blocks_payload(
    billing: dict[str, Any], *, in_channel: bool = False
) -> dict[str, Any]:
    """Render a Slack Block Kit card for ``/ops billing``."""
    resp_type = "in_channel" if in_channel else "ephemeral"
    if not billing.get("ok"):
        err = billing.get("error") or "Billing data tidak tersedia."
        return {
            "response_type": resp_type,
            "text": f"GCP Billing tidak tersedia: {err}",
            "blocks": [
                {
                    "type": "header",
                    "text": {"type": "plain_text", "text": "💰 GCP Billing Summary", "emoji": True},
                },
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": f":warning: {err}"},
                },
            ],
        }

    month = billing.get("invoice_month", "")
    cur = billing.get("currency", "USD")
    net = float(billing.get("net_cost") or 0.0)
    gross = float(billing.get("gross_cost") or 0.0)
    credits = float(billing.get("credits") or 0.0)
    proj = float(billing.get("projected_month_end_net_cost") or 0.0)
    budget_pct = billing.get("budget_used_pct")
    budget_amt = billing.get("budget_amount")

    fields = [
        {"type": "mrkdwn", "text": f"*Net Spend (`{month}`):*\n`{net:,.2f} {cur}`"},
        {"type": "mrkdwn", "text": f"*Proyeksi Akhir Bulan:*\n`{proj:,.2f} {cur}`"},
        {"type": "mrkdwn", "text": f"*Gross / Credits:*\n`{gross:,.2f}` / `{credits:,.2f} {cur}`"},
        {
            "type": "mrkdwn",
            "text": (
                f"*Budget Terpakai:*\n`{budget_pct}%` dari `{budget_amt:,.2f} {cur}`"
                if budget_pct is not None and budget_amt is not None
                else "*Budget Bulanan:*\n_(belum diset)_"
            ),
        },
    ]

    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": f"💰 GCP Billing Summary — {month}",
                "emoji": True,
            },
        },
        {"type": "section", "fields": fields},
    ]

    top_services = billing.get("top_services") or []
    if top_services:
        svc_lines = ["*Top Services:*"]
        for idx, svc in enumerate(top_services[:8], start=1):
            svc_lines.append(
                f"{idx}. `{svc['service']}` — *{svc['net_cost']:,.2f} {cur}* ({svc['share_pct']}%)"
            )
        blocks.append(
            {"type": "section", "text": {"type": "mrkdwn", "text": "\n".join(svc_lines)}}
        )

    alerts = billing.get("alerts") or []
    if alerts:
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": "\n".join(f":rotating_light: {a}" for a in alerts),
                },
            }
        )

    scanned_mb = round(int(billing.get("total_bytes_processed") or 0) / (1024 * 1024), 2)
    blocks.append(
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": (
                        f"BigQuery scanned: `{scanned_mb} MB` (Always Free Tier) · "
                        "Cache 15m · 0 LLM tokens"
                    ),
                }
            ],
        }
    )

    return {
        "response_type": resp_type,
        "text": f"GCP Billing {month}: {net:,.2f} {cur} (proyeksi {proj:,.2f} {cur})",
        "blocks": blocks,
    }


def build_metrics_blocks_payload(
    metrics: dict[str, Any], *, in_channel: bool = False
) -> dict[str, Any]:
    """Render a Slack Block Kit card for ``/ops metrics`` (p50/p95/p99 + Golden Signals)."""
    resp_type = "in_channel" if in_channel else "ephemeral"
    if not metrics.get("ok"):
        err = metrics.get("error") or "GCP Cloud Monitoring tidak tersedia."
        return {
            "response_type": resp_type,
            "text": f"GCP Metrics tidak tersedia: {err}",
            "blocks": [
                {
                    "type": "header",
                    "text": {"type": "plain_text", "text": "📈 GCP Golden Signals & Latency", "emoji": True},
                },
                {"type": "section", "text": {"type": "mrkdwn", "text": f":warning: {err}"}},
            ],
        }

    window = metrics.get("window_minutes", 60)
    cloud_run = metrics.get("cloud_run") or {}
    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": f"📈 Cloud Run Metrics & Latency (Last {window}m)",
                "emoji": True,
            },
        }
    ]

    if not cloud_run:
        blocks.append(
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": "_Tidak ada data Cloud Run pada window ini._"},
            }
        )
    else:
        for svc_name, data in cloud_run.items():
            if not isinstance(data, dict):
                continue
            icon = _status_emoji(data.get("status", "ok"))
            p50 = _fmt_ms(data.get("latency_p50_ms"))
            p95 = _fmt_ms(data.get("latency_p95_ms"))
            p99 = _fmt_ms(data.get("latency_p99_ms"))
            req_tot = data.get("http_total_count")
            req_str = f"{req_tot:,} req" if req_tot is not None else "n/a req"
            err_5xx = int(data.get("http_5xx_count") or 0)
            err_pct = data.get("error_rate_pct", 0.0)
            cpu = _fmt_pct(data.get("cpu_utilization_p95"))
            mem = _fmt_pct(data.get("memory_utilization_p95"))
            bill_s = data.get("billable_instance_seconds")
            bill_str = f"{round(bill_s / 60.0, 1)} min" if bill_s is not None else "n/a"

            svc_text = (
                f"{icon} *`{svc_name}`* (`{str(data.get('status', 'ok')).upper()}`)\n"
                f"• Latency: p50 `{p50}` · *p95 `{p95}`* · *p99 `{p99}`*\n"
                f"• Traffic & Errors: `{req_str}` · 5xx `{err_5xx}` (`{err_pct}%`)\n"
                f"• Resources: CPU p95 `{cpu}` · RAM p95 `{mem}` · Billable `{bill_str}`"
            )
            blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": svc_text}})

    # Optional Cloud SQL / VM summary lines when present
    infra_bits: list[str] = []
    sql = metrics.get("cloud_sql")
    if isinstance(sql, dict):
        infra_bits.append(
            f"{_status_emoji(sql.get('status', 'ok'))} *Cloud SQL* (`{sql.get('instance', '?')}`): "
            f"CPU `{_fmt_pct(sql.get('cpu_utilization'))}` · RAM `{_fmt_pct(sql.get('memory_utilization'))}` · "
            f"Disk `{_fmt_pct(sql.get('disk_utilization'))}` · Conns `{sql.get('active_connections', 'n/a')}`"
        )
    vm = metrics.get("compute_vm")
    if isinstance(vm, dict):
        infra_bits.append(
            f"{_status_emoji(vm.get('status', 'ok'))} *Compute VM* (`{vm.get('instance', '?')}`): "
            f"CPU `{_fmt_pct(vm.get('cpu_utilization'))}`"
        )
    if infra_bits:
        blocks.append({"type": "divider"})
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": "\n".join(infra_bits)}})

    blocks.append(
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": (
                        f"Project: `{metrics.get('project_id', '-')}` · "
                        "Direct Cloud Monitoring API · 0 LLM tokens"
                    ),
                }
            ],
        }
    )
    return {
        "response_type": resp_type,
        "text": f"Cloud Run Metrics ({window}m): {len(cloud_run)} service dicek.",
        "blocks": blocks,
    }


def build_infra_blocks_payload(
    infra: dict[str, Any],
    gcp_metrics: dict[str, Any] | None = None,
    *,
    in_channel: bool = False,
) -> dict[str, Any]:
    """Render a Slack Block Kit card for ``/ops infra``."""
    resp_type = "in_channel" if in_channel else "ephemeral"
    lines: list[str] = []

    db_info = infra.get("db")
    if isinstance(db_info, dict):
        icon = _status_emoji("ok" if db_info.get("ok") else "warning")
        if db_info.get("ok"):
            lines.append(
                f"{icon} *Database (`{db_info.get('db_type', 'db')}`):* "
                f"Active Conns `{db_info.get('active_connections', 'n/a')}` · "
                f"Slow Queries `{len(db_info.get('slow_queries') or [])}`"
            )
        else:
            lines.append(f":white_circle: *Database:* {db_info.get('error', 'not configured')}")

    redis_info = infra.get("redis")
    if isinstance(redis_info, dict):
        icon = _status_emoji("ok" if redis_info.get("ok") else "warning")
        if redis_info.get("ok"):
            lines.append(
                f"{icon} *Redis:* Memory `{redis_info.get('used_memory_human', 'n/a')}` · "
                f"Clients `{redis_info.get('connected_clients', 'n/a')}` · "
                f"RQ Queue `{redis_info.get('queue_depth', 'n/a')}`"
            )
        else:
            lines.append(f":white_circle: *Redis:* {redis_info.get('error', 'not configured')}")

    if isinstance(gcp_metrics, dict) and gcp_metrics.get("ok"):
        sql = gcp_metrics.get("cloud_sql")
        if isinstance(sql, dict):
            lines.append(
                f"{_status_emoji(sql.get('status', 'ok'))} *Cloud SQL (`{sql.get('instance', '?')}`):* "
                f"CPU `{_fmt_pct(sql.get('cpu_utilization'))}` · Disk `{_fmt_pct(sql.get('disk_utilization'))}`"
            )
        vm = gcp_metrics.get("compute_vm")
        if isinstance(vm, dict):
            lines.append(
                f"{_status_emoji(vm.get('status', 'ok'))} *Compute VM (`{vm.get('instance', '?')}`):* "
                f"CPU `{_fmt_pct(vm.get('cpu_utilization'))}`"
            )

    if not lines:
        lines.append("_Belum ada target infrastruktur yang terkonfigurasi._")

    return {
        "response_type": resp_type,
        "text": "Infrastructure Health Summary",
        "blocks": [
            {
                "type": "header",
                "text": {"type": "plain_text", "text": "🛠️ Infrastructure Health Summary", "emoji": True},
            },
            {"type": "section", "text": {"type": "mrkdwn", "text": "\n".join(lines)}},
            {
                "type": "context",
                "elements": [{"type": "mrkdwn", "text": "Direct Read-Only Infra Check · 0 LLM tokens"}],
            },
        ],
    }


def build_finops_blocks_payload(
    billing: dict[str, Any] | None,
    ai_metrics: dict[str, Any],
    advice: dict[str, Any],
    *,
    in_channel: bool = False,
) -> dict[str, Any]:
    """Render a Slack Block Kit card for ``/ops finops`` (GCP Billing + AI Spend + Waste Tips)."""
    resp_type = "in_channel" if in_channel else "ephemeral"
    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": "📊 FinOps Overview & Optimalisasi", "emoji": True},
        }
    ]

    # Section 1: GCP Billing snapshot
    if isinstance(billing, dict) and billing.get("ok"):
        cur = billing.get("currency", "USD")
        net = float(billing.get("net_cost") or 0.0)
        proj = float(billing.get("projected_month_end_net_cost") or 0.0)
        month = billing.get("invoice_month", "")
        b_pct = billing.get("budget_used_pct")
        b_txt = f" (`{b_pct}%` budget)" if b_pct is not None else ""
        top_bits = [
            f"`{s['service']}` {s['net_cost']:,.2f} ({s['share_pct']}%)"
            for s in (billing.get("top_services") or [])[:3]
        ]
        gcp_text = (
            f"*1. GCP Billing (`{month}`):*\n"
            f"• Net Spend: *{net:,.2f} {cur}*{b_txt} · Proyeksi akhir bulan: *{proj:,.2f} {cur}*\n"
            + (f"• Top Services: {' · '.join(top_bits)}" if top_bits else "")
        )
    else:
        err = (billing or {}).get("error") or "GCP_BILLING_BQ_TABLE belum dikonfigurasi."
        gcp_text = f"*1. GCP Billing:*\n_{err}_"

    # Section 2: AI Assistant spend (24h)
    ai_text = (
        f"*2. Biaya AI Assistant (24 Jam Terakhir):*\n"
        f"• Calls: *{ai_metrics.get('llm_calls', 0)}* · "
        f"Tokens: *{ai_metrics.get('total_tokens', 0):,}* · "
        f"Est. Cost: *${float(ai_metrics.get('total_cost_usd') or 0.0):.6f} USD*"
    )

    blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": gcp_text}})
    blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": ai_text}})

    # Section 3: Actionable waste & optimization recommendations
    recs = advice.get("recommendations") or []
    if recs:
        rec_lines = ["*3. Rekomendasi Optimalisasi & Alert:*"]
        for rec in recs[:6]:
            icon = ":rotating_light:" if rec.get("severity") in ("warning", "critical") else ":bulb:"
            rec_lines.append(f"• {icon} {rec.get('message', '')}")
        blocks.append({"type": "divider"})
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": "\n".join(rec_lines)}})
    else:
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": "*3. Rekomendasi Optimalisasi:*\n:white_check_mark: Tidak ada anomali pemborosan atau pelanggaran budget terdeteksi.",
                },
            }
        )

    blocks.append(
        {
            "type": "context",
            "elements": [{"type": "mrkdwn", "text": "Direct FinOps Analyzer · 0 LLM tokens"}],
        }
    )
    return {
        "response_type": resp_type,
        "text": "FinOps Overview & Optimalisasi",
        "blocks": blocks,
    }


# ---------------------------------------------------------------------------
# Command Executor & Slack response_url Poster
# ---------------------------------------------------------------------------


@traceable(name="slash_commands.execute_devops", run_type="tool")
def execute_devops_slash_command(
    parsed: dict[str, Any],
    settings,
    *,
    token_provider=None,
    http_client=None,
    db=None,
) -> dict[str, Any]:
    """Run the direct FinOps/DevOps fetch and return a Slack Block Kit payload."""
    cmd = parsed["command"]
    in_channel = bool(parsed.get("in_channel", False))

    if cmd == "billing":
        billing = fetch_gcp_billing_summary(
            settings,
            month=str(parsed.get("month") or ""),
            token_provider=token_provider,
            http_client=http_client,
        )
        return build_billing_blocks_payload(billing, in_channel=in_channel)

    if cmd == "metrics":
        metrics = fetch_gcp_metrics(
            settings,
            service=str(parsed.get("service") or ""),
            minutes=parsed.get("minutes"),
            include_sql=not bool(parsed.get("service")),
            include_vm=not bool(parsed.get("service")),
            token_provider=token_provider,
            http_client=http_client,
        )
        return build_metrics_blocks_payload(metrics, in_channel=in_channel)

    if cmd == "infra":
        target = str(parsed.get("target") or "all")
        infra = check_infra_health(settings, target=target, db=db)
        gcp_m = None
        if getattr(settings, "gcp_project_id", ""):
            try:
                gcp_m = fetch_gcp_metrics(
                    settings,
                    include_sql=(target in ("all", "db")),
                    include_vm=(target in ("all", "redis")),
                    token_provider=token_provider,
                    http_client=http_client,
                )
            except Exception:  # noqa: BLE001
                gcp_m = None
        return build_infra_blocks_payload(infra, gcp_m, in_channel=in_channel)

    # cmd == "finops"
    billing = (
        fetch_gcp_billing_summary(
            settings, token_provider=token_provider, http_client=http_client
        )
        if getattr(settings, "gcp_billing_bq_table", "")
        else None
    )
    devops_m = None
    if getattr(settings, "gcp_project_id", "") and (
        getattr(settings, "gcp_cloud_run_services", None)
        or getattr(settings, "gcp_cloud_sql_instance", "")
    ):
        try:
            devops_m = fetch_gcp_metrics(
                settings, token_provider=token_provider, http_client=http_client
            )
        except Exception:  # noqa: BLE001
            devops_m = None

    ai_metrics = aggregate_daily_metrics(
        getattr(settings, "audit_log_path", "data/audit.log"), hours=24
    )
    advice = analyze_finops_optimization(
        devops_metrics=devops_m,
        billing_summary=billing,
        ai_metrics=ai_metrics,
        settings=settings,
    )
    return build_finops_blocks_payload(billing, ai_metrics, advice, in_channel=in_channel)


def post_slack_response_url(
    response_url: str,
    payload: dict[str, Any],
    *,
    http_client=None,
    timeout: float = 10.0,
) -> bool:
    """POST an async Slash Command Block Kit payload back to Slack's ``response_url``."""
    url = (response_url or "").strip()
    if not url:
        return False
    requester = http_client or requests
    try:
        resp = requester.post(url, json=payload, timeout=timeout)
        return int(getattr(resp, "status_code", 500)) < 400
    except Exception:  # noqa: BLE001
        return False
