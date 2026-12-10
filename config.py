"""Configuration for the Slack client-support agent.

All settings come from the environment (loaded from a ``.env`` file when
present). No secrets are hard-coded anywhere in this project — see
``.env.example`` for the full list.

Importing this module never crashes when ``.env`` is missing; call
:func:`get_config` (or :func:`load_config`) to read the current settings.
``app.py`` validates the required variables at startup.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

try:  # python-dotenv is optional for tests; without it env vars must be set.
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - exercised only when dotenv missing
    def load_dotenv(*_args, **_kwargs):
        return False


@dataclass
class Settings:
    """Every setting the agent needs, read from the environment."""

    # Slack credentials (bot token starts with xoxb-, app token with xapp-).
    slack_bot_token: str = ""
    slack_app_token: str = ""
    slack_signing_secret: str = ""

    # Gemini API key (Google AI Studio).
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    hybrid_rag_enabled: bool = True
    rag_min_cosine: float = 0.52

    # Who may approve/deny/execute approval-tier actions (Slack user ID, U...).
    approver_slack_user_id: str = ""
    # The client's support channel (C...). The bot only answers here.
    client_channel_id: str = ""
    # Private channel where audit events are mirrored (C...).
    audit_channel_id: str = ""

    # Free-tier tool configuration.
    healthcheck_urls: list[str] = field(default_factory=list)
    log_paths: list[str] = field(default_factory=list)
    docs_dir: str = "knowledge"

    # Approval-tier executor configuration.
    # Binaries the executor is allowed to run (first token of the command).
    # Empty means "refuse everything" — the safe default for a scaffold.
    allowed_binaries: list[str] = field(default_factory=lambda: ["systemctl", "docker"])
    approvals_db_path: str = "data/approvals.db"
    audit_log_path: str = "data/audit.log"

    # Read-only database access (Phase 2). Empty DATABASE_URL means the
    # order tools report "database not configured" instead of crashing.
    # DB_TYPE is "mysql" (default — the client's service) or "postgres";
    # DATABASE_URL must use the matching scheme (mysql:// / postgresql://).
    db_type: str = "mysql"
    database_url: str = ""
    # Table the checks.yaml templates query (substituted for {table}).
    order_table: str = "orders"
    # Path to the checks.yaml file with lookup + check templates.
    checks_path: str = "checks.yaml"
    db_statement_timeout_ms: int = 5000
    db_max_rows: int = 100
    # Columns whose values are replaced with "[redacted]" before any DB row
    # is shown in Slack. Matching is case-insensitive and substring-based,
    # so "email" also covers "customer_email".
    redacted_columns: list[str] = field(
        default_factory=lambda: [
            "email",
            "phone",
            "telephone",
            "address",
            "full_name",
            "customer_name",
            "employee_name",
            "bank_account_name",
            "bank_account_number",
            "identity_number",
            "npwp",
            "customer_email",
            "customer_phone",
            "pin_hash",
        ]
    )

    # Telegram handoff for task requests and "I don't know" escalations.
    # SECRET; TELEGRAM_CHAT_ID may be left empty and is then discovered from
    # the bot's getUpdates (the approver must /start the bot first).
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    # Phase 3 — durable approvals + audit (Firestore). Defaults keep the
    # local SQLite store + JSONL file, so local dev works without GCP.
    # APPROVALS_BACKEND=firestore moves pending approvals to Firestore;
    # AUDIT_BACKEND=firestore ALSO mirrors events to Firestore (the local
    # file is still written). GCP_PROJECT_ID is the Firestore project.
    approvals_backend: str = "sqlite"
    audit_backend: str = "file"
    gcp_project_id: str = ""
    firestore_database: str = "(default)"
    learned_checks_backend: str = "yaml"
    learned_kb_backend: str = "file"
    learned_kb_path: str = "data/learned_kb.json"

    # Phase 3 — HMAC-signed approval tokens. Empty means the signer is
    # disabled and buttons carry bare action ids (with a startup warning).
    approval_token_secret: str = ""

    # Phase 3 — per-service approval policies + deploy entrypoint.
    policies_path: str = "policies.yaml"
    # Command template for propose_deploy, e.g. "deploy.sh {service}".
    # Empty means deploys cannot be proposed (a clear error is raised).
    deploy_command_template: str = ""

    # Phase 3 — scheduled health digest. Disabled by default; when enabled
    # a daemon thread posts a daily summary to the client channel.
    digest_enabled: bool = False
    digest_time: str = "08:00"
    digest_timezone: str = "Asia/Jakarta"

    bot_name: str = "Support Agent"
    slack_slash_command: str = "/ops"

    # Phase 4 — Hybrid Cloud Run + Compute Engine CrewAI Ops Assistant.
    # Redis broker + dedup/session/approval state store.
    redis_url: str = ""
    redis_queue_name: str = "ops_crew"
    dedup_ttl_seconds: int = 3600
    approval_ttl_seconds: int = 3600
    session_ttl_seconds: int = 86400
    crew_job_timeout_seconds: int = 300

    # CrewAI / State-Graph Ops Engine ("crew" = CrewAI, "graph" = deterministic OpsIncidentGraph).
    ops_engine: str = "crew"
    crew_enabled: bool = False
    unified_agent_mode: bool = False
    tool_output_max_chars: int = 2400
    tavily_api_key: str = ""
    mcp_servers_path: str = "mcp_servers.yaml"
    actors_config_path: str = "actors.yaml"
    default_actor_role: str = "admin_devops"
    chat_jwt_secret: str = ""
    internal_auth_token: str = ""
    crew_execution_mode: str = "rq"  # "rq" (Compute worker) | "inline" (Cloud Run BackgroundTasks)
    crew_llm_model: str = ""
    crew_max_iter: int = 5
    crew_max_rpm: int = 10
    crew_max_jobs_per_hour: int = 20
    crew_verbose: bool = False

    # GCP Cloud Logging (read-only via roles/logging.viewer).
    gcp_logging_project_id: str = ""
    gcp_logging_default_hours: int = 1
    gcp_logging_max_entries: int = 25

    # Firebase / Firestore POS sync & dead-letter inspection (read-only).
    # Falls back to gcp_logging_project_id -> gcp_project_id when empty.
    firebase_project_id: str = ""
    firebase_firestore_database: str = "(default)"
    firebase_sync_max_entries: int = 25

    # Git provider API for strictly read-only repository code inspection (no writes/PRs).
    git_provider: str = "github"
    git_repo: str = ""
    git_token: str = ""
    git_base_branch: str = "main"
    git_api_base_url: str = ""

    # Multi-org repository registry + approved GitHub Issue handoff (to local AI coding agent).
    repos_path: str = "repos.yaml"
    github_issue_approval_enabled: bool = True
    github_issue_approval_channel_id: str = ""
    github_issue_approval_ttl_seconds: int = 604800  # 7 days (async overnight review)
    github_issue_token: str = ""
    self_engineer_cloudbuild_enabled: bool = False

    # Telegram webhook ingestion + HITL approver controls.
    telegram_webhook_secret: str = ""
    approver_telegram_user_id: str = ""
    allowed_telegram_chat_ids: list[str] = field(default_factory=list)

    # Inbound error log router & automatic RCA monitoring.
    log_webhook_secret: str = ""
    # Post-deploy webhook from Cloud Build (falls back to log_webhook_secret when empty).
    deploy_webhook_secret: str = ""
    watch_tower_channel_id: str = ""
    incident_channel_id: str = ""
    log_alert_dedup_seconds: int = 300
    rca_memory_hours: int = 24

    # Optional LangSmith-compatible observability tracing (disabled by default).
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "ai-agent-gcp"
    langsmith_endpoint: str = ""

    # Phase 5 — DevOps Agent (GCP Cloud Monitoring, Cloud Run, Cloud Build, Infra Health).
    # All settings are generic/config-driven so the agent can be open-sourced cleanly.
    devops_channel_id: str = ""
    gcp_region: str = "asia-southeast2"
    gcp_cloud_run_services: list[str] = field(default_factory=list)
    gcp_cloud_sql_instance: str = ""
    gcp_redis_vm_name: str = ""
    devops_metrics_window_minutes: int = 60
    devops_deploy_correlation_hours: int = 2
    # FinOps & GCP Billing Export (BigQuery REST API — Free-Tier guarded).
    gcp_billing_bq_table: str = ""
    gcp_billing_bq_project: str = ""
    gcp_billing_max_bytes_billed: int = 200_000_000
    gcp_monthly_budget: float = 0.0
    ai_daily_budget_usd: float = 5.0
    approver_name: str = "Approver"

    # Runtime mode: "webhook" (Cloud Run FastAPI) or "socket" (Bolt Socket Mode).
    app_mode: str = "webhook"


def _split_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "")
    if raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def load_config(env_file: str | None = None) -> Settings:
    """Load settings from the environment (and ``.env`` when present)."""
    if env_file is not None:
        load_dotenv(env_file)
    else:
        load_dotenv()  # searches parent directories for a .env file

    # Fail fast on a bad DB_TYPE / DATABASE_URL combination (unknown engine
    # or a scheme that does not match the engine).
    from agent.db import validate_database_url

    db_type = validate_database_url(
        os.environ.get("DB_TYPE", "mysql"), os.environ.get("DATABASE_URL", "")
    )

    # Fail fast on an unknown storage backend (typos should not silently
    # fall back to local storage in production).
    approvals_backend = os.environ.get("APPROVALS_BACKEND", "sqlite")
    if approvals_backend not in ("sqlite", "firestore", "redis"):
        raise ValueError(
            f"unknown APPROVALS_BACKEND: {approvals_backend!r} (use sqlite|firestore|redis)"
        )
    audit_backend = os.environ.get("AUDIT_BACKEND", "file")
    if audit_backend not in ("file", "firestore"):
        raise ValueError(
            f"unknown AUDIT_BACKEND: {audit_backend!r} (use file|firestore)"
        )
    learned_checks_backend = (
        os.environ.get("LEARNED_CHECKS_BACKEND", "yaml").strip().lower() or "yaml"
    )
    if learned_checks_backend not in ("yaml", "firestore"):
        raise ValueError(
            f"unknown LEARNED_CHECKS_BACKEND: {learned_checks_backend!r} (use yaml|firestore)"
        )
    learned_kb_backend = (
        os.environ.get("LEARNED_KB_BACKEND", "file").strip().lower() or "file"
    )
    if learned_kb_backend not in ("file", "firestore"):
        raise ValueError(
            f"unknown LEARNED_KB_BACKEND: {learned_kb_backend!r} (use file|firestore)"
        )
    git_provider = os.environ.get("GIT_PROVIDER", "github").strip().lower() or "github"
    if git_provider not in ("github", "gitlab"):
        raise ValueError(
            f"unknown GIT_PROVIDER: {git_provider!r} (use github|gitlab)"
        )
    app_mode = os.environ.get("APP_MODE", "webhook").strip().lower() or "webhook"
    if app_mode not in ("webhook", "socket"):
        raise ValueError(
            f"unknown APP_MODE: {app_mode!r} (use webhook|socket)"
        )
    crew_execution_mode = (
        os.environ.get("CREW_EXECUTION_MODE", "rq").strip().lower() or "rq"
    )
    if crew_execution_mode not in ("rq", "inline"):
        raise ValueError(
            f"unknown CREW_EXECUTION_MODE: {crew_execution_mode!r} (use rq|inline)"
        )

    crew_max_iter = min(max(1, _int_env("CREW_MAX_ITER", 5)), 5)
    crew_max_rpm = max(1, _int_env("CREW_MAX_RPM", 10))
    gcp_logging_default_hours = min(max(1, _int_env("GCP_LOGGING_DEFAULT_HOURS", 1)), 168)
    gcp_logging_max_entries = min(max(1, _int_env("GCP_LOGGING_MAX_ENTRIES", 25)), 50)
    firebase_sync_max_entries = min(max(1, _int_env("FIREBASE_SYNC_MAX_ENTRIES", 25)), 50)

    return Settings(
        slack_bot_token=os.environ.get("SLACK_BOT_TOKEN", ""),
        slack_app_token=os.environ.get("SLACK_APP_TOKEN", ""),
        slack_signing_secret=os.environ.get("SLACK_SIGNING_SECRET", ""),
        gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
        gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
        gemini_embedding_model=(
            os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
            or "gemini-embedding-001"
        ),
        hybrid_rag_enabled=_bool_env("HYBRID_RAG_ENABLED", True),
        rag_min_cosine=float(os.environ.get("RAG_MIN_COSINE", "0.52") or "0.52"),
        approver_slack_user_id=os.environ.get("APPROVER_SLACK_USER_ID", ""),
        client_channel_id=os.environ.get("CLIENT_CHANNEL_ID", ""),
        audit_channel_id=os.environ.get("AUDIT_CHANNEL_ID", ""),
        healthcheck_urls=_split_list(os.environ.get("HEALTHCHECK_URLS", "")),
        log_paths=_split_list(os.environ.get("LOG_PATHS", "")),
        docs_dir=os.environ.get("DOCS_DIR", "knowledge"),
        allowed_binaries=_split_list(
            os.environ.get("ALLOWED_BINARIES", "systemctl,docker")
        ),
        approvals_db_path=os.environ.get("APPROVALS_DB_PATH", "data/approvals.db"),
        audit_log_path=os.environ.get("AUDIT_LOG_PATH", "data/audit.log"),
        database_url=os.environ.get("DATABASE_URL", ""),
        db_type=db_type,
        order_table=os.environ.get("ORDER_TABLE", "orders"),
        checks_path=os.environ.get("CHECKS_PATH", "checks.yaml"),
        db_statement_timeout_ms=_int_env("DB_STATEMENT_TIMEOUT_MS", 5000),
        db_max_rows=_int_env("DB_MAX_ROWS", 100),
        redacted_columns=_split_list(
            os.environ.get(
                "REDACTED_COLUMNS",
                "email,phone,telephone,address,full_name,customer_name,employee_name,"
                "bank_account_name,bank_account_number,identity_number,npwp,"
                "customer_email,customer_phone,pin_hash",
            )
        ),
        telegram_bot_token=os.environ.get("TELEGRAM_BOT_TOKEN", ""),
        telegram_chat_id=os.environ.get("TELEGRAM_CHAT_ID", ""),
        approvals_backend=approvals_backend,
        audit_backend=audit_backend,
        gcp_project_id=os.environ.get("GCP_PROJECT_ID", ""),
        firestore_database=os.environ.get("FIRESTORE_DATABASE", "(default)") or "(default)",
        learned_checks_backend=learned_checks_backend,
        learned_kb_backend=learned_kb_backend,
        learned_kb_path=os.environ.get("LEARNED_KB_PATH", "data/learned_kb.json").strip() or "data/learned_kb.json",
        approval_token_secret=os.environ.get("APPROVAL_TOKEN_SECRET", ""),
        policies_path=os.environ.get("POLICIES_PATH", "policies.yaml"),
        deploy_command_template=os.environ.get("DEPLOY_COMMAND_TEMPLATE", ""),
        digest_enabled=_bool_env("DIGEST_ENABLED", False),
        digest_time=os.environ.get("DIGEST_TIME", "08:00"),
        digest_timezone=os.environ.get("DIGEST_TIMEZONE", "Asia/Jakarta"),
        bot_name=os.environ.get("BOT_NAME", "Support Agent"),
        slack_slash_command=os.environ.get("SLACK_SLASH_COMMAND", "/ops") or "/ops",
        redis_url=os.environ.get("REDIS_URL", ""),
        redis_queue_name=os.environ.get("REDIS_QUEUE_NAME", "ops_crew"),
        dedup_ttl_seconds=max(1, _int_env("DEDUP_TTL_SECONDS", 3600)),
        approval_ttl_seconds=max(1, _int_env("APPROVAL_TTL_SECONDS", 3600)),
        session_ttl_seconds=max(60, _int_env("SESSION_TTL_SECONDS", 86400)),
        crew_job_timeout_seconds=max(30, _int_env("CREW_JOB_TIMEOUT_SECONDS", 300)),
        ops_engine=(
            os.environ.get("OPS_ENGINE", "crew").strip().lower()
            if os.environ.get("OPS_ENGINE", "crew").strip().lower() in ("crew", "graph")
            else "crew"
        ),
        crew_enabled=_bool_env("CREW_ENABLED", False),
        unified_agent_mode=_bool_env("UNIFIED_AGENT_MODE", False),
        tool_output_max_chars=max(400, _int_env("TOOL_OUTPUT_MAX_CHARS", 2400)),
        tavily_api_key=os.environ.get("TAVILY_API_KEY", ""),
        mcp_servers_path=os.environ.get("MCP_SERVERS_PATH", "mcp_servers.yaml"),
        actors_config_path=os.environ.get("ACTORS_CONFIG_PATH", "actors.yaml"),
        default_actor_role=(
            os.environ.get("DEFAULT_ACTOR_ROLE", "admin_devops").strip().lower()
            or "admin_devops"
        ),
        chat_jwt_secret=os.environ.get("CHAT_JWT_SECRET", ""),
        internal_auth_token=os.environ.get("INTERNAL_AUTH_TOKEN", ""),
        crew_execution_mode=crew_execution_mode,
        crew_llm_model=os.environ.get("CREW_LLM_MODEL", ""),
        crew_max_iter=crew_max_iter,
        crew_max_rpm=crew_max_rpm,
        crew_max_jobs_per_hour=max(1, _int_env("CREW_MAX_JOBS_PER_HOUR", 20)),
        crew_verbose=_bool_env("CREW_VERBOSE", False),
        gcp_logging_project_id=os.environ.get("GCP_LOGGING_PROJECT_ID", ""),
        gcp_logging_default_hours=gcp_logging_default_hours,
        gcp_logging_max_entries=gcp_logging_max_entries,
        firebase_project_id=os.environ.get("FIREBASE_PROJECT_ID", ""),
        firebase_firestore_database=(
            os.environ.get("FIREBASE_FIRESTORE_DATABASE", "(default)").strip() or "(default)"
        ),
        firebase_sync_max_entries=firebase_sync_max_entries,
        git_provider=git_provider,
        git_repo=os.environ.get("GIT_REPO", ""),
        git_token=os.environ.get("GIT_TOKEN", ""),
        git_base_branch=os.environ.get("GIT_BASE_BRANCH", "main") or "main",
        git_api_base_url=os.environ.get("GIT_API_BASE_URL", ""),
        repos_path=os.environ.get("REPOS_PATH", "repos.yaml") or "repos.yaml",
        github_issue_approval_enabled=_bool_env("GITHUB_ISSUE_APPROVAL_ENABLED", True),
        github_issue_approval_channel_id=os.environ.get(
            "GITHUB_ISSUE_APPROVAL_CHANNEL_ID", ""
        ).strip(),
        github_issue_approval_ttl_seconds=max(
            60, _int_env("GITHUB_ISSUE_APPROVAL_TTL_SECONDS", 604800)
        ),
        github_issue_token=os.environ.get("GITHUB_ISSUE_TOKEN", "").strip(),
        self_engineer_cloudbuild_enabled=_bool_env("SELF_ENGINEER_CLOUDBUILD_ENABLED", False),
        telegram_webhook_secret=os.environ.get("TELEGRAM_WEBHOOK_SECRET", ""),
        approver_telegram_user_id=os.environ.get("APPROVER_TELEGRAM_USER_ID", ""),
        allowed_telegram_chat_ids=_split_list(
            os.environ.get("ALLOWED_TELEGRAM_CHAT_IDS", "")
        ),
        log_webhook_secret=os.environ.get("LOG_WEBHOOK_SECRET", ""),
        deploy_webhook_secret=os.environ.get("DEPLOY_WEBHOOK_SECRET", "").strip(),
        watch_tower_channel_id=os.environ.get("WATCH_TOWER_CHANNEL_ID", "").strip(),
        incident_channel_id=os.environ.get("INCIDENT_CHANNEL_ID", ""),
        log_alert_dedup_seconds=max(10, _int_env("LOG_ALERT_DEDUP_SECONDS", 300)),
        rca_memory_hours=max(1, _int_env("RCA_MEMORY_HOURS", 24)),
        langsmith_tracing=_bool_env("LANGSMITH_TRACING", False)
        or _bool_env("LANGCHAIN_TRACING_V2", False),
        langsmith_api_key=(
            os.environ.get("LANGSMITH_API_KEY", "").strip()
            or os.environ.get("LANGCHAIN_API_KEY", "").strip()
        ),
        langsmith_project=(
            os.environ.get("LANGSMITH_PROJECT", "").strip()
            or os.environ.get("LANGCHAIN_PROJECT", "").strip()
            or "ai-agent-gcp"
        ),
        langsmith_endpoint=os.environ.get("LANGSMITH_ENDPOINT", "").strip(),
        devops_channel_id=os.environ.get("DEVOPS_CHANNEL_ID", "").strip(),
        gcp_region=os.environ.get("GCP_REGION", "asia-southeast2").strip() or "asia-southeast2",
        gcp_cloud_run_services=_split_list(os.environ.get("GCP_CLOUD_RUN_SERVICES", "")),
        gcp_cloud_sql_instance=os.environ.get("GCP_CLOUD_SQL_INSTANCE", "").strip(),
        gcp_redis_vm_name=os.environ.get("GCP_REDIS_VM_NAME", "").strip(),
        devops_metrics_window_minutes=min(
            max(5, _int_env("DEVOPS_METRICS_WINDOW_MINUTES", 60)), 1440
        ),
        devops_deploy_correlation_hours=min(
            max(1, _int_env("DEVOPS_DEPLOY_CORRELATION_HOURS", 2)), 48
        ),
        gcp_billing_bq_table=os.environ.get("GCP_BILLING_BQ_TABLE", "").strip(),
        gcp_billing_bq_project=os.environ.get("GCP_BILLING_BQ_PROJECT", "").strip(),
        gcp_billing_max_bytes_billed=max(
            10_000_000, _int_env("GCP_BILLING_MAX_BYTES_BILLED", 200_000_000)
        ),
        gcp_monthly_budget=float(os.environ.get("GCP_MONTHLY_BUDGET", "0") or "0"),
        ai_daily_budget_usd=float(os.environ.get("AI_DAILY_BUDGET_USD", "5.0") or "5.0"),
        approver_name=os.environ.get("APPROVER_NAME", "Approver").strip() or "Approver",
        app_mode=app_mode,
    )


_CONFIG: Settings | None = None


def get_config() -> Settings:
    """Return the cached settings, loading them on first use."""
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = load_config()
    return _CONFIG


def reset_config() -> None:
    """Drop the cached settings (used by tests)."""
    global _CONFIG
    _CONFIG = None


REQUIRED_VARS = (
    "SLACK_BOT_TOKEN",
    "SLACK_APP_TOKEN",
    "SLACK_SIGNING_SECRET",
    "GEMINI_API_KEY",
    "APPROVER_SLACK_USER_ID",
    "CLIENT_CHANNEL_ID",
)


def missing_required(settings: Settings) -> list[str]:
    """Names of required settings that are still empty."""
    mapping = {
        "SLACK_BOT_TOKEN": settings.slack_bot_token,
        "SLACK_APP_TOKEN": settings.slack_app_token,
        "SLACK_SIGNING_SECRET": settings.slack_signing_secret,
        "GEMINI_API_KEY": settings.gemini_api_key,
        "APPROVER_SLACK_USER_ID": settings.approver_slack_user_id,
        "CLIENT_CHANNEL_ID": settings.client_channel_id,
    }
    return [name for name, value in mapping.items() if not value]
