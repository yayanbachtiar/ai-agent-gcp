"""Cloud Run FastAPI HTTP entrypoint for Slack and Telegram webhooks.

Fast ingestion:
- Validates signatures/secrets and deduplicates event IDs in Redis.
- Dispatches simple Q&A to FastAPI BackgroundTasks (existing RAG/KB pipeline).
- Enqueues deep CrewAI incident investigations & follow-up replies to Redis RQ
  (or executes inline in BackgroundTasks when CREW_EXECUTION_MODE=inline).
- Always returns ``200 OK`` within <3 seconds to satisfy Slack/Telegram timeouts.
"""

from agent.tracing import configure_tracing
from agent.webhooks import WebhookRouter
from config import get_config

try:  # Allow offline imports when fastapi is not installed in a minimal venv.
    from fastapi import BackgroundTasks, FastAPI, Request
    from fastapi.responses import JSONResponse
except ImportError:  # pragma: no cover
    BackgroundTasks = None  # type: ignore[assignment]
    FastAPI = None  # type: ignore[assignment]
    Request = None  # type: ignore[assignment]
    JSONResponse = None  # type: ignore[assignment]


def create_api(settings=None, router: WebhookRouter | None = None):
    """Build the FastAPI application (dependencies injectable for tests)."""
    if FastAPI is None:
        raise RuntimeError("fastapi is not installed")

    cfg = settings or get_config()
    configure_tracing(cfg)
    hook_router = router or WebhookRouter(cfg)
    app = FastAPI(title="GCP AI Ops & KB Assistant", version="4.0.0")

    def _health_payload():
        redis_ok = (
            hook_router.state_store.ping()
            if hook_router.state_store is not None
            else None
        )
        return {
            "ok": True,
            "crew_enabled": cfg.crew_enabled,
            "crew_execution_mode": cfg.crew_execution_mode,
            "redis": redis_ok,
        }

    @app.get("/health")
    @app.get("/healthz")
    async def health():
        return _health_payload()

    @app.post("/webhooks/slack/events")
    async def slack_events(request: Request, background_tasks: BackgroundTasks):
        raw_body = await request.body()
        status, body = hook_router.handle_slack_event(
            dict(request.headers), raw_body, background_tasks.add_task
        )
        return JSONResponse(content=body, status_code=status)

    @app.post("/webhooks/slack/commands")
    async def slack_commands(request: Request, background_tasks: BackgroundTasks):
        raw_body = await request.body()
        status, body = hook_router.handle_slack_command(
            dict(request.headers), raw_body, background_tasks.add_task
        )
        return JSONResponse(content=body, status_code=status)

    @app.post("/webhooks/slack/interactions")
    async def slack_interactions(request: Request, background_tasks: BackgroundTasks):
        raw_body = await request.body()
        status, body = hook_router.handle_slack_interaction(
            dict(request.headers), raw_body, background_tasks.add_task
        )
        return JSONResponse(content=body, status_code=status)

    @app.post("/webhooks/telegram")
    async def telegram_webhook(request: Request, background_tasks: BackgroundTasks):
        try:
            update = await request.json()
        except Exception:  # noqa: BLE001
            return JSONResponse(content={"ok": False, "error": "invalid JSON"}, status_code=400)
        status, body = hook_router.handle_telegram_update(
            dict(request.headers), update, background_tasks.add_task
        )
        return JSONResponse(content=body, status_code=status)

    @app.post("/webhooks/logs")
    async def log_alert_webhook(request: Request, background_tasks: BackgroundTasks):
        try:
            payload = await request.json()
        except Exception:  # noqa: BLE001
            return JSONResponse(content={"ok": False, "error": "invalid JSON"}, status_code=400)
        query_token = request.query_params.get("token", "")
        status, body = hook_router.handle_log_alert(
            dict(request.headers),
            payload,
            background_tasks.add_task,
            query_token=query_token,
        )
        return JSONResponse(content=body, status_code=status)

    @app.post("/webhooks/deploy-notify")
    async def deploy_notify_webhook(request: Request, background_tasks: BackgroundTasks):
        try:
            payload = await request.json()
        except Exception:  # noqa: BLE001
            return JSONResponse(content={"ok": False, "error": "invalid JSON"}, status_code=400)
        query_token = request.query_params.get("token", "")
        status, body = hook_router.handle_deploy_notify(
            dict(request.headers),
            payload,
            background_tasks.add_task,
            query_token=query_token,
        )
        return JSONResponse(content=body, status_code=status)

    @app.post("/api/chat")
    async def api_chat(request: Request):
        """Authenticated HTTP chat endpoint for Outlet, HO, Customer, and DevOps apps."""
        from agent.auth import AuthError, verify_actor_jwt
        from app import run_agent_turn

        secret = str(getattr(cfg, "chat_jwt_secret", "") or "").strip()
        if not secret:
            return JSONResponse(
                content={"ok": False, "error": "chat API is not configured (CHAT_JWT_SECRET is empty)"},
                status_code=503,
            )

        auth_header = request.headers.get("authorization") or request.headers.get("Authorization") or ""
        try:
            actor = verify_actor_jwt(auth_header, secret)
        except AuthError as exc:
            return JSONResponse(content={"ok": False, "error": str(exc)}, status_code=401)

        try:
            payload = await request.json()
        except Exception:  # noqa: BLE001
            return JSONResponse(content={"ok": False, "error": "invalid JSON"}, status_code=400)

        message = str((payload or {}).get("message") or "").strip()
        if not message:
            return JSONResponse(content={"ok": False, "error": "message is required"}, status_code=400)

        thread_id = str((payload or {}).get("thread_id") or f"http:{actor.user_id}").strip()
        channel_id = f"http:{actor.role}"
        try:
            reply = run_agent_turn(
                message,
                thread_id,
                actor.user_id,
                channel_id,
                hook_router._get_llm(),
                hook_router.approval_store,
                hook_router.memory,
                cfg,
                audit_sink=hook_router.audit_sink,
                actor=actor,
                tool_registry=hook_router._get_tool_registry(),
            )
        except Exception as exc:  # noqa: BLE001
            return JSONResponse(content={"ok": False, "error": str(exc)}, status_code=500)

        return JSONResponse(
            content={
                "ok": True,
                "reply": reply,
                "thread_id": thread_id,
                "actor": {
                    "user_id": actor.user_id,
                    "role": actor.role,
                    "tenant_id": actor.tenant_id,
                },
            },
            status_code=200,
        )

    return app


api = create_api() if FastAPI is not None else None
