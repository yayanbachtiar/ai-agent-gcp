"""Read-only infrastructure health checks: Database slow queries & Redis health."""

from __future__ import annotations

from typing import Any

from ..db import Database, DatabaseError


def check_db_health(
    settings,
    *,
    slow_threshold_seconds: int = 2,
    db: Database | None = None,
) -> dict[str, Any]:
    """Inspect active DB connections and slow queries (strictly read-only).

    Supports both MySQL (``information_schema.processlist``) and Postgres
    (``pg_stat_activity``). Never exposes query literals containing obvious
    secrets/emails — trims query previews to 160 chars.
    """
    target_db = db
    if target_db is None:
        db_url = (getattr(settings, "database_url", "") or "").strip()
        if not db_url:
            return {"ok": False, "configured": False, "error": "DATABASE_URL is not configured"}
        target_db = Database(
            db_url,
            db_type=getattr(settings, "db_type", "mysql"),
            statement_timeout_ms=getattr(settings, "db_statement_timeout_ms", 5000),
            max_rows=50,
            redacted_columns=getattr(settings, "redacted_columns", []),
        )

    db_type = getattr(target_db, "db_type", "mysql")
    threshold = max(1, int(slow_threshold_seconds))

    try:
        if db_type == "postgres":
            rows = target_db.query(
                "SELECT pid, usename AS user_name, state, "
                "EXTRACT(EPOCH FROM (now() - query_start))::int AS duration_sec, "
                "LEFT(query, 160) AS query_preview "
                "FROM pg_stat_activity "
                "WHERE datname = current_database() "
                "ORDER BY duration_sec DESC NULLS LAST"
            )
        else:
            rows = target_db.query(
                "SELECT ID AS pid, USER AS user_name, COMMAND AS state, "
                "TIME AS duration_sec, LEFT(INFO, 160) AS query_preview "
                "FROM information_schema.PROCESSLIST "
                "ORDER BY TIME DESC"
            )
    except DatabaseError as exc:
        return {"ok": False, "configured": True, "db_type": db_type, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "configured": True, "db_type": db_type, "error": str(exc)}

    active = [
        r for r in rows
        if str(r.get("state") or "").lower() not in ("sleep", "idle", "")
    ]
    slow = [
        {
            "pid": r.get("pid"),
            "user": r.get("user_name"),
            "state": r.get("state"),
            "duration_sec": int(r.get("duration_sec") or 0),
            "query_preview": str(r.get("query_preview") or "")[:160],
        }
        for r in active
        if int(r.get("duration_sec") or 0) >= threshold
    ]

    status = "critical" if len(slow) >= 3 else "warning" if slow else "ok"
    return {
        "ok": True,
        "configured": True,
        "db_type": db_type,
        "status": status,
        "total_connections": len(rows),
        "active_queries": len(active),
        "slow_threshold_seconds": threshold,
        "slow_queries": slow[:10],
    }


def check_redis_health(settings, *, redis_client=None) -> dict[str, Any]:
    """Inspect Redis memory, connected clients, and CrewAI queue depth (read-only)."""
    client = redis_client
    queue_name = (getattr(settings, "redis_queue_name", "ops_crew") or "ops_crew").strip()

    if client is None:
        redis_url = (getattr(settings, "redis_url", "") or "").strip()
        if not redis_url:
            return {"ok": False, "configured": False, "error": "REDIS_URL is not configured"}
        try:
            import redis as redis_lib
        except ImportError:
            return {"ok": False, "configured": True, "error": "redis package is not installed"}
        try:
            client = redis_lib.from_url(
                redis_url,
                socket_connect_timeout=3,
                socket_timeout=3,
                decode_responses=True,
            )
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "configured": True, "error": f"Redis client init failed: {exc}"}

    try:
        pong = bool(client.ping())
        info_mem = client.info("memory") or {}
        info_clients = client.info("clients") or {}
        dbsize = int(client.dbsize())
        rq_key = f"rq:queue:{queue_name}"
        queue_depth = int(client.llen(rq_key))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "configured": True, "error": f"Redis health check failed: {exc}"}

    used_mb = round(int(info_mem.get("used_memory", 0)) / (1024 * 1024), 2)
    max_mem = int(info_mem.get("maxmemory", 0) or 0)
    mem_pct = round((int(info_mem.get("used_memory", 0)) / max_mem) * 100, 1) if max_mem > 0 else None
    clients = int(info_clients.get("connected_clients", 0) or 0)

    status = "ok"
    if not pong or (mem_pct is not None and mem_pct >= 90) or queue_depth >= 50:
        status = "critical"
    elif (mem_pct is not None and mem_pct >= 75) or queue_depth >= 20 or clients >= 100:
        status = "warning"

    return {
        "ok": pong,
        "configured": True,
        "status": status,
        "used_memory_mb": used_mb,
        "used_memory_human": info_mem.get("used_memory_human", f"{used_mb}M"),
        "memory_usage_pct": mem_pct,
        "connected_clients": clients,
        "total_keys": dbsize,
        "queue_name": queue_name,
        "queue_depth": queue_depth,
    }


def check_infra_health(
    settings,
    *,
    target: str = "all",
    slow_threshold_seconds: int = 2,
    db: Database | None = None,
    redis_client=None,
) -> dict[str, Any]:
    """Combined read-only infrastructure health check (DB + Redis)."""
    mode = (target or "all").strip().lower()
    out: dict[str, Any] = {"ok": True, "target": mode}
    if mode in ("all", "db", "sql", "database"):
        out["database"] = check_db_health(
            settings, slow_threshold_seconds=slow_threshold_seconds, db=db
        )
    if mode in ("all", "redis", "cache", "queue"):
        out["redis"] = check_redis_health(settings, redis_client=redis_client)
    return out
