"""Optional LangSmith-compatible tracing & observability wrapper.

Zero-overhead when disabled or when ``langsmith`` is not installed:
- Enable in production by installing ``langsmith`` and setting:
  ``LANGSMITH_TRACING=true``, ``LANGSMITH_API_KEY=...``,
  ``LANGSMITH_PROJECT=ai-agent-gcp``.
- When disabled (default for local dev & unit tests), ``@traceable`` executes
  the wrapped function directly without network calls or extra dependencies.
- Also supports an in-process span hook (:func:`set_span_recorder`) for local
  diagnostics and unit tests.
"""

from __future__ import annotations

import functools
import os
import time
from typing import Any, Callable

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_SPAN_RECORDER: Callable[[dict[str, Any]], None] | None = None


def _env_truthy(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in _TRUTHY


def is_tracing_enabled() -> bool:
    """Return True when LangSmith tracing env flags + API key are active."""
    enabled = _env_truthy("LANGSMITH_TRACING") or _env_truthy("LANGCHAIN_TRACING_V2")
    if not enabled:
        return False
    api_key = (
        os.environ.get("LANGSMITH_API_KEY")
        or os.environ.get("LANGCHAIN_API_KEY")
        or ""
    ).strip()
    return bool(api_key)


def configure_tracing(settings) -> bool:
    """Propagate tracing settings from :class:`config.Settings` into ``os.environ``.

    Returns True if tracing is active after configuration.
    """
    if settings is None:
        return is_tracing_enabled()
    if getattr(settings, "langsmith_tracing", False):
        os.environ.setdefault("LANGSMITH_TRACING", "true")
    api_key = str(getattr(settings, "langsmith_api_key", "") or "").strip()
    if api_key:
        os.environ.setdefault("LANGSMITH_API_KEY", api_key)
    project = str(getattr(settings, "langsmith_project", "") or "").strip()
    if project:
        os.environ.setdefault("LANGSMITH_PROJECT", project)
    endpoint = str(getattr(settings, "langsmith_endpoint", "") or "").strip()
    if endpoint:
        os.environ.setdefault("LANGSMITH_ENDPOINT", endpoint)
    return is_tracing_enabled()


def set_span_recorder(recorder: Callable[[dict[str, Any]], None] | None) -> None:
    """Register (or clear) an optional in-process span recorder callback."""
    global _SPAN_RECORDER
    _SPAN_RECORDER = recorder


def get_span_recorder() -> Callable[[dict[str, Any]], None] | None:
    return _SPAN_RECORDER


def _load_langsmith_traceable():
    try:
        from langsmith import traceable as ls_traceable  # type: ignore[import-not-found]

        return ls_traceable
    except Exception:  # noqa: BLE001 - optional dependency
        return None


def traceable(
    name: str | None = None,
    *,
    run_type: str = "chain",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
):
    """Decorate a function with LangSmith tracing when enabled, else no-op.

    Safe to import and apply anywhere even when ``langsmith`` is not installed.
    """

    def decorator(fn: Callable):
        span_name = name or getattr(fn, "__qualname__", None) or getattr(fn, "__name__", "span")
        cached_ls_wrapped: dict[str, Callable | None] = {"fn": None}

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            recorder = _SPAN_RECORDER
            ls_active = is_tracing_enabled()

            target = fn
            if ls_active:
                if cached_ls_wrapped["fn"] is None:
                    ls_dec = _load_langsmith_traceable()
                    if ls_dec is not None:
                        ls_kwargs: dict[str, Any] = {
                            "name": span_name,
                            "run_type": run_type,
                        }
                        if tags:
                            ls_kwargs["tags"] = list(tags)
                        if metadata:
                            ls_kwargs["metadata"] = dict(metadata)
                        cached_ls_wrapped["fn"] = ls_dec(**ls_kwargs)(fn)
                if cached_ls_wrapped["fn"] is not None:
                    target = cached_ls_wrapped["fn"]

            if recorder is None:
                return target(*args, **kwargs)

            started = time.monotonic()
            error_text = ""
            try:
                return target(*args, **kwargs)
            except Exception as exc:
                error_text = str(exc)
                raise
            finally:
                latency_ms = round((time.monotonic() - started) * 1000)
                try:
                    recorder(
                        {
                            "name": span_name,
                            "run_type": run_type,
                            "tags": list(tags or []),
                            "metadata": dict(metadata or {}),
                            "latency_ms": latency_ms,
                            "ok": not bool(error_text),
                            "error": error_text or None,
                        }
                    )
                except Exception:  # noqa: BLE001 - tracing must never crash app
                    pass

        return wrapper

    return decorator
