"""Lazy tool registry and output compaction for small-context agent turns.

Keeps LLM context compact by:
1. Sending only a small set of *core* tool schemas initially plus ``discover_tools``.
2. Loading extended / MCP tool schemas on-demand when ``discover_tools`` is called.
3. Clipping oversized tool outputs before they enter the conversation history.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from .actor import ActorContext, filter_tools_for_actor, is_tool_allowed_for_actor

# Compact core tools always available in unified agent turns without discovery.
CORE_TOOL_NAMES = frozenset({
    "answer_from_docs",
    "healthcheck",
    "lookup_order",
    "create_reminder",
    "log_task",
    "discover_tools",
})

DISCOVER_TOOLS_SCHEMA: dict[str, Any] = {
    "name": "discover_tools",
    "description": (
        "Search and load additional specialized tools (DB checks, logs, Firebase sync, "
        "error summaries, proposal actions, or MCP tools) when core tools are not enough."
    ),
    "args": {
        "query": "short keywords describing the capability needed, e.g. 'firebase sync', 'logs', 'restart', 'order fraud'",
    },
}

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))


def clip_tool_result(result: Any, max_chars: int = 2400) -> Any:
    """Compact oversized tool results so they do not bloat the LLM context.

    Preserves structure for dicts/lists while truncating long strings or
    trimming oversized lists when the serialized JSON exceeds *max_chars*.
    """
    if max_chars <= 0:
        return result

    try:
        serialized = json.dumps(result, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        serialized = str(result)

    if len(serialized) <= max_chars:
        return result

    if isinstance(result, str):
        return result[: max(0, max_chars - 16)] + "... [truncated]"

    if isinstance(result, list):
        kept: list[Any] = []
        budget = max(200, max_chars - 120)
        used = 2
        for item in result:
            clipped_item = clip_tool_result(item, max_chars=max(200, max_chars // 3))
            piece = json.dumps(clipped_item, ensure_ascii=False, default=str)
            if used + len(piece) + 2 > budget and kept:
                break
            kept.append(clipped_item)
            used += len(piece) + 2
        omitted = len(result) - len(kept)
        if omitted > 0:
            kept.append({"_truncated": f"{omitted} more item(s) omitted"})
        return kept

    if isinstance(result, dict):
        compacted: dict[str, Any] = {}
        # Prioritize short scalar metadata first, then clip large fields.
        per_field_cap = max(240, max_chars // max(1, min(len(result), 4)))
        for k, v in result.items():
            compacted[k] = clip_tool_result(v, max_chars=per_field_cap)
        re_serialized = json.dumps(compacted, ensure_ascii=False, default=str)
        if len(re_serialized) <= max_chars:
            return compacted
        # Final fallback: keep compact summary string if dict is still too large.
        return {
            "_truncated": True,
            "preview": re_serialized[: max(0, max_chars - 40)] + "... [truncated]",
        }

    return str(result)[: max(0, max_chars - 16)] + "... [truncated]"


class ToolRegistry:
    """Manages core, extended, and external (e.g. MCP) tools with lazy discovery."""

    def __init__(self, core_names: frozenset[str] | set[str] | None = None):
        self.core_names: set[str] = set(core_names or CORE_TOOL_NAMES)
        self._external_schemas: dict[str, dict[str, Any]] = {}
        self._external_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
        self._external_roles: dict[str, set[str] | None] = {}

    def register_external_tool(
        self,
        schema: dict[str, Any],
        handler: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        core: bool = False,
        allowed_roles: set[str] | None = None,
    ) -> None:
        """Register an external tool (e.g. from an MCP client or search plugin)."""
        name = str(schema.get("name") or "").strip()
        if not name:
            raise ValueError("external tool schema must include a non-empty 'name'")
        self._external_schemas[name] = dict(schema)
        self._external_handlers[name] = handler
        self._external_roles[name] = set(allowed_roles) if allowed_roles is not None else None
        if core:
            self.core_names.add(name)

    def has_external_tool(self, name: str) -> bool:
        return name in self._external_handlers

    def execute_external_tool(
        self,
        name: str,
        args: dict[str, Any],
        actor: ActorContext | None = None,
    ) -> dict[str, Any]:
        if name not in self._external_handlers:
            return {"error": f"unknown external tool {name!r}"}
        allowed = self._external_roles.get(name)
        if actor is not None and allowed is not None and actor.role not in allowed:
            raise PermissionError(
                f"role {actor.role!r} is not permitted to use external tool {name!r}"
            )
        return self._external_handlers[name](dict(args or {}))

    def _all_candidate_schemas(
        self,
        base_schemas: list[dict[str, Any]] | None,
        actor: ActorContext | None,
    ) -> list[dict[str, Any]]:
        combined: list[dict[str, Any]] = []
        seen: set[str] = set()
        for schema in base_schemas or []:
            name = schema.get("name", "")
            if name and name not in seen and is_tool_allowed_for_actor(name, actor):
                seen.add(name)
                combined.append(schema)
        for name, schema in self._external_schemas.items():
            if name in seen:
                continue
            allowed = self._external_roles.get(name)
            if actor is not None and allowed is not None and actor.role not in allowed:
                continue
            if actor is not None and allowed is None and not is_tool_allowed_for_actor(name, actor):
                # External tools without explicit allowed_roles follow role policy
                # (admin_devops wildcard allows all; others require explicit role allow).
                continue
            seen.add(name)
            combined.append(schema)
        return combined

    def get_initial_schemas(
        self,
        actor: ActorContext | None = None,
        base_schemas: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Return compact initial schemas (core tools + discover_tools if needed)."""
        candidates = self._all_candidate_schemas(base_schemas, actor)
        core = [s for s in candidates if s.get("name") in self.core_names]
        extended_exists = any(s.get("name") not in self.core_names for s in candidates)
        if extended_exists and all(s.get("name") != "discover_tools" for s in core):
            if is_tool_allowed_for_actor("discover_tools", actor):
                core.append(DISCOVER_TOOLS_SCHEMA)
        return filter_tools_for_actor(core, actor)

    def get_active_schemas(
        self,
        active_names: set[str],
        actor: ActorContext | None = None,
        base_schemas: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Return core + discovered tools currently active in this turn."""
        wanted = set(self.core_names) | set(active_names)
        candidates = self._all_candidate_schemas(base_schemas, actor)
        selected = [s for s in candidates if s.get("name") in wanted]
        if any(s.get("name") not in wanted for s in candidates):
            if is_tool_allowed_for_actor("discover_tools", actor) and all(
                s.get("name") != "discover_tools" for s in selected
            ):
                selected.append(DISCOVER_TOOLS_SCHEMA)
        return selected

    def discover_tools(
        self,
        query: str,
        actor: ActorContext | None = None,
        base_schemas: list[dict[str, Any]] | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Find extended/external tools matching *query* and return compact descriptors."""
        candidates = [
            s
            for s in self._all_candidate_schemas(base_schemas, actor)
            if s.get("name") not in self.core_names
        ]
        if not candidates:
            return {"found": False, "tools": [], "message": "No additional tools available for your role."}

        q_tokens = _tokenize(query)
        scored: list[tuple[int, dict[str, Any]]] = []
        for schema in candidates:
            haystack = " ".join([
                str(schema.get("name", "")),
                str(schema.get("description", "")),
                json.dumps(schema.get("args", {}), ensure_ascii=False),
            ])
            h_tokens = _tokenize(haystack)
            score = len(q_tokens & h_tokens) if q_tokens else 1
            if query and query.strip().lower() in haystack.lower():
                score += 3
            if score > 0:
                scored.append((score, schema))

        scored.sort(key=lambda pair: (-pair[0], pair[1].get("name", "")))
        matches = [s for _, s in scored[: max(1, limit)]]
        if not matches and not q_tokens:
            matches = candidates[: max(1, limit)]

        return {
            "found": bool(matches),
            "tools": [
                {
                    "name": s.get("name"),
                    "description": s.get("description", ""),
                    "args": s.get("args", {}),
                }
                for s in matches
            ],
        }
