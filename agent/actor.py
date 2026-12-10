"""Actor identity, role policies, and tenant-scope enforcement.

Access control is enforced deterministically in Python code before the LLM sees
tool schemas and again when a tool executes — never via prompt instructions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

VALID_ROLES = frozenset({"customer", "outlet", "admin_ho", "admin_devops"})

# Tools visible to each role. "admin_devops" has wildcard ("*") access.
ROLE_TOOL_ALLOWLIST: dict[str, frozenset[str] | str] = {
    "customer": frozenset({
        "answer_from_docs",
        "lookup_order",
        "discover_tools",
    }),
    "outlet": frozenset({
        "answer_from_docs",
        "lookup_order",
        "check_order",
        "check_firebase_sync",
        "web_search",
        "create_reminder",
        "log_task",
        "discover_tools",
    }),
    "admin_ho": frozenset({
        "answer_from_docs",
        "lookup_order",
        "check_order",
        "list_db_tables",
        "describe_db_table",
        "query_readonly_sql",
        "check_firebase_sync",
        "get_error_summary",
        "web_search",
        "create_reminder",
        "log_task",
        "discover_tools",
    }),
    "admin_devops": "*",
}

_ROLE_LABELS: dict[str, str] = {
    "customer": "Customer (end-user, only own order & public docs)",
    "outlet": "Outlet staff (scoped to assigned outlet_id)",
    "admin_ho": "Head Office admin (cross-outlet read-only operations)",
    "admin_devops": "DevOps / Platform admin (full diagnostics & proposal tools)",
}


@dataclass(frozen=True)
class ActorContext:
    """Verified identity of the user making a request."""

    user_id: str
    role: str = "admin_devops"
    tenant_id: str | None = None
    channel: str = "slack"
    display_name: str = ""

    def __post_init__(self) -> None:
        normalized = (self.role or "").strip().lower()
        if normalized not in VALID_ROLES:
            raise ValueError(
                f"invalid actor role {self.role!r}; expected one of {sorted(VALID_ROLES)}"
            )
        object.__setattr__(self, "role", normalized)
        if self.tenant_id is not None:
            cleaned_tenant = str(self.tenant_id).strip() or None
            object.__setattr__(self, "tenant_id", cleaned_tenant)

    def is_tenant_scoped(self) -> bool:
        """True for roles restricted to a single customer or outlet."""
        return self.role in {"customer", "outlet"}

    def prompt_summary(self) -> str:
        """Compact 1-2 line context note for the system prompt."""
        desc = _ROLE_LABELS.get(self.role, self.role)
        tenant_note = f" | tenant_id={self.tenant_id}" if self.tenant_id else ""
        return f"Current actor: role={self.role} ({desc}){tenant_note}."

    def memory_namespace(self, thread_key: str) -> str:
        """Isolate thread memory by role and tenant when scoped."""
        if self.is_tenant_scoped() or self.tenant_id:
            tenant = self.tenant_id or "unscoped"
            return f"{self.role}:{tenant}:{thread_key}"
        return thread_key


def is_tool_allowed_for_actor(tool_name: str, actor: ActorContext | None) -> bool:
    """Return True if *actor* is permitted to see and invoke *tool_name*."""
    if actor is None:
        return True
    policy = ROLE_TOOL_ALLOWLIST.get(actor.role)
    if policy == "*":
        return True
    if policy is None:
        return False
    return tool_name in policy


def filter_tools_for_actor(
    schemas: list[dict[str, Any]],
    actor: ActorContext | None,
) -> list[dict[str, Any]]:
    """Filter a list of tool schemas to those permitted for *actor*."""
    if actor is None:
        return list(schemas)
    return [s for s in schemas if is_tool_allowed_for_actor(s.get("name", ""), actor)]


def enforce_actor_scope(
    tool_name: str,
    tool_args: dict[str, Any] | None,
    actor: ActorContext | None,
) -> dict[str, Any]:
    """Validate role permission and enforce tenant-level argument overrides.

    Raises PermissionError when the actor is not allowed to call *tool_name* or
    when a tenant-scoped actor lacks a verified ``tenant_id`` for a scoped tool.
    """
    args = dict(tool_args or {})
    if actor is None:
        return args

    if not is_tool_allowed_for_actor(tool_name, actor):
        raise PermissionError(
            f"role {actor.role!r} is not permitted to use tool {tool_name!r}"
        )

    if tool_name == "answer_from_docs":
        args["_actor_role"] = actor.role

    if actor.role == "outlet":
        if tool_name in {
            "check_firebase_sync",
            "lookup_order",
            "check_order",
        }:
            if not actor.tenant_id:
                raise PermissionError(
                    f"outlet actor requires a verified tenant_id (outlet_id) for {tool_name}"
                )
            if tool_name == "check_firebase_sync":
                # Never trust an LLM-supplied outlet_id for an outlet-scoped user.
                args["outlet_id"] = actor.tenant_id
            else:
                args["_actor_outlet_id"] = actor.tenant_id

    if actor.role == "customer":
        if tool_name in {"lookup_order", "check_order"}:
            if not actor.tenant_id:
                raise PermissionError(
                    f"customer actor requires a verified tenant_id (customer_id) for {tool_name}"
                )
            args["_actor_customer_id"] = actor.tenant_id

    return args


def resolve_actor(
    user_id: str,
    channel_id: str = "",
    *,
    role: str | None = None,
    tenant_id: str | None = None,
    channel: str = "slack",
    default_role: str = "admin_devops",
) -> ActorContext:
    """Build an ActorContext from explicit role/tenant or safe default."""
    chosen_role = (role or default_role).strip().lower()
    return ActorContext(
        user_id=str(user_id or "").strip() or "unknown",
        role=chosen_role,
        tenant_id=tenant_id,
        channel=channel or "slack",
    )


def load_actors_config(path: str = "actors.yaml") -> dict[str, Any]:
    """Load optional user/channel -> {role, tenant_id} mapping from YAML."""
    import os
    import yaml

    if not path or not os.path.exists(path):
        return {"users": {}, "channels": {}}
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"actors config {path!r} must be a YAML mapping")
    users = data.get("users") or {}
    channels = data.get("channels") or {}
    if not isinstance(users, dict) or not isinstance(channels, dict):
        raise ValueError(f"actors config {path!r}: 'users' and 'channels' must be mappings")
    return {"users": users, "channels": channels}


def resolve_actor_for_event(
    user_id: str,
    channel_id: str,
    settings: Any = None,
    *,
    actors_config: dict[str, Any] | None = None,
    channel: str = "slack",
) -> ActorContext:
    """Resolve an ActorContext from actors config, DevOps channel IDs, or default role.

    Priority:
    1. Explicit user mapping in ``actors_config["users"][user_id]``
    2. Explicit channel mapping in ``actors_config["channels"][channel_id]``
    3. Internal DevOps / Incident channel IDs in *settings* -> ``admin_devops``
    4. ``settings.default_actor_role`` (defaults to ``admin_devops`` for backward compatibility)
    """
    cfg = actors_config if actors_config is not None else {"users": {}, "channels": {}}
    user_entry = (cfg.get("users") or {}).get(user_id)
    if isinstance(user_entry, dict) and user_entry.get("role"):
        return resolve_actor(
            user_id,
            channel_id,
            role=user_entry.get("role"),
            tenant_id=user_entry.get("tenant_id"),
            channel=channel,
        )

    chan_entry = (cfg.get("channels") or {}).get(channel_id)
    if isinstance(chan_entry, dict) and chan_entry.get("role"):
        return resolve_actor(
            user_id,
            channel_id,
            role=chan_entry.get("role"),
            tenant_id=chan_entry.get("tenant_id"),
            channel=channel,
        )

    if settings is not None:
        devops_ids = {
            str(getattr(settings, "devops_channel_id", "") or "").strip(),
            str(getattr(settings, "incident_channel_id", "") or "").strip(),
        } - {""}
        if channel_id and channel_id in devops_ids:
            return resolve_actor(user_id, channel_id, role="admin_devops", channel=channel)

    default_role = str(getattr(settings, "default_actor_role", "admin_devops") or "admin_devops")
    return resolve_actor(user_id, channel_id, role=default_role, channel=channel)
