"""Per-service approval policies (Phase 3).

``policies.yaml`` maps a service name to the proposal types the agent may
raise for it. ``propose_*`` validates service + action against this file
and refuses anything not listed, with a clear message.

- Missing file: returns None, which means "allow the existing default
  behaviour" — the current flow keeps working without a policy file.
- Malformed file: raises ValueError at load time (fail loudly on a config
  error rather than silently allowing everything).
- The special service ``"*"`` governs ``run_command`` proposals, which
  are not tied to one service. When ``"*"`` is absent, run_command stays
  allowed (it is still approval-gated by a human before anything runs).
"""

from __future__ import annotations

import os

import yaml

DEFAULT_PATH = "policies.yaml"

# Proposal types a policy entry may allow.
ACTION_NAMES = ("restart", "deploy", "rollback", "scale", "run_command")

# Supported execution platforms for a service entry.
PLATFORMS = ("systemd", "cloud_run")


def _parse_bounds(raw, field_name: str, service: str, path: str) -> tuple[int, int] | None:
    if raw is None:
        return None
    if (
        not isinstance(raw, list)
        or len(raw) != 2
        or not all(isinstance(v, int) and not isinstance(v, bool) for v in raw)
        or raw[0] < 0
        or raw[1] < raw[0]
    ):
        raise ValueError(
            f"policies file {path!r}: service {service!r} has invalid '{field_name}' "
            f"(expected [min, max] non-negative ints with min <= max)"
        )
    return (raw[0], raw[1])


def load_policies(path: str = DEFAULT_PATH) -> dict | None:
    """Load the policy map from *path*.

    Returns ``{service: {"actions": [...], "notes": str, ...}}`` or None when
    the file does not exist.
    """
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"policies file {path!r} must contain a mapping")
    services = data.get("services", {})
    if not isinstance(services, dict):
        raise ValueError(f"policies file {path!r}: 'services' must be a mapping")
    policies: dict[str, dict] = {}
    for service, entry in services.items():
        if not isinstance(entry, dict):
            raise ValueError(f"policies file {path!r}: service {service!r} must be a mapping")
        actions = entry.get("actions", [])
        if not isinstance(actions, list) or any(a not in ACTION_NAMES for a in actions):
            raise ValueError(
                f"policies file {path!r}: service {service!r} has invalid "
                f"'actions' (allowed: {', '.join(ACTION_NAMES)})"
            )
        platform = str(entry.get("platform", "systemd") or "systemd").strip().lower()
        if platform not in PLATFORMS:
            raise ValueError(
                f"policies file {path!r}: service {service!r} has invalid "
                f"'platform' {platform!r} (allowed: {', '.join(PLATFORMS)})"
            )
        policies[str(service)] = {
            "actions": list(actions),
            "notes": str(entry.get("notes", "")),
            "platform": platform,
            "region": str(entry.get("region", "") or "").strip(),
            "environment": str(entry.get("environment", "production") or "production").strip(),
            "repo": str(entry.get("repo", "") or "").strip(),
            "cloudbuild_trigger": str(entry.get("cloudbuild_trigger", "") or "").strip(),
            "min_instances_bounds": _parse_bounds(
                entry.get("min_instances_bounds"), "min_instances_bounds", str(service), path
            ),
            "max_instances_bounds": _parse_bounds(
                entry.get("max_instances_bounds"), "max_instances_bounds", str(service), path
            ),
        }
    return policies


def get_service_policy(policies: dict | None, service: str) -> dict | None:
    """Return the policy entry for *service*, or None if missing."""
    if not policies:
        return None
    return policies.get(service)


def check_scale_bounds(
    policies: dict | None,
    service: str,
    min_instances: int | None,
    max_instances: int | None,
) -> None:
    """Validate requested Cloud Run scaling values against service policy bounds."""
    if min_instances is None and max_instances is None:
        raise ValueError("at least one of min_instances or max_instances must be provided")
    if min_instances is not None and (not isinstance(min_instances, int) or min_instances < 0):
        raise ValueError(f"invalid min_instances: {min_instances!r} (must be integer >= 0)")
    if max_instances is not None and (not isinstance(max_instances, int) or max_instances < 1):
        raise ValueError(f"invalid max_instances: {max_instances!r} (must be integer >= 1)")
    if min_instances is not None and max_instances is not None and min_instances > max_instances:
        raise ValueError(
            f"min_instances ({min_instances}) cannot exceed max_instances ({max_instances})"
        )

    entry = get_service_policy(policies, service)
    if not entry:
        return
    min_bounds = entry.get("min_instances_bounds")
    if min_instances is not None and min_bounds is not None:
        lo, hi = min_bounds
        if not (lo <= min_instances <= hi):
            raise ValueError(
                f"min_instances={min_instances} for service {service!r} is outside "
                f"policies.yaml bounds [{lo}, {hi}]"
            )
    max_bounds = entry.get("max_instances_bounds")
    if max_instances is not None and max_bounds is not None:
        lo, hi = max_bounds
        if not (lo <= max_instances <= hi):
            raise ValueError(
                f"max_instances={max_instances} for service {service!r} is outside "
                f"policies.yaml bounds [{lo}, {hi}]"
            )


def is_allowed(policies: dict | None, service: str, action: str) -> bool:
    """True when *action* on *service* is permitted by *policies*.

    None policies (no file) allow everything — the pre-policy behaviour.
    """
    if policies is None:
        return True
    entry = policies.get(service)
    if entry is None:
        return False
    return action in entry["actions"]


def check_policy(policies: dict | None, service: str, action: str) -> None:
    """Raise ValueError when *action* on *service* is not permitted."""
    if policies is None:
        return
    if service not in policies:
        raise ValueError(
            f"service {service!r} is not listed in policies.yaml — "
            f"add it there before proposing a {action} for it"
        )
    if action not in policies[service]["actions"]:
        raise ValueError(
            f"action {action!r} is not allowed for service {service!r} "
            f"(policies.yaml allows: {', '.join(policies[service]['actions']) or 'none'})"
        )


def check_run_command_policy(policies: dict | None) -> None:
    """Policy check for run_command proposals (service-independent).

    Only the special ``"*"`` entry governs run_command; when it is absent
    the proposal stays allowed (a human still approves before it runs).
    """
    if policies is None or "*" not in policies:
        return
    if "run_command" not in policies["*"]["actions"]:
        raise ValueError(
            "run_command is not allowed by policies.yaml (the '*' entry "
            "does not list it)"
        )
