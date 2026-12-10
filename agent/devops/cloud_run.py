"""GCP Cloud Run v2 & Cloud Build execution primitives.

Read-only:
- ``list_revisions``: inspect active traffic split & recent revisions.

Mutating (NEVER exposed to the LLM directly — only called by
``agent.tools.execute_action`` after a human approves a proposal):
- ``execute_rollback``: shift 100% traffic to a target Cloud Run revision.
- ``execute_scale``: patch Cloud Run ``template.scaling`` (min/max instances).
- ``execute_restart``: trigger a zero-downtime rollout restart via annotation patch.
- ``execute_cloudbuild_deploy``: run a configured Cloud Build trigger.

Requires ``roles/run.viewer`` for read-only inspection, ``roles/run.developer``
for Cloud Run mutations, and ``roles/cloudbuild.builds.editor`` for Cloud Build
triggers.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Callable

from .gcp_auth import GCPAuthError, gcp_request, resolve_gcp_project

_RUN_BASE = "https://run.googleapis.com/v2"
_CLOUDBUILD_BASE = "https://cloudbuild.googleapis.com/v1"
_SAFE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")


def _validate_id(value: str, label: str) -> str:
    clean = (value or "").strip()
    if not _SAFE_ID_RE.match(clean):
        raise ValueError(f"invalid {label}: {value!r}")
    return clean


def _short_name(full_name: str) -> str:
    return (full_name or "").rsplit("/", 1)[-1]


def list_revisions(
    settings,
    service: str,
    *,
    region: str = "",
    limit: int = 5,
    token_provider: Callable[[], str] | None = None,
    http_client=None,
) -> dict[str, Any]:
    """List Cloud Run revisions and current traffic split for *service* (read-only)."""
    project_id = resolve_gcp_project(settings)
    if not project_id:
        return {"ok": False, "error": "GCP_PROJECT_ID is not configured"}

    svc = _validate_id(service, "service")
    loc = _validate_id(region or getattr(settings, "gcp_region", "asia-southeast2"), "region")
    clamped = min(max(1, int(limit)), 20)
    svc_path = f"projects/{project_id}/locations/{loc}/services/{svc}"

    try:
        svc_data = gcp_request(
            "GET",
            f"{_RUN_BASE}/{svc_path}",
            token_provider=token_provider,
            http_client=http_client,
        )
        rev_data = gcp_request(
            "GET",
            f"{_RUN_BASE}/{svc_path}/revisions",
            params={"pageSize": clamped},
            token_provider=token_provider,
            http_client=http_client,
        )
    except GCPAuthError as exc:
        return {"ok": False, "service": svc, "region": loc, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "service": svc, "region": loc, "error": f"Cloud Run API failed: {exc}"}

    traffic = []
    for t in svc_data.get("trafficStatuses") or svc_data.get("traffic") or []:
        traffic.append(
            {
                "revision": _short_name(t.get("revision") or ""),
                "percent": t.get("percent", 0),
                "type": t.get("type", ""),
            }
        )

    revisions = []
    for r in (rev_data.get("revisions") or [])[:clamped]:
        containers = r.get("containers") or []
        image = containers[0].get("image", "") if containers else ""
        conditions = r.get("conditions") or []
        ready = any(
            c.get("type") == "Ready" and c.get("state") == "CONDITION_SUCCEEDED"
            for c in conditions
        )
        revisions.append(
            {
                "name": _short_name(r.get("name") or ""),
                "create_time": r.get("createTime", ""),
                "image": image,
                "ready": ready,
            }
        )

    scaling = (svc_data.get("template") or {}).get("scaling") or {}
    return {
        "ok": True,
        "project_id": project_id,
        "region": loc,
        "service": svc,
        "uri": svc_data.get("uri", ""),
        "scaling": {
            "min_instances": scaling.get("minInstanceCount", 0),
            "max_instances": scaling.get("maxInstanceCount"),
        },
        "traffic": traffic,
        "revisions": revisions,
    }


def execute_rollback(
    settings,
    service: str,
    target_revision: str,
    *,
    region: str = "",
    token_provider: Callable[[], str] | None = None,
    http_client=None,
) -> dict[str, Any]:
    """Shift 100% of Cloud Run traffic for *service* to *target_revision*."""
    project_id = resolve_gcp_project(settings)
    if not project_id:
        raise ValueError("GCP_PROJECT_ID is not configured")
    svc = _validate_id(service, "service")
    rev = _validate_id(target_revision, "target_revision")
    loc = _validate_id(region or getattr(settings, "gcp_region", "asia-southeast2"), "region")

    url = f"{_RUN_BASE}/projects/{project_id}/locations/{loc}/services/{svc}"
    payload = {
        "traffic": [
            {
                "type": "TRAFFIC_TARGET_ALLOCATION_TYPE_REVISION",
                "revision": rev,
                "percent": 100,
            }
        ]
    }
    resp = gcp_request(
        "PATCH",
        url,
        params={"updateMask": "traffic"},
        json_body=payload,
        token_provider=token_provider,
        http_client=http_client,
    )
    return {
        "returncode": 0,
        "action": "cloud_run_rollback",
        "service": svc,
        "region": loc,
        "target_revision": rev,
        "operation": resp.get("name", ""),
        "stdout": f"Traffic for {svc} ({loc}) shifted 100% to revision {rev}.",
    }


def execute_scale(
    settings,
    service: str,
    *,
    min_instances: int | None = None,
    max_instances: int | None = None,
    region: str = "",
    token_provider: Callable[[], str] | None = None,
    http_client=None,
) -> dict[str, Any]:
    """Update Cloud Run ``template.scaling`` (minInstanceCount / maxInstanceCount)."""
    project_id = resolve_gcp_project(settings)
    if not project_id:
        raise ValueError("GCP_PROJECT_ID is not configured")
    svc = _validate_id(service, "service")
    loc = _validate_id(region or getattr(settings, "gcp_region", "asia-southeast2"), "region")

    scaling: dict[str, int] = {}
    masks: list[str] = []
    if min_instances is not None:
        scaling["minInstanceCount"] = int(min_instances)
        masks.append("template.scaling.minInstanceCount")
    if max_instances is not None:
        scaling["maxInstanceCount"] = int(max_instances)
        masks.append("template.scaling.maxInstanceCount")
    if not masks:
        raise ValueError("at least one of min_instances or max_instances must be set")

    url = f"{_RUN_BASE}/projects/{project_id}/locations/{loc}/services/{svc}"
    resp = gcp_request(
        "PATCH",
        url,
        params={"updateMask": ",".join(masks)},
        json_body={"template": {"scaling": scaling}},
        token_provider=token_provider,
        http_client=http_client,
    )
    return {
        "returncode": 0,
        "action": "cloud_run_scale",
        "service": svc,
        "region": loc,
        "scaling": scaling,
        "operation": resp.get("name", ""),
        "stdout": f"Updated Cloud Run scaling for {svc} ({loc}): {scaling}.",
    }


def execute_restart(
    settings,
    service: str,
    *,
    region: str = "",
    token_provider: Callable[[], str] | None = None,
    http_client=None,
) -> dict[str, Any]:
    """Trigger a zero-downtime Cloud Run revision rollout by updating an annotation."""
    project_id = resolve_gcp_project(settings)
    if not project_id:
        raise ValueError("GCP_PROJECT_ID is not configured")
    svc = _validate_id(service, "service")
    loc = _validate_id(region or getattr(settings, "gcp_region", "asia-southeast2"), "region")
    restarted_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    url = f"{_RUN_BASE}/projects/{project_id}/locations/{loc}/services/{svc}"
    resp = gcp_request(
        "PATCH",
        url,
        params={"updateMask": "template.annotations"},
        json_body={"template": {"annotations": {"ops.agent/restarted-at": restarted_at}}},
        token_provider=token_provider,
        http_client=http_client,
    )
    return {
        "returncode": 0,
        "action": "cloud_run_restart",
        "service": svc,
        "region": loc,
        "restarted_at": restarted_at,
        "operation": resp.get("name", ""),
        "stdout": f"Triggered Cloud Run rollout restart for {svc} ({loc}) at {restarted_at}.",
    }


def execute_cloudbuild_deploy(
    settings,
    service: str,
    trigger_id: str,
    *,
    branch: str = "main",
    region: str = "",
    token_provider: Callable[[], str] | None = None,
    http_client=None,
) -> dict[str, Any]:
    """Trigger a Google Cloud Build trigger for *service*."""
    project_id = resolve_gcp_project(settings)
    if not project_id:
        raise ValueError("GCP_PROJECT_ID is not configured")
    svc = _validate_id(service, "service")
    trig = _validate_id(trigger_id, "trigger_id")
    clean_branch = (branch or "main").strip() or "main"

    if region:
        loc = _validate_id(region, "region")
        url = f"{_CLOUDBUILD_BASE}/projects/{project_id}/locations/{loc}/triggers/{trig}:run"
    else:
        url = f"{_CLOUDBUILD_BASE}/projects/{project_id}/triggers/{trig}:run"

    resp = gcp_request(
        "POST",
        url,
        json_body={"branchName": clean_branch},
        token_provider=token_provider,
        http_client=http_client,
    )
    return {
        "returncode": 0,
        "action": "cloud_build_deploy",
        "service": svc,
        "trigger_id": trig,
        "branch": clean_branch,
        "operation": resp.get("name", ""),
        "stdout": f"Triggered Cloud Build `{trig}` for {svc} (branch `{clean_branch}`).",
    }
