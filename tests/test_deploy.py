"""Deploy entrypoint wiring tests (Phase 3).

propose_deploy is service-aware: it validates the service against
policies.yaml and builds the command from DEPLOY_COMMAND_TEMPLATE. No
real deploy script is invented — without a template the proposal is
refused.
"""

import pytest

from agent.approvals import ApprovalStore
from agent.tools import (
    ToolContext,
    dispatch_tool,
    execute_action,
    propose_deploy,
)
from config import Settings

POLICIES = {
    "api": {"actions": ["restart", "deploy"], "notes": ""},
    "worker": {"actions": ["restart"], "notes": ""},
}


def _store(tmp_path):
    return ApprovalStore(str(tmp_path / "a.db"))


def test_template_rendering(tmp_path):
    store = _store(tmp_path)
    record = propose_deploy(
        "api", store, "U1", "C1",
        deploy_command_template="deploy.sh {service} --env prod",
        policies=POLICIES,
    )
    assert record["status"] == "pending"
    assert record["command"] == ["deploy.sh", "api", "--env", "prod"]
    assert record["target"] == "api"
    store.close()


def test_template_without_placeholder_still_works(tmp_path):
    store = _store(tmp_path)
    record = propose_deploy(
        "api", store, "U1", "C1",
        deploy_command_template="deploy.sh --all",
        policies=POLICIES,
    )
    assert record["command"] == ["deploy.sh", "--all"]
    store.close()


def test_missing_template_is_refused_with_clear_error(tmp_path):
    store = _store(tmp_path)
    with pytest.raises(ValueError, match="DEPLOY_COMMAND_TEMPLATE"):
        propose_deploy("api", store, "U1", "C1")
    with pytest.raises(ValueError, match="DEPLOY_COMMAND_TEMPLATE"):
        propose_deploy("api", store, "U1", "C1", deploy_command_template="   ")
    assert store.list_pending() == []
    store.close()


def test_unknown_service_refused_by_policy(tmp_path):
    store = _store(tmp_path)
    with pytest.raises(ValueError, match="not listed in policies.yaml"):
        propose_deploy(
            "billing", store, "U1", "C1",
            deploy_command_template="deploy.sh {service}", policies=POLICIES,
        )
    store.close()


def test_service_without_deploy_permission_refused(tmp_path):
    store = _store(tmp_path)
    with pytest.raises(ValueError, match="not allowed for service 'worker'"):
        propose_deploy(
            "worker", store, "U1", "C1",
            deploy_command_template="deploy.sh {service}", policies=POLICIES,
        )
    store.close()


def test_no_policy_file_means_no_policy_check(tmp_path):
    store = _store(tmp_path)
    record = propose_deploy(
        "anything", store, "U1", "C1",
        deploy_command_template="deploy.sh {service}", policies=None,
    )
    assert record["status"] == "pending"
    store.close()


def test_dispatch_deploy_uses_settings_template_and_policies(tmp_path):
    policies_path = tmp_path / "policies.yaml"
    policies_path.write_text(
        "services:\n"
        "  api:\n"
        "    actions: [restart, deploy]\n"
        "  worker:\n"
        "    actions: [restart]\n"
    )
    settings = Settings(
        audit_log_path=str(tmp_path / "audit.log"),
        policies_path=str(policies_path),
        deploy_command_template="deploy.sh {service}",
    )
    store = _store(tmp_path)
    ctx = ToolContext(settings, store)
    result = dispatch_tool("propose_deploy", {"service": "api"}, ctx, "U1", "C1")
    assert result["status"] == "pending"
    assert store.get(result["action_id"])["command"] == ["deploy.sh", "api"]
    # "target" is accepted as an alias for "service".
    result2 = dispatch_tool("propose_deploy", {"target": "api"}, ctx, "U1", "C1")
    assert result2["status"] == "pending"
    # Worker may not deploy.
    with pytest.raises(ValueError, match="not allowed for service 'worker'"):
        dispatch_tool("propose_deploy", {"service": "worker"}, ctx, "U1", "C1")
    store.close()


def test_allowlist_still_enforced_at_execution(tmp_path):
    store = _store(tmp_path)
    record = propose_deploy(
        "api", store, "U1", "C1",
        deploy_command_template="deploy.sh {service}", policies=POLICIES,
    )
    store.approve(record["id"], "UAPPROVER")
    # deploy.sh is not in the default allowlist -> refused even when approved.
    with pytest.raises(PermissionError, match="not in ALLOWED_BINARIES"):
        execute_action(record["id"], store, allowed_binaries=["systemctl", "docker"])
    # With the binary allowlisted (and a fake runner), it executes.
    calls = []

    def fake_runner(argv):
        calls.append(argv)
        return {"returncode": 0, "stdout": "deployed", "stderr": ""}

    result = execute_action(
        record["id"], store, runner=fake_runner, allowed_binaries=["deploy.sh"]
    )
    assert result["returncode"] == 0
    assert calls == [["deploy.sh", "api"]]
    assert store.get(record["id"])["status"] == "executed"
    store.close()
