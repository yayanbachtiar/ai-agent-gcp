"""Per-service approval policy tests."""

import pytest

from agent.policies import (
    check_policy,
    check_run_command_policy,
    is_allowed,
    load_policies,
)

_YAML = """\
services:
  api:
    actions: [restart, deploy]
    notes: "Main API service."
  worker:
    actions: [restart]
    notes: "Background worker."
"""


def _write(tmp_path, text=_YAML):
    path = tmp_path / "policies.yaml"
    path.write_text(text)
    return str(path)


def test_load_policies(tmp_path):
    policies = load_policies(_write(tmp_path))
    assert policies["api"]["actions"] == ["restart", "deploy"]
    assert policies["api"]["notes"] == "Main API service."
    assert policies["worker"]["actions"] == ["restart"]


def test_missing_file_means_allow_all(tmp_path):
    assert load_policies(str(tmp_path / "nope.yaml")) is None
    assert is_allowed(None, "anything", "deploy") is True
    check_policy(None, "anything", "deploy")  # no raise


def test_allowed_and_refused_combos(tmp_path):
    policies = load_policies(_write(tmp_path))
    assert is_allowed(policies, "api", "restart") is True
    assert is_allowed(policies, "api", "deploy") is True
    assert is_allowed(policies, "worker", "restart") is True
    assert is_allowed(policies, "worker", "deploy") is False
    assert is_allowed(policies, "unknown", "restart") is False

    check_policy(policies, "api", "deploy")  # no raise
    with pytest.raises(ValueError, match="not allowed for service 'worker'"):
        check_policy(policies, "worker", "deploy")
    with pytest.raises(ValueError, match="not listed in policies.yaml"):
        check_policy(policies, "unknown", "restart")


def test_malformed_policy_file_raises(tmp_path):
    with pytest.raises(ValueError, match="invalid 'actions'"):
        load_policies(_write(tmp_path, "services:\n  api:\n    actions: [explode]\n"))
    with pytest.raises(ValueError, match="must contain a mapping"):
        load_policies(_write(tmp_path, "- just\n- a list\n"))


def test_run_command_policy_only_governed_by_star(tmp_path):
    policies = load_policies(_write(tmp_path))
    check_run_command_policy(policies)  # no "*" entry -> allowed

    star_denied = load_policies(
        _write(tmp_path, 'services:\n  "*":\n    actions: [restart]\n')
    )
    with pytest.raises(ValueError, match="run_command is not allowed"):
        check_run_command_policy(star_denied)

    star_allowed = load_policies(
        _write(tmp_path, 'services:\n  "*":\n    actions: [run_command]\n')
    )
    check_run_command_policy(star_allowed)  # no raise
