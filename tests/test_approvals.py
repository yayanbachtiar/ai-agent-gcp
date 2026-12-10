"""Approval gate tests — the core safety property of this project.

An approval-tier action must NOT execute without a matching approved record,
and MUST execute after approval. These tests prove both directions.
"""

import pytest

from agent.approvals import (
    ApprovalStore,
    build_approval_card,
    build_approved_card,
    build_decided_card,
)
from agent.tools import execute_action, propose_restart


@pytest.fixture
def store(tmp_path):
    db = ApprovalStore(str(tmp_path / "approvals.db"))
    yield db
    db.close()


def _pending(store):
    return store.propose(
        action="restart_service",
        target="api",
        command=["systemctl", "restart", "api"],
        summary="Restart service 'api'.",
        requested_by="UCLIENT",
        channel_id="C123",
    )


class FakeRunner:
    """Records every call instead of running a real command."""

    def __init__(self):
        self.calls = []

    def __call__(self, argv):
        self.calls.append(list(argv))
        return {"returncode": 0, "stdout": "ok", "stderr": ""}


def test_propose_creates_pending_action(store):
    action = _pending(store)
    assert action["status"] == "pending"
    assert action["action"] == "restart_service"
    assert store.list_pending()[0]["id"] == action["id"]


def test_execute_without_approval_is_refused_and_runner_not_called(store):
    action = _pending(store)
    runner = FakeRunner()
    with pytest.raises(PermissionError, match="not approved"):
        execute_action(action["id"], store, runner=runner)
    assert runner.calls == []  # the command never ran
    assert store.get(action["id"])["status"] == "pending"


def test_execute_after_deny_is_refused(store):
    action = _pending(store)
    store.deny(action["id"], "UAPPROVER")
    runner = FakeRunner()
    with pytest.raises(PermissionError, match="not approved"):
        execute_action(action["id"], store, runner=runner)
    assert runner.calls == []


def test_execute_after_approval_runs_once(store):
    action = _pending(store)
    store.approve(action["id"], "UAPPROVER")
    runner = FakeRunner()
    result = execute_action(action["id"], store, runner=runner)
    assert result["returncode"] == 0
    assert runner.calls == [["systemctl", "restart", "api"]]
    assert store.get(action["id"])["status"] == "executed"


def test_double_execute_is_refused(store):
    action = _pending(store)
    store.approve(action["id"], "UAPPROVER")
    runner = FakeRunner()
    execute_action(action["id"], store, runner=runner)
    with pytest.raises(ValueError, match="already executed"):
        execute_action(action["id"], store, runner=runner)
    assert len(runner.calls) == 1


def test_execute_unknown_action_raises_key_error(store):
    with pytest.raises(KeyError):
        execute_action("nope123", store, runner=FakeRunner())


def test_approve_twice_is_refused(store):
    action = _pending(store)
    store.approve(action["id"], "UAPPROVER")
    with pytest.raises(ValueError, match="not pending"):
        store.approve(action["id"], "UAPPROVER")


def test_propose_restart_never_executes(store):
    """The propose function only writes a pending record."""
    record = propose_restart("api", store, requested_by="UCLIENT", channel_id="C123")
    assert record["status"] == "pending"
    assert store.list_pending() != []


def test_approval_card_has_approve_and_deny_buttons(store):
    action = _pending(store)
    blocks = build_approval_card(action)
    actions_block = [b for b in blocks if b["type"] == "actions"][0]
    buttons = {el["action_id"]: el for el in actions_block["elements"]}
    assert set(buttons) == {"approve_action", "deny_action"}
    assert buttons["approve_action"]["value"] == action["id"]
    assert buttons["deny_action"]["value"] == action["id"]


def test_approved_card_has_execute_button_and_decided_card_has_none(store):
    action = _pending(store)
    store.approve(action["id"], "UAPPROVER")
    approved = store.get(action["id"])
    blocks = build_approved_card(approved)
    buttons = [b for b in blocks if b["type"] == "actions"][0]["elements"]
    assert buttons[0]["action_id"] == "execute_action"

    store.mark_executed(action["id"], {"returncode": 0, "stdout": "", "stderr": ""})
    done = store.get(action["id"])
    assert not [b for b in build_decided_card(done) if b["type"] == "actions"]
