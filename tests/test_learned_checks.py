"""Tests for approval-gated self-learning DB checks (Firestore + YAML)."""

from __future__ import annotations

import shutil
import pytest

from agent.approvals import ApprovalStore, build_approval_card
from agent.learned_checks import (
    FirestoreLearnedChecksStore,
    YamlLearnedChecksStore,
    load_effective_checks,
    validate_candidate_check,
)
from agent.tools import execute_action, propose_add_check
from config import Settings
from fakes import make_db


class _FakeDocSnap:
    def __init__(self, doc_id, data):
        self.id = doc_id
        self._data = data
        self.exists = data is not None

    def to_dict(self):
        return dict(self._data) if self._data is not None else None


class _FakeDocRef:
    def __init__(self, bucket, doc_id):
        self._bucket = bucket
        self._id = doc_id

    def get(self):
        return _FakeDocSnap(self._id, self._bucket.get(self._id))

    def set(self, data):
        self._bucket[self._id] = dict(data)


class _FakeCollection:
    def __init__(self):
        self.docs: dict[str, dict] = {}

    def document(self, doc_id):
        return _FakeDocRef(self.docs, doc_id)

    def where(self, field, op, value):
        matches = [
            _FakeDocSnap(k, v)
            for k, v in self.docs.items()
            if op == "==" and v.get(field) == value
        ]
        return type("_Query", (), {"stream": lambda _self: iter(matches)})()


class _FakeFirestoreClient:
    def __init__(self):
        self.collections: dict[str, _FakeCollection] = {}

    def collection(self, name):
        return self.collections.setdefault(name, _FakeCollection())


def test_validate_candidate_check_rejects_unsafe_sql_and_missing_param():
    with pytest.raises(ValueError, match="bound parameter"):
        validate_candidate_check(
            "bad_check", "desc", "SELECT id FROM orders", "empty"
        )
    with pytest.raises(ValueError, match="only SELECT|forbidden keyword"):
        validate_candidate_check(
            "bad_mut",
            "desc",
            "DELETE FROM orders WHERE id = %(order_id)s",
            "empty",
        )
    with pytest.raises(ValueError, match="invalid check name"):
        validate_candidate_check(
            "Bad Name!",
            "desc",
            "SELECT id FROM orders WHERE id = %(order_id)s",
            "empty",
        )


def test_propose_add_check_requires_approval_and_persists_to_firestore(tmp_path):
    store = ApprovalStore(str(tmp_path / "approvals.db"))
    db, _ = make_db(lambda sql, params: [])
    fs_client = _FakeFirestoreClient()
    learned_store = FirestoreLearnedChecksStore(client=fs_client)

    record = propose_add_check(
        name="voucher_usage_check",
        description="Verify voucher records for this transaction.",
        sql="SELECT id, status FROM transaction_voucher WHERE transaction_id = %(order_id)s",
        pass_when="empty",
        evidence_columns=["id", "status"],
        store=store,
        requested_by="UCLIENT",
        channel_id="C1",
        table="transaction",
        db=db,
    )
    assert record["status"] == "pending"
    assert record["action"] == "add_check"

    # Approval card renders readable SQL preview.
    blocks = build_approval_card(record)
    assert any("transaction_voucher" in str(b) for b in blocks)

    # Unapproved execution is strictly refused and nothing is written.
    with pytest.raises(PermissionError, match="not approved"):
        execute_action(record["id"], store, learned_store=learned_store)
    assert learned_store.list_checks() == []

    # After the approver approves, execution saves permanently to Firestore.
    store.approve(record["id"], "UYAYAN")
    result = execute_action(record["id"], store, learned_store=learned_store)
    assert result["returncode"] == 0
    assert result["backend"] == "firestore"
    assert result["name"] == "voucher_usage_check"
    assert store.get(record["id"])["status"] == "executed"

    # load_effective_checks merges base YAML + Firestore learned checks.
    settings = Settings(
        checks_path="checks.yaml",
        order_table="orders",
        learned_checks_backend="firestore",
    )
    _lookups, effective = load_effective_checks(settings, learned_store=learned_store)
    names = [c.name for c in effective]
    assert "order_exists" in names
    assert "voucher_usage_check" in names
    store.close()


def test_yaml_learned_checks_store_appends_atomically(tmp_path):
    checks_copy = tmp_path / "checks.yaml"
    shutil.copy("checks.yaml", checks_copy)
    store = ApprovalStore(str(tmp_path / "approvals.db"))
    yaml_store = YamlLearnedChecksStore(str(checks_copy))

    record = propose_add_check(
        name="custom_order_note",
        description="Flag orders with empty notes.",
        sql="SELECT id FROM {table} WHERE id = %(order_id)s",
        pass_when="empty",
        evidence_columns=["id"],
        store=store,
        requested_by="U1",
        channel_id="C1",
    )
    store.approve(record["id"], "UYAYAN")
    result = execute_action(record["id"], store, learned_store=yaml_store)
    assert result["backend"] == "yaml"
    assert "custom_order_note" in checks_copy.read_text(encoding="utf-8")
    store.close()
