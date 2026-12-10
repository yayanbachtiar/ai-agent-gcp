"""Firestore store + audit sink tests (fake Firestore client — no GCP)."""

import pytest

from agent.firestore_store import (
    FirestoreApprovalStore,
    FirestoreAuditSink,
    FirestoreUnavailableError,
    make_approval_store,
    make_audit_sink,
)
from agent.approvals import ApprovalStore
from config import Settings


# ---------------------------------------------------------------------------
# Fake Firestore client (mimics only the API surface the store uses)
# ---------------------------------------------------------------------------

class FakeSnapshot:
    def __init__(self, doc_id, data):
        self.id = doc_id
        self._data = data

    @property
    def exists(self):
        return self._data is not None

    def to_dict(self):
        return dict(self._data) if self._data is not None else None


class FakeDocRef:
    def __init__(self, collection, doc_id):
        self._collection = collection
        self.id = doc_id

    def get(self):
        return FakeSnapshot(self.id, self._collection._docs.get(self.id))

    def set(self, data):
        self._collection._docs[self.id] = dict(data)

    def update(self, data):
        if self.id not in self._collection._docs:
            raise KeyError(f"document {self.id} does not exist")
        self._collection._docs[self.id].update(data)


class FakeQuery:
    def __init__(self, collection, field, value):
        self._collection = collection
        self._field = field
        self._value = value

    def stream(self):
        return [
            FakeSnapshot(doc_id, data)
            for doc_id, data in self._collection._docs.items()
            if data.get(self._field) == self._value
        ]


class FakeCollection:
    def __init__(self, name):
        self.name = name
        self._docs = {}
        self.added = []

    def document(self, doc_id):
        return FakeDocRef(self, doc_id)

    def where(self, field, op, value):
        assert op == "=="
        return FakeQuery(self, field, value)

    def add(self, data):
        self.added.append(dict(data))
        return (None, FakeDocRef(self, f"auto{len(self.added)}"))


class FakeFirestoreClient:
    def __init__(self):
        self._collections = {}

    def collection(self, name):
        return self._collections.setdefault(name, FakeCollection(name))


class FailingCollection(FakeCollection):
    def add(self, data):
        raise RuntimeError("firestore down")


class FailingClient(FakeFirestoreClient):
    def collection(self, name):
        return FailingCollection(name)


# ---------------------------------------------------------------------------
# Approval store
# ---------------------------------------------------------------------------

def _store():
    return FirestoreApprovalStore(client=FakeFirestoreClient())


def _propose(store, action="restart_service", target="api"):
    return store.propose(
        action, target, ["systemctl", "restart", target],
        f"Restart {target}", "UCLIENT", "C123",
    )


def test_propose_get_round_trip():
    store = _store()
    record = _propose(store)
    assert record["status"] == "pending"
    assert record["command"] == ["systemctl", "restart", "api"]
    fetched = store.get(record["id"])
    assert fetched == record
    assert store.get("no-such-id") is None


def test_approve_deny_and_double_decide():
    store = _store()
    first = _propose(store)
    approved = store.approve(first["id"], "UAPPROVER")
    assert approved["status"] == "approved"
    assert approved["decided_by"] == "UAPPROVER"
    with pytest.raises(ValueError, match="not pending"):
        store.approve(first["id"], "UAPPROVER")

    second = _propose(store, target="worker")
    denied = store.deny(second["id"], "UAPPROVER")
    assert denied["status"] == "denied"
    with pytest.raises(ValueError, match="not pending"):
        store.deny(second["id"], "UAPPROVER")

    with pytest.raises(KeyError, match="unknown action"):
        store.approve("no-such-id", "UAPPROVER")


def test_mark_executed_only_from_approved():
    store = _store()
    record = _propose(store)
    with pytest.raises(ValueError, match="not approved"):
        store.mark_executed(record["id"], {"returncode": 0})
    store.approve(record["id"], "UAPPROVER")
    done = store.mark_executed(record["id"], {"returncode": 0, "stdout": "ok"})
    assert done["status"] == "executed"
    assert done["result"] == {"returncode": 0, "stdout": "ok"}
    with pytest.raises(ValueError, match="not approved"):
        store.mark_executed(record["id"], {"returncode": 0})


def test_list_pending_only(tmp_path):
    store = _store()
    first = _propose(store, target="api")
    _propose(store, target="worker")
    store.approve(first["id"], "UAPPROVER")
    pending = store.list_pending()
    assert [p["target"] for p in pending] == ["worker"]


# ---------------------------------------------------------------------------
# Audit sink
# ---------------------------------------------------------------------------

def test_audit_sink_writes_one_document_per_event():
    client = FakeFirestoreClient()
    sink = FirestoreAuditSink(client=client)
    sink.write({"ts": "2026-11-23T00:00:00", "event": "proposal_created", "action_id": "abc"})
    sink.write({"ts": "2026-11-23T00:01:00", "event": "approval_granted"})
    coll = client.collection("audit_events")
    assert len(coll.added) == 2
    assert coll.added[0]["event"] == "proposal_created"
    assert coll.added[0]["action_id"] == "abc"


def test_audit_sink_never_raises():
    sink = FirestoreAuditSink(client=FailingClient())
    sink.write({"event": "x"})  # must not raise


# ---------------------------------------------------------------------------
# Backend selection + graceful degradation
# ---------------------------------------------------------------------------

def test_make_approval_store_sqlite_default(tmp_path):
    settings = Settings(approvals_db_path=str(tmp_path / "a.db"))
    store = make_approval_store(settings)
    assert isinstance(store, ApprovalStore)
    store.close()


def test_make_approval_store_firestore_when_client_available(monkeypatch):
    client = FakeFirestoreClient()
    monkeypatch.setattr(
        "agent.firestore_store.get_firestore_client",
        lambda project_id=None, database=None: client,
    )
    settings = Settings(approvals_backend="firestore", gcp_project_id="demo")
    store = make_approval_store(settings)
    assert isinstance(store, FirestoreApprovalStore)
    record = _propose(store)
    assert store.get(record["id"])["status"] == "pending"


def test_make_approval_store_falls_back_when_firestore_unavailable(monkeypatch, tmp_path, capsys):
    def _boom(project_id=None, database=None):
        raise FirestoreUnavailableError("no credentials — set GOOGLE_APPLICATION_CREDENTIALS")

    monkeypatch.setattr("agent.firestore_store.get_firestore_client", _boom)
    settings = Settings(
        approvals_backend="firestore", approvals_db_path=str(tmp_path / "a.db")
    )
    store = make_approval_store(settings)
    assert isinstance(store, ApprovalStore)
    assert "GOOGLE_APPLICATION_CREDENTIALS" in capsys.readouterr().err
    store.close()


def test_make_approval_store_unknown_backend_raises(tmp_path):
    settings = Settings(approvals_backend="bogus", approvals_db_path=str(tmp_path / "a.db"))
    with pytest.raises(ValueError, match="unknown APPROVALS_BACKEND"):
        make_approval_store(settings)


def test_make_audit_sink_file_is_none():
    assert make_audit_sink(Settings(audit_backend="file")) is None


def test_make_audit_sink_firestore(monkeypatch):
    client = FakeFirestoreClient()
    monkeypatch.setattr(
        "agent.firestore_store.get_firestore_client",
        lambda project_id=None, database=None: client,
    )
    sink = make_audit_sink(Settings(audit_backend="firestore", gcp_project_id="demo"))
    assert isinstance(sink, FirestoreAuditSink)


def test_make_audit_sink_falls_back_to_none_when_unavailable(monkeypatch, capsys):
    def _boom(project_id=None, database=None):
        raise FirestoreUnavailableError("no credentials")

    monkeypatch.setattr("agent.firestore_store.get_firestore_client", _boom)
    sink = make_audit_sink(Settings(audit_backend="firestore"))
    assert sink is None
    assert "WARNING" in capsys.readouterr().err


def test_get_firestore_client_without_library(monkeypatch):
    import agent.firestore_store as mod

    monkeypatch.setattr(mod, "_firestore", None)
    with pytest.raises(FirestoreUnavailableError, match="not installed"):
        mod.get_firestore_client()
