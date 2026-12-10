"""Tests for Phase 1 Dynamic KB Learning (agent/learned_kb.py + retrieval + approval gate)."""

from __future__ import annotations

import pytest

from agent import guardrails
from agent.approvals import ApprovalStore
from agent.intent import classify_intent, route_intent
from agent.learned_kb import (
    FileLearnedKBStore,
    FirestoreLearnedKBStore,
    entries_to_chunks,
    parse_learn_slash_command,
    validate_candidate_kb_entry,
)
from agent.tools import answer_from_docs, execute_action, propose_add_kb


class _FakeDocSnap:
    def __init__(self, data: dict | None):
        self._data = data
        self.exists = data is not None

    def to_dict(self) -> dict | None:
        return dict(self._data) if self._data is not None else None


class _FakeDocRef:
    def __init__(self, backing: dict[str, dict], doc_id: str):
        self._backing = backing
        self._doc_id = doc_id

    def get(self) -> _FakeDocSnap:
        return _FakeDocSnap(self._backing.get(self._doc_id))

    def set(self, payload: dict) -> None:
        self._backing[self._doc_id] = dict(payload)


class _FakeQuery:
    def __init__(self, backing: dict[str, dict]):
        self._backing = backing

    def stream(self):
        return [
            _FakeDocSnap(v)
            for v in self._backing.values()
            if v.get("enabled", True)
        ]


class _FakeCollection:
    def __init__(self):
        self.docs: dict[str, dict] = {}

    def document(self, doc_id: str) -> _FakeDocRef:
        return _FakeDocRef(self.docs, doc_id)

    def where(self, _field: str, _op: str, _val) -> _FakeQuery:
        return _FakeQuery(self.docs)


class _FakeFirestoreClient:
    def __init__(self):
        self._collections: dict[str, _FakeCollection] = {}

    def collection(self, name: str) -> _FakeCollection:
        return self._collections.setdefault(name, _FakeCollection())


class _FakeEmbedder:
    model = "gemini-embedding-001"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, _text: str) -> list[float]:
        return [1.0, 0.0, 0.0]


def test_validate_candidate_kb_entry_normalizes_fields():
    spec = validate_candidate_kb_entry(
        "  Outlet POS   Offline Sync Workaround ",
        "POS",
        "Jika POS offline saat checkout, cek queue di menu Sync lalu tekan Retry.",
        tags=["POS", "offline", "pos"],
        source="slack:U123",
    )
    assert spec["title"] == "Outlet POS Offline Sync Workaround"
    assert spec["category"] == "pos"
    assert spec["slug"] == "outlet-pos-offline-sync-workaround"
    assert spec["tags"] == ["pos", "offline"]
    assert spec["source"] == "slack:U123"


def test_validate_candidate_kb_entry_rejects_short_inputs():
    with pytest.raises(ValueError, match="title"):
        validate_candidate_kb_entry("ab", "pos", "Valid content body here.")
    with pytest.raises(ValueError, match="content"):
        validate_candidate_kb_entry("Valid Title", "pos", "short")


def test_file_learned_kb_store_persists_and_updates(tmp_path):
    kb_path = str(tmp_path / "learned_kb.json")
    store = FileLearnedKBStore(kb_path)
    spec = validate_candidate_kb_entry(
        "Voucher Expired Error",
        "outlet",
        "Error VOUCHER_EXPIRED muncul jika jam perangkat POS meleset lebih dari 5 menit.",
    )
    res1 = store.save_entry(spec, approved_by="U_YAYAN")
    assert res1["backend"] == "file"
    assert res1["updated"] is False

    spec_v2 = {**spec, "content": spec["content"] + " Sinkronkan NTP perangkat."}
    res2 = store.save_entry(spec_v2, approved_by="U_YAYAN")
    assert res2["updated"] is True

    entries = store.list_entries()
    assert len(entries) == 1
    assert "NTP" in entries[0]["content"]


def test_firestore_learned_kb_store_persists_and_lists():
    client = _FakeFirestoreClient()
    store = FirestoreLearnedKBStore(client=client)
    spec = validate_candidate_kb_entry(
        "Closing Kasir Stuck",
        "pos",
        "Pastikan semua transaksi pending di transaction_queue sudah tersinkron sebelum closing.",
    )
    res = store.save_entry(spec, approved_by="U_YAYAN", embedder=_FakeEmbedder())
    assert res["backend"] == "firestore"
    assert res["updated"] is False

    entries = store.list_entries()
    assert len(entries) == 1
    assert entries[0]["embeddings"] == [[1.0, 0.0, 0.0]]


def test_approval_gate_blocks_unapproved_kb_and_executes_approved(tmp_path):
    app_store = ApprovalStore(str(tmp_path / "approvals.db"))
    kb_store = FileLearnedKBStore(str(tmp_path / "learned_kb.json"))

    record = propose_add_kb(
        title="Reset PIN Kasir",
        category="employee-app",
        content="Admin outlet dapat mereset PIN kasir melalui menu Staff -> Edit -> Reset PIN.",
        store=app_store,
        requested_by="U_USER",
        channel_id="C_OPS",
    )
    assert record["status"] == "pending"

    with pytest.raises(PermissionError):
        execute_action(record["id"], app_store, learned_kb_store=kb_store)
    assert kb_store.list_entries() == []

    app_store.approve(record["id"], "U_YAYAN")
    result = execute_action(record["id"], app_store, learned_kb_store=kb_store)
    assert result["returncode"] == 0
    assert result["title"] == "Reset PIN Kasir"
    assert len(kb_store.list_entries()) == 1


def test_answer_from_docs_merges_learned_kb_immediately(tmp_path):
    docs_dir = tmp_path / "knowledge"
    docs_dir.mkdir()
    (docs_dir / "base.md").write_text(
        "# Base Runbook\n\n## Restart API\n\nGunakan Cloud Run console untuk restart service.\n",
        encoding="utf-8",
    )

    kb_store = FileLearnedKBStore(str(tmp_path / "learned_kb.json"))
    spec = validate_candidate_kb_entry(
        "QRIS Timeout Workaround",
        "pos",
        "Jika QRIS timeout saat pembayaran, cek status mutasi di dashboard Midtrans sebelum retry.",
    )
    kb_store.save_entry(spec, approved_by="U_YAYAN")

    ans = answer_from_docs(
        "kenapa QRIS timeout di Midtrans?",
        docs_dir=str(docs_dir),
        learned_kb_store=kb_store,
    )
    assert ans["found"] is True
    assert "Midtrans" in ans["text"]
    assert any(c["doc"].startswith("learned/pos/") for c in ans["citations"])


def test_entries_to_chunks_drops_incomplete_embeddings():
    chunks, vecs = entries_to_chunks(
        [
            {"title": "Doc A", "category": "pos", "slug": "doc-a", "content": "Isi dokumen A cukup panjang.", "embeddings": [[0.1, 0.2]]},
            {"title": "Doc B", "category": "pos", "slug": "doc-b", "content": "Isi dokumen B cukup panjang.", "embeddings": []},
        ]
    )
    assert len(chunks) == 2
    assert vecs == []


def test_parse_learn_slash_command():
    assert parse_learn_slash_command("billing") is None
    assert parse_learn_slash_command("learn") == {"mode": "help"}
    assert parse_learn_slash_command("learn [pos] Fix Printer | Restart bluetooth service.") == {
        "mode": "structured",
        "category": "pos",
        "title": "Fix Printer",
        "content": "Restart bluetooth service.",
    }
    assert parse_learn_slash_command("learn Error 401 di outlet berarti token expired") == {
        "mode": "freeform",
        "text": "Error 401 di outlet berarti token expired",
    }


def test_intent_and_guardrails_allow_propose_add_kb():
    assert "propose_add_kb" in guardrails.PROPOSE_TOOLS
    assert guardrails.is_allowed_tool("propose_add_kb")
    intent = classify_intent("tolong simpan ke kb: kalau printer macet, restart bluetooth")
    assert intent == "action_request"
    assert "propose_add_kb" in route_intent(intent)["tools"]
