"""Tests for Stage 4: KB audience scoping per role and WebhookRuntime actor/registry wiring."""

from __future__ import annotations

import app as app_mod
from agent.retrieval import Retriever, build_index, is_doc_allowed_for_role
from agent.tools import answer_from_docs
from agent.webhooks import WebhookRouter
from config import Settings


def test_kb_audience_scoping_per_role(tmp_path):
    # Create docs in public/, features/, and architecture/
    (tmp_path / "public").mkdir()
    (tmp_path / "features").mkdir()
    (tmp_path / "architecture").mkdir()

    (tmp_path / "public" / "faq.md").write_text(
        "# Public FAQ\n\n## Refund Policy\nCustomers can request a refund within 7 days of purchase.\n",
        encoding="utf-8",
    )
    (tmp_path / "features" / "pos_sync.md").write_text(
        "# POS Sync Guide\n\n## Outlet Refund Sync\nOutlet staff sync refunds via the POS refund button.\n",
        encoding="utf-8",
    )
    (tmp_path / "architecture" / "infra.md").write_text(
        "# Server Architecture\n\n## Refund Worker Redis\nInternal refund worker uses Redis queue on Cloud Run.\n",
        encoding="utf-8",
    )

    assert is_doc_allowed_for_role("public/faq.md", "customer") is True
    assert is_doc_allowed_for_role("features/pos_sync.md", "customer") is False
    assert is_doc_allowed_for_role("architecture/infra.md", "customer") is False

    assert is_doc_allowed_for_role("features/pos_sync.md", "outlet") is True
    assert is_doc_allowed_for_role("architecture/infra.md", "outlet") is False

    assert is_doc_allowed_for_role("architecture/infra.md", "admin_ho") is True
    assert is_doc_allowed_for_role("architecture/infra.md", "admin_devops") is True

    # End-to-end Retriever + answer_from_docs filtering
    idx = build_index(str(tmp_path))
    retriever = Retriever(idx)

    cust_hits = retriever.search("refund redis worker cloud run", audience_role="customer")
    assert all(h["doc"].startswith("public/") for h in cust_hits)

    outlet_hits = retriever.search("refund redis worker cloud run", audience_role="outlet")
    assert all(not h["doc"].startswith("architecture/") for h in outlet_hits)

    devops_res = answer_from_docs(
        "refund worker redis cloud run",
        docs_dir=str(tmp_path),
        audience_role="admin_devops",
    )
    assert devops_res["found"] is True
    assert any(c["doc"] == "architecture/infra.md" for c in devops_res["citations"])


def test_webhook_runtime_passes_resolved_actor_and_registry(tmp_path, monkeypatch):
    actors_file = tmp_path / "actors.yaml"
    actors_file.write_text(
        "users:\n  U_OUTLET:\n    role: outlet\n    tenant_id: OUT-99\n",
        encoding="utf-8",
    )
    settings = Settings(
        actors_config_path=str(actors_file),
        mcp_servers_path=str(tmp_path / "missing_mcp.yaml"),
        audit_log_path=str(tmp_path / "audit.log"),
        approvals_db_path=str(tmp_path / "approvals.db"),
    )

    sent = []

    class _FakeNotifier:
        telegram = None
        slack = None

        def send_text(self, platform, channel_id, text, **kwargs):
            sent.append((platform, channel_id, text))

        def send_approval_request(self, *args, **kwargs):
            pass

    captured = {}

    def _fake_run_agent_turn(*args, **kwargs):
        captured["actor"] = kwargs.get("actor")
        captured["tool_registry"] = kwargs.get("tool_registry")
        return "ok-webhook"

    monkeypatch.setattr(app_mod, "run_agent_turn", _fake_run_agent_turn)

    rt = WebhookRouter(settings, notifier=_FakeNotifier(), llm=object())
    rt._run_rag_turn_and_reply(
        platform="telegram",
        channel_id="CHAT-1",
        thread_ts="th-1",
        user_id="U_OUTLET",
        text="halo",
    )

    assert sent == [("telegram", "CHAT-1", "ok-webhook")]
    assert captured["actor"] is not None
    assert captured["actor"].role == "outlet"
    assert captured["actor"].tenant_id == "OUT-99"
    assert captured["actor"].channel == "telegram"
    assert captured["tool_registry"] is not None
