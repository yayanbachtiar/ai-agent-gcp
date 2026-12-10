"""Retrieval tests: ingest builds a real index; search finds the right
chunk; unrelated queries return nothing (the 'don't know' case)."""

import json
import subprocess
import sys

import pytest

from agent.retrieval import Retriever, build_index, chunk_markdown


@pytest.fixture
def docs_dir(tmp_path):
    docs = tmp_path / "knowledge"
    (docs / "runbooks").mkdir(parents=True)
    (docs / "architecture").mkdir()
    (docs / "runbooks" / "api-down.md").write_text(
        "# Runbook: API service is down\n\n"
        "## How to restart the API service\n\n"
        "Check the health endpoint first, read the last 50 lines of the API log, "
        "then propose a restart of the api service. Restarts need approval.\n\n"
        "## Escalation\n\n"
        "If the restart does not fix it, escalate to the approver immediately.\n"
    )
    (docs / "architecture" / "overview.md").write_text(
        "# System Architecture\n\n"
        "## Deployment\n\n"
        "Deploys are done by the engineer only, using ./deploy.sh production.\n"
    )
    (docs / "features").mkdir()
    (docs / "features" / "booking.md").write_text(
        "# Feature: Appointment Booking\n\n"
        "## Cancel a booking\n\n"
        "Use DELETE /api/v1/booking/bookings/{id} up to 24 hours before the slot.\n"
    )
    return str(docs)


def test_chunking_splits_by_heading():
    chunks = chunk_markdown("runbooks/api-down.md", "# Title\n\nintro\n\n## Restart\n\nsteps\n\n## Logs\n\nread them\n")
    sections = [c["section"] for c in chunks]
    assert "Restart" in sections
    assert "Logs" in sections
    assert all(c["doc"] == "runbooks/api-down.md" for c in chunks)


def test_chunking_skips_navigation_only_sections():
    md = (
        "# Employee App — Troubleshooting\n\n"
        "## Login gagal\n\n"
        "Pastikan outlet dipilih benar dan 5 digit NIK sesuai.\n\n"
        "## Lihat juga\n\n"
        "- `employee-app/overview.md`, `employee-app/features.md`,\n"
        "  `employee-app/attendance.md`\n\n"
        "## See also\n\n"
        "- `pos/overview.md`\n"
    )
    chunks = chunk_markdown("employee-app/troubleshooting.md", md)
    sections = [c["section"] for c in chunks]
    assert "Login gagal" in sections
    assert "Lihat juga" not in sections
    assert "See also" not in sections


def test_search_returns_the_right_chunk(docs_dir):
    retriever = Retriever.from_docs_dir(docs_dir)
    results = retriever.search("how do I restart the API service")
    assert results, "expected the restart runbook chunk"
    assert results[0]["doc"] == "runbooks/api-down.md"
    assert "restart" in results[0]["section"].lower()
    assert "score" in results[0]


def test_search_returns_booking_chunk_for_cancel_question(docs_dir):
    retriever = Retriever.from_docs_dir(docs_dir)
    results = retriever.search("how can a patient cancel a booking")
    assert results
    assert results[0]["doc"] == "features/booking.md"


def test_search_unrelated_query_returns_nothing(docs_dir):
    retriever = Retriever.from_docs_dir(docs_dir)
    assert retriever.search("what is the weather in Jakarta today") == []
    assert retriever.search("who won the football match") == []


def test_ingest_cli_writes_index_file(docs_dir, tmp_path):
    import os

    index_path = str(tmp_path / "kb_index.json")
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    proc = subprocess.run(
        [sys.executable, "-m", "agent.ingest", "--docs", docs_dir, "--index", index_path],
        capture_output=True, text=True, cwd=root,
    )
    assert proc.returncode == 0, proc.stderr
    with open(index_path, encoding="utf-8") as fh:
        index = json.load(fh)
    assert index["chunk_count"] >= 3
    retriever = Retriever.from_index_file(index_path)
    results = retriever.search("restart the api service")
    assert results and results[0]["doc"] == "runbooks/api-down.md"


def test_build_index_counts_chunks(docs_dir):
    index = build_index(docs_dir)
    assert index["chunk_count"] >= 4
    assert set(index["idf"])  # IDF stats computed


class _FakeEmbedder:
    """Deterministic offline embedder mapping topic concepts to 3D unit vectors."""

    model = "fake-embedding-001"

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        # Axis 0: restart/outage, Axis 1: deploy/release, Axis 2: booking/cancel/appointment
        v = [0.0, 0.0, 0.0]
        if any(w in low for w in ("restart", "down", "hidupkan", "ulang", "mati", "escalate")):
            v[0] = 1.0
        if any(w in low for w in ("deploy", "production", "rilis", "tayang")):
            v[1] = 1.0
        if any(w in low for w in ("booking", "cancel", "slot", "batal", "jadwal", "reservasi")):
            v[2] = 1.0
        return v

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def test_hybrid_search_finds_indonesian_synonym_with_zero_bm25_overlap(docs_dir):
    """Semantic + BM25 RRF finds 'booking' doc when user asks in Indonesian synonyms."""
    embedder = _FakeEmbedder()
    index = build_index(docs_dir, embedder=embedder)
    assert index["version"] == 2
    assert index["embedding_model"] == "fake-embedding-001"
    assert len(index["embeddings"]) == index["chunk_count"]

    # Pure BM25 misses Indonesian phrasing ("batal jadwal reservasi") against English doc.
    bm25_only = Retriever(index)
    assert bm25_only.search("bagaimana cara batal jadwal reservasi") == []

    # Hybrid retriever finds the booking cancellation chunk via semantic similarity!
    hybrid = Retriever(index, embedder=embedder)
    results = hybrid.search("bagaimana cara batal jadwal reservasi")
    assert results
    assert results[0]["doc"] == "features/booking.md"
    assert results[0]["retrieval_mode"] == "hybrid"
    assert results[0]["semantic_score"] >= 0.9


def test_hybrid_search_unrelated_query_still_returns_empty(docs_dir):
    """Anti-hallucination guardrail: neither BM25 nor cosine passes threshold -> []."""
    embedder = _FakeEmbedder()
    retriever = Retriever.from_docs_dir(docs_dir, embedder=embedder)
    assert retriever.search("cuaca jakarta hari ini hujan tidak") == []


def test_hybrid_search_falls_back_to_bm25_when_embedder_fails(docs_dir):
    """If the embedding API fails at query time, search degrades cleanly to BM25."""
    embedder = _FakeEmbedder()
    index = build_index(docs_dir, embedder=embedder)

    class _FailingEmbedder:
        def embed_query(self, text: str):
            raise RuntimeError("transient network error")

    retriever = Retriever(index, embedder=_FailingEmbedder())
    results = retriever.search("how do I restart the API service")
    assert results
    assert results[0]["doc"] == "runbooks/api-down.md"
