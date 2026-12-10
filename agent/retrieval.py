"""Local BM25 retrieval over the markdown knowledge base.

No external vector DB, no new dependencies — pure stdlib. Documents are
chunked by markdown heading, indexed by ``agent.ingest``, and searched with
BM25 (k1=1.5, b=0.75). The index is stored as JSON; the retriever loads it
and scores queries deterministically, so results are reproducible and
testable.

Relevance rule: a query whose best chunk scores below ``MIN_SCORE`` counts
as "not found" — the agent must then answer "I don't know based on the
docs" instead of hallucinating.
"""

from __future__ import annotations

import json
import math
import os
import re

# Chunks scoring below this are treated as "not found".
MIN_SCORE = 1.0
MIN_COSINE_SIMILARITY = 0.52
RRF_K = 60
DEFAULT_TOP_K = 3
MAX_CHUNK_CHARS = 1200
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Pure-Python cosine similarity between two numeric vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        norm_a += fa * fa
        norm_b += fb * fb
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


class GeminiEmbedder:
    """Thin Gemini embedding client (google-genai) for Hybrid RAG."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_EMBEDDING_MODEL,
        *,
        batch_size: int = 50,
    ):
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        self.api_key = api_key
        self.model = model or DEFAULT_EMBEDDING_MODEL
        self.batch_size = max(1, int(batch_size))
        from google import genai

        self._client = genai.Client(api_key=api_key)

    def _extract_vectors(self, response) -> list[list[float]]:
        embeddings = getattr(response, "embeddings", None) or []
        vectors: list[list[float]] = []
        for item in embeddings:
            vals = getattr(item, "values", None)
            if vals is None and isinstance(item, dict):
                vals = item.get("values")
            if vals is not None:
                vectors.append([round(float(x), 6) for x in vals])
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = self._client.models.embed_content(model=self.model, contents=batch)
            out.extend(self._extract_vectors(resp))
        return out

    def embed_query(self, text: str) -> list[float]:
        resp = self._client.models.embed_content(model=self.model, contents=text)
        vecs = self._extract_vectors(resp)
        return vecs[0] if vecs else []

# Small English + Indonesian stopword list. Domain words (restart, deploy,
# api, kyc, ...) are never stopwords.
STOPWORDS = frozenset(
    """
    a an the and or of to in on for with is are was were be been it its this that
    these those as at by from about into over after before between
    how what why when where which who do does did can could would should will
    shall may might i you he she we they me my your his her our their am
    apa yang di dan untuk dengan adalah dari ke pada sebagai oleh atau jika kalau
    sudah belum juga tidak ada ini itu saat ketika agar supaya bisa dapat harus
    akan saya kamu kita mereka dia beliau cara tolong
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")
_SKIP_SECTIONS = frozenset({
    "lihat juga",
    "see also",
    "related",
    "related docs",
    "related documents",
    "referensi terkait",
})
_MD_LINK_ONLY_RE = re.compile(r"^[\s\-*`.,;/a-zA-Z0-9_]+\.md[\s`.,;]*$")


def _is_navigation_only_chunk(section: str, body: str) -> bool:
    """True for 'See also' / 'Lihat juga' sections or pure .md file lists."""
    if section.strip().lower() in _SKIP_SECTIONS:
        return True
    non_empty = [line.strip() for line in body.splitlines() if line.strip()]
    if non_empty and all(".md" in line and _MD_LINK_ONLY_RE.match(line) for line in non_empty):
        return True
    return False


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, stopwords removed."""
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in STOPWORDS]


def chunk_markdown(doc_relpath: str, text: str) -> list[dict]:
    """Split a markdown document into chunks, one per heading section.

    Each chunk carries the source file and the section heading so answers can
    cite them. Over-long sections are split on paragraph boundaries.
    """
    chunks: list[dict] = []
    section = "(top)"
    buf: list[str] = []

    def flush() -> None:
        if not buf:
            return
        body = "\n".join(buf).strip()
        if not body or _is_navigation_only_chunk(section, body):
            return
        if len(body) <= MAX_CHUNK_CHARS:
            chunks.append({"doc": doc_relpath, "section": section, "text": body})
            return
        # Split long sections on blank lines, keeping pieces under the limit.
        piece: list[str] = []
        size = 0
        for para in body.split("\n\n"):
            if size + len(para) + 2 > MAX_CHUNK_CHARS and piece:
                chunks.append(
                    {"doc": doc_relpath, "section": section, "text": "\n\n".join(piece)}
                )
                piece, size = [], 0
            piece.append(para)
            size += len(para) + 2
        if piece:
            chunks.append(
                {"doc": doc_relpath, "section": section, "text": "\n\n".join(piece)}
            )

    for line in text.splitlines():
        match = _HEADING_RE.match(line.strip())
        if match:
            flush()
            buf = []
            section = match.group(2).strip()
        else:
            buf.append(line)
    flush()
    return chunks


def _build_bm25_index_dict(chunks: list[dict], docs_dir: str = "") -> dict:
    """Compute BM25 IDF and length stats for a list of chunks."""
    doc_count = len(chunks)
    doc_freq: dict[str, int] = {}
    lengths: list[int] = []
    for chunk in chunks:
        terms = set(tokenize(chunk["text"] + " " + chunk["section"]))
        lengths.append(len(tokenize(chunk["text"])))
        for term in terms:
            doc_freq[term] = doc_freq.get(term, 0) + 1

    avgdl = sum(lengths) / len(lengths) if lengths else 0.0
    idf = {
        term: math.log(1 + (doc_count - freq + 0.5) / (freq + 0.5))
        for term, freq in doc_freq.items()
    }
    return {
        "version": 1,
        "docs_dir": os.path.abspath(docs_dir) if docs_dir else "",
        "chunk_count": doc_count,
        "avgdl": avgdl,
        "idf": idf,
        "chunks": chunks,
    }


def merge_chunks_into_index(
    base_index: dict,
    extra_chunks: list[dict],
    extra_embeddings: list[list[float]] | None = None,
) -> dict:
    """Return a new index combining *base_index* with *extra_chunks* (+ optional embeddings)."""
    if not extra_chunks:
        return base_index

    base_chunks = list(base_index.get("chunks") or [])
    merged_chunks = base_chunks + list(extra_chunks)
    merged = _build_bm25_index_dict(merged_chunks, docs_dir=base_index.get("docs_dir", ""))

    base_embs = base_index.get("embeddings")
    if (
        isinstance(base_embs, list)
        and len(base_embs) == len(base_chunks)
        and isinstance(extra_embeddings, list)
        and len(extra_embeddings) == len(extra_chunks)
    ):
        merged["version"] = 2
        if base_index.get("embedding_model"):
            merged["embedding_model"] = base_index["embedding_model"]
        merged["embeddings"] = list(base_embs) + list(extra_embeddings)
    return merged


def build_index(
    docs_dir: str,
    *,
    embedder=None,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict:
    """Walk ``docs_dir`` for .md files, chunk them, compute BM25 IDF stats (+ optional embeddings)."""
    chunks: list[dict] = []
    for root, _dirs, files in os.walk(docs_dir):
        for name in sorted(files):
            if not name.endswith(".md"):
                continue
            path = os.path.join(root, name)
            relpath = os.path.relpath(path, docs_dir)
            with open(path, encoding="utf-8") as fh:
                chunks.extend(chunk_markdown(relpath, fh.read()))

    index = _build_bm25_index_dict(chunks, docs_dir=docs_dir)
    if embedder is not None and chunks:
        texts = [f"{c['section']}\n{c['text']}" for c in chunks]
        vectors = embedder.embed_documents(texts)
        if len(vectors) == len(chunks):
            index["version"] = 2
            index["embedding_model"] = getattr(embedder, "model", embedding_model)
            index["embeddings"] = vectors
    return index


def save_index(index: dict, index_path: str) -> None:
    parent = os.path.dirname(os.path.abspath(index_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=1)


def load_index(index_path: str) -> dict:
    with open(index_path, encoding="utf-8") as fh:
        return json.load(fh)


_ROLE_DENIED_PREFIXES: dict[str, tuple[str, ...]] = {
    "outlet": ("architecture/", "runbooks/", "devops/", "internal/"),
}
_CUSTOMER_ALLOWED_PREFIXES: tuple[str, ...] = ("public/", "customer/", "faq/")


def is_doc_allowed_for_role(doc_path: str, role: str | None) -> bool:
    """Return True if *doc_path* in knowledge/ is visible to *role*."""
    if not role or role in {"admin_devops", "admin_ho"}:
        return True
    norm = str(doc_path or "").replace("\\", "/").lstrip("/").lower()
    if role == "customer":
        return norm.startswith(_CUSTOMER_ALLOWED_PREFIXES) or norm.startswith(("public_", "faq_"))
    denied = _ROLE_DENIED_PREFIXES.get(role)
    if denied:
        return not norm.startswith(denied)
    return True


class Retriever:
    """Hybrid BM25 + Semantic (RRF) search over a built KB index."""

    def __init__(
        self,
        index: dict,
        *,
        embedder=None,
        min_cosine: float = MIN_COSINE_SIMILARITY,
    ):
        self.index = index
        self.chunks = index["chunks"]
        self.idf = index["idf"]
        self.avgdl = index["avgdl"] or 1.0
        self.k1 = 1.5
        self.b = 0.75
        self._embedder = embedder
        self.min_cosine = float(min_cosine)
        raw_embeddings = index.get("embeddings")
        self._embeddings: list[list[float]] = (
            raw_embeddings
            if isinstance(raw_embeddings, list) and len(raw_embeddings) == len(self.chunks)
            else []
        )
        # Pre-tokenize chunk texts once.
        self._chunk_terms: list[dict[str, int]] = []
        self._chunk_len: list[int] = []
        for chunk in self.chunks:
            terms = tokenize(chunk["text"] + " " + chunk["section"])
            counts: dict[str, int] = {}
            for term in terms:
                counts[term] = counts.get(term, 0) + 1
            self._chunk_terms.append(counts)
            self._chunk_len.append(len(terms) or 1)

    @property
    def has_embeddings(self) -> bool:
        return bool(self._embeddings)

    @classmethod
    def from_index_file(
        cls,
        index_path: str,
        *,
        embedder=None,
        min_cosine: float = MIN_COSINE_SIMILARITY,
    ) -> "Retriever":
        return cls(load_index(index_path), embedder=embedder, min_cosine=min_cosine)

    @classmethod
    def from_docs_dir(
        cls,
        docs_dir: str,
        *,
        embedder=None,
        min_cosine: float = MIN_COSINE_SIMILARITY,
    ) -> "Retriever":
        """Build the index in memory (used when no index file exists yet)."""
        return cls(
            build_index(docs_dir, embedder=embedder),
            embedder=embedder,
            min_cosine=min_cosine,
        )

    def _score(self, query_terms: list[str], chunk_idx: int) -> float:
        counts = self._chunk_terms[chunk_idx]
        length = self._chunk_len[chunk_idx]
        score = 0.0
        for term in set(query_terms):
            freq = counts.get(term, 0)
            if not freq:
                continue
            idf = self.idf.get(term, 0.0)
            denom = freq + self.k1 * (1 - self.b + self.b * length / self.avgdl)
            score += idf * (freq * (self.k1 + 1)) / denom
        return score

    def _search_semantic(self, query: str) -> list[tuple[int, float]]:
        if not self._embeddings or self._embedder is None or not (query or "").strip():
            return []
        try:
            q_vec = self._embedder.embed_query(query)
        except Exception:  # noqa: BLE001 - fall back seamlessly to BM25
            return []
        if not q_vec:
            return []
        hits: list[tuple[int, float]] = []
        for idx, doc_vec in enumerate(self._embeddings):
            sim = cosine_similarity(q_vec, doc_vec)
            if sim >= self.min_cosine:
                hits.append((idx, sim))
        hits.sort(key=lambda pair: pair[1], reverse=True)
        return hits

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        *,
        audience_role: str | None = None,
    ) -> list[dict]:
        """Top-k chunks via BM25 or Hybrid BM25+Semantic RRF. Empty list when not relevant."""
        if not self.chunks or not (query or "").strip():
            return []

        allowed_indices = {
            i
            for i, chunk in enumerate(self.chunks)
            if is_doc_allowed_for_role(chunk.get("doc", ""), audience_role)
        }
        if not allowed_indices:
            return []

        query_terms = tokenize(query)
        bm25_hits: list[tuple[int, float]] = []
        if query_terms:
            for i in range(len(self.chunks)):
                if i not in allowed_indices:
                    continue
                s = self._score(query_terms, i)
                if s >= MIN_SCORE:
                    bm25_hits.append((i, s))
            bm25_hits.sort(key=lambda pair: pair[1], reverse=True)

        sem_hits = [
            (idx, sim)
            for idx, sim in self._search_semantic(query)
            if idx in allowed_indices
        ]

        # Pure BM25 path (no embeddings available or embedder absent/failed).
        if not sem_hits:
            if not bm25_hits:
                return []
            return [
                {"score": round(score, 3), **self.chunks[idx]}
                for idx, score in bm25_hits[:top_k]
            ]

        # Hybrid path: Reciprocal Rank Fusion (RRF) over BM25 + Semantic rankings.
        bm25_scores = {idx: score for idx, score in bm25_hits}
        sem_scores = {idx: score for idx, score in sem_hits}
        rrf_scores: dict[int, float] = {}

        for rank, (idx, _score) in enumerate(bm25_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)
        for rank, (idx, _score) in enumerate(sem_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)

        ranked = sorted(
            rrf_scores.items(),
            key=lambda item: (item[1], sem_scores.get(item[0], 0.0), bm25_scores.get(item[0], 0.0)),
            reverse=True,
        )
        results: list[dict] = []
        for idx, rrf in ranked[:top_k]:
            entry = {
                "score": round(rrf, 5),
                "bm25_score": round(bm25_scores.get(idx, 0.0), 3),
                "semantic_score": round(sem_scores.get(idx, 0.0), 3),
                "retrieval_mode": "hybrid",
                **self.chunks[idx],
            }
            results.append(entry)
        return results
