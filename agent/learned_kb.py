"""Permanent self-learning Knowledge Base backed by Firestore or local JSON.

Safety model:
- The LLM/agent can NEVER write to Firestore or ``data/learned_kb.json`` directly.
  It can only call ``propose_add_kb``, which validates the entry and creates a
  ``pending`` approval record for the designated approver.
- Only after the approver clicks Approve -> Execute does ``execute_action`` re-validate
  the payload and persist it permanently to Firestore (collection ``learned_kb``,
  no TTL) or ``LEARNED_KB_PATH``.
- Stored entries are merged at query time into :func:`agent.tools.answer_from_docs`
  so new knowledge becomes searchable immediately without redeploying.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone

from .retrieval import DEFAULT_EMBEDDING_MODEL, chunk_markdown

LEARNED_KB_COLLECTION = "learned_kb"

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,62}$")
_CATEGORY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,31}$")
_NON_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify(text: str, max_len: int = 56) -> str:
    cleaned = _NON_SLUG_RE.sub("-", (text or "").strip().lower()).strip("-")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("-")
    return cleaned


def validate_candidate_kb_entry(
    title: str,
    category: str,
    content: str,
    *,
    slug: str = "",
    tags: list[str] | None = None,
    source: str = "",
) -> dict:
    """Validate and normalize a proposed learned-KB entry."""
    clean_title = " ".join((title or "").split()).strip()
    if len(clean_title) < 3:
        raise ValueError("KB title must be at least 3 characters")
    if len(clean_title) > 120:
        clean_title = clean_title[:120].strip()

    raw_cat = _slugify(category or "general", max_len=32) or "general"
    if not _CATEGORY_RE.match(raw_cat):
        raise ValueError(
            f"invalid KB category {category!r} (use 2-32 lowercase letters, digits, hyphens, underscores)"
        )

    clean_content = (content or "").strip()
    if len(clean_content) < 10:
        raise ValueError("KB content must be at least 10 characters")
    if len(clean_content) > 8000:
        raise ValueError("KB content must be at most 8000 characters")

    clean_slug = _slugify(slug, max_len=63) if (slug or "").strip() else _slugify(clean_title, max_len=63)
    if not clean_slug or not _SLUG_RE.match(clean_slug):
        raise ValueError(
            f"invalid KB slug {slug!r} (use 2-63 lowercase letters, digits, hyphens, underscores)"
        )

    clean_tags: list[str] = []
    seen_tags: set[str] = set()
    for raw_tag in tags or []:
        t = str(raw_tag or "").strip().lower()
        if t and t not in seen_tags:
            seen_tags.add(t)
            clean_tags.append(t)
        if len(clean_tags) >= 10:
            break

    clean_source = " ".join((source or "").split()).strip()[:200]

    return {
        "slug": clean_slug,
        "title": clean_title,
        "category": raw_cat,
        "content": clean_content,
        "tags": clean_tags,
        "source": clean_source,
    }


def _compute_entry_embeddings(
    spec: dict,
    *,
    embedder=None,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> tuple[list[list[float]], str]:
    """Best-effort chunk embeddings for a learned KB entry."""
    if embedder is None:
        return [], ""
    relpath = f"learned/{spec['category']}/{spec['slug']}.md"
    markdown = f"## {spec['title']}\n\n{spec['content']}"
    chunks = chunk_markdown(relpath, markdown)
    if not chunks:
        return [], ""
    try:
        texts = [f"{c['section']}\n{c['text']}" for c in chunks]
        vectors = embedder.embed_documents(texts)
        if isinstance(vectors, list) and len(vectors) == len(chunks):
            model_name = getattr(embedder, "model", embedding_model) or embedding_model
            return vectors, model_name
    except Exception:  # noqa: BLE001 - never block KB save if embedding fails
        pass
    return [], ""


def _doc_id(spec: dict) -> str:
    return f"{spec['category']}__{spec['slug']}"


class FileLearnedKBStore:
    """Atomic JSON file store for approver-verified learned KB entries."""

    backend = "file"

    def __init__(self, kb_path: str = "data/learned_kb.json"):
        self.kb_path = kb_path

    def _read_all(self) -> dict[str, dict]:
        if not self.kb_path or not os.path.exists(self.kb_path):
            return {}
        try:
            with open(self.kb_path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return {}
        entries = data.get("entries") if isinstance(data, dict) else None
        return dict(entries) if isinstance(entries, dict) else {}

    def list_entries(self) -> list[dict]:
        entries = self._read_all()
        items = [
            item
            for item in entries.values()
            if isinstance(item, dict)
            and item.get("enabled", True)
            and item.get("title")
            and item.get("content")
        ]
        items.sort(key=lambda d: str(d.get("created_at", "")))
        return items

    def save_entry(
        self,
        spec: dict,
        *,
        approved_by: str = "",
        embedder=None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> dict:
        entries = self._read_all()
        key = _doc_id(spec)
        existed = key in entries
        prev = entries.get(key) if isinstance(entries.get(key), dict) else {}
        now = _now()
        vectors, emb_model = _compute_entry_embeddings(
            spec, embedder=embedder, embedding_model=embedding_model
        )

        entries[key] = {
            "id": key,
            "slug": spec["slug"],
            "title": spec["title"],
            "category": spec["category"],
            "content": spec["content"],
            "tags": list(spec.get("tags") or []),
            "source": spec.get("source") or "",
            "enabled": True,
            "approved_by": approved_by,
            "created_at": prev.get("created_at") or now,
            "updated_at": now,
            "embedding_model": emb_model,
            "embeddings": vectors,
        }

        parent = os.path.dirname(os.path.abspath(self.kb_path)) or "."
        os.makedirs(parent, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".learned_kb_", suffix=".json", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_fh:
                json.dump({"version": 1, "entries": entries}, tmp_fh, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.kb_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

        return {
            "backend": self.backend,
            "path": self.kb_path,
            "id": key,
            "title": spec["title"],
            "category": spec["category"],
            "updated": existed,
            "approved_by": approved_by,
        }


class FirestoreLearnedKBStore:
    """Permanent (no-TTL) Firestore store for approver-verified learned KB entries."""

    backend = "firestore"

    def __init__(
        self,
        client=None,
        project_id: str | None = None,
        database: str = "(default)",
    ):
        if client is not None:
            self._client = client
        else:
            from .firestore_store import FirestoreUnavailableError, _firestore

            if _firestore is None:
                raise FirestoreUnavailableError("google-cloud-firestore is not installed")
            try:
                self._client = _firestore.Client(
                    project=project_id or None,
                    database=database or "(default)",
                )
            except Exception as exc:  # noqa: BLE001
                raise FirestoreUnavailableError(
                    f"Firestore learned_kb unavailable: {exc}"
                ) from exc
        self._collection = self._client.collection(LEARNED_KB_COLLECTION)

    def list_entries(self) -> list[dict]:
        docs = self._collection.where("enabled", "==", True).stream()
        items: list[dict] = []
        for doc in docs:
            data = doc.to_dict() or {}
            if data.get("title") and data.get("content"):
                items.append(data)
        items.sort(key=lambda d: str(d.get("created_at", "")))
        return items

    def save_entry(
        self,
        spec: dict,
        *,
        approved_by: str = "",
        embedder=None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> dict:
        now = _now()
        key = _doc_id(spec)
        doc_ref = self._collection.document(key)
        snap = doc_ref.get()
        existed = bool(getattr(snap, "exists", False))
        prev = snap.to_dict() if existed else {}
        vectors, emb_model = _compute_entry_embeddings(
            spec, embedder=embedder, embedding_model=embedding_model
        )

        payload = {
            "id": key,
            "slug": spec["slug"],
            "title": spec["title"],
            "category": spec["category"],
            "content": spec["content"],
            "tags": list(spec.get("tags") or []),
            "source": spec.get("source") or "",
            "enabled": True,
            "approved_by": approved_by,
            "created_at": (prev or {}).get("created_at") or now,
            "updated_at": now,
            "embedding_model": emb_model,
            "embeddings": vectors,
        }
        doc_ref.set(payload)
        return {
            "backend": self.backend,
            "collection": LEARNED_KB_COLLECTION,
            "id": key,
            "title": spec["title"],
            "category": spec["category"],
            "updated": existed,
            "approved_by": approved_by,
        }


def make_learned_kb_store(settings):
    """Build the learned-KB store (`firestore` or `file`, with graceful fallback)."""
    backend = getattr(settings, "learned_kb_backend", "file") or "file"
    kb_path = getattr(settings, "learned_kb_path", "data/learned_kb.json") or "data/learned_kb.json"
    if backend == "firestore":
        from .firestore_store import FirestoreUnavailableError

        try:
            return FirestoreLearnedKBStore(
                project_id=getattr(settings, "gcp_project_id", "") or None,
                database=getattr(settings, "firestore_database", "(default)") or "(default)",
            )
        except FirestoreUnavailableError as exc:
            print(
                f"WARNING: {exc} — falling back to local learned KB file ({kb_path}).",
                file=sys.stderr,
            )
            return FileLearnedKBStore(kb_path)
    return FileLearnedKBStore(kb_path)


def entries_to_chunks(entries: list[dict]) -> tuple[list[dict], list[list[float]]]:
    """Convert stored learned-KB entries into retrieval chunks (+ optional embeddings)."""
    all_chunks: list[dict] = []
    all_vectors: list[list[float]] = []
    embeddings_complete = True

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        title = str(entry.get("title") or "").strip()
        content = str(entry.get("content") or "").strip()
        category = str(entry.get("category") or "general").strip() or "general"
        slug = str(entry.get("slug") or _slugify(title) or "note").strip()
        if not title or not content:
            continue

        relpath = f"learned/{category}/{slug}.md"
        markdown = f"## {title}\n\n{content}"
        chunks = chunk_markdown(relpath, markdown)
        if not chunks:
            continue

        all_chunks.extend(chunks)
        stored_vecs = entry.get("embeddings")
        if (
            embeddings_complete
            and isinstance(stored_vecs, list)
            and len(stored_vecs) == len(chunks)
            and all(isinstance(v, list) and v for v in stored_vecs)
        ):
            all_vectors.extend(stored_vecs)
        else:
            embeddings_complete = False

    if not embeddings_complete:
        return all_chunks, []
    return all_chunks, all_vectors


_LEARN_CMD_RE = re.compile(r"^learn(?:\s+([\s\S]+))?$", re.I)
_CATEGORY_PREFIX_RE = re.compile(r"^\[([a-z0-9_-]{2,32})\]\s+(.+)$", re.I)


def parse_learn_slash_command(raw_text: str) -> dict | None:
    """Parse ``/ops learn ...`` into a structured or free-form learn payload.

    Supports:
    - ``/ops learn [category] Title | Content`` (deterministic zero-LLM path)
    - ``/ops learn <freeform note>`` (LLM-assisted structuring via ``propose_add_kb``)
    """
    m = _LEARN_CMD_RE.match((raw_text or "").strip())
    if not m:
        return None
    body = (m.group(1) or "").strip()
    if not body:
        return {"mode": "help"}

    if "|" in body:
        left, right = body.split("|", 1)
        left = left.strip()
        content = right.strip()
        category = "general"
        cat_match = _CATEGORY_PREFIX_RE.match(left)
        if cat_match:
            category = cat_match.group(1).strip().lower()
            title = cat_match.group(2).strip()
        else:
            title = left
        return {
            "mode": "structured",
            "category": category,
            "title": title,
            "content": content,
        }

    return {"mode": "freeform", "text": body}

