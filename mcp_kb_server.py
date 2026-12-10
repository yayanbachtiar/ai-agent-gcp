"""Stdio MCP server for managing GCP AI Agent Knowledge Base from Command Code.

Tools exposed:
- ``list_kb_docs``: list markdown docs under ``knowledge/``
- ``read_kb_doc``: read one markdown doc safely
- ``search_kb``: test BM25 retrieval against ``data/kb_index.json``
- ``upsert_kb_section``: create or update a ``##`` feature-flow section (with optional web URL)
  and automatically rebuild ``data/kb_index.json``
- ``rebuild_kb_index``: rebuild ``data/kb_index.json`` from ``knowledge/``
"""

from __future__ import annotations

import json
import os
import re
import sys

ROOT_DIR = os.path.abspath(
    os.environ.get("OPS_KB_ROOT") or os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, ROOT_DIR)

from agent.retrieval import build_index, save_index
from agent.tools import answer_from_docs

DOCS_DIR = os.path.join(ROOT_DIR, "knowledge")
INDEX_PATH = os.path.join(ROOT_DIR, "data", "kb_index.json")


def _safe_kb_path(rel_path: str) -> tuple[str, str]:
    """Resolve *rel_path* inside ``knowledge/``; blocks traversal & non-.md files."""
    clean = (rel_path or "").strip().replace("\\", "/").lstrip("/")
    if not clean or ".." in clean.split("/"):
        raise ValueError(f"unsafe KB path: {rel_path!r}")
    if not clean.endswith(".md"):
        clean += ".md"
    full = os.path.abspath(os.path.join(DOCS_DIR, clean))
    docs_abs = os.path.abspath(DOCS_DIR)
    if not (full == docs_abs or full.startswith(docs_abs + os.sep)):
        raise ValueError(f"path escapes knowledge/: {rel_path!r}")
    return clean, full


def _reindex() -> dict:
    index = build_index(DOCS_DIR)
    save_index(index, INDEX_PATH)
    return {
        "index_path": INDEX_PATH,
        "chunk_count": index["chunk_count"],
        "doc_count": len({c["doc"] for c in index["chunks"]}),
    }


def list_kb_docs_impl(category: str = "") -> str:
    cat = (category or "").strip().strip("/")
    docs: list[str] = []
    for root, _dirs, files in os.walk(DOCS_DIR):
        for name in sorted(files):
            if not name.endswith(".md"):
                continue
            rel = os.path.relpath(os.path.join(root, name), DOCS_DIR).replace("\\", "/")
            if cat and not rel.startswith(cat + "/") and rel != cat:
                continue
            docs.append(rel)
    return json.dumps({"ok": True, "count": len(docs), "docs": sorted(docs)}, ensure_ascii=False)


def read_kb_doc_impl(rel_path: str) -> str:
    try:
        clean, full = _safe_kb_path(rel_path)
    except ValueError as exc:
        return json.dumps({"ok": False, "error": str(exc)})
    if not os.path.exists(full):
        return json.dumps({"ok": False, "error": f"doc not found: {clean}"})
    with open(full, encoding="utf-8") as fh:
        content = fh.read()
    return json.dumps({"ok": True, "path": clean, "content": content}, ensure_ascii=False)


def search_kb_impl(query: str, top_k: int = 5) -> str:
    res = answer_from_docs(
        query,
        docs_dir=DOCS_DIR,
        index_path=INDEX_PATH if os.path.exists(INDEX_PATH) else None,
        top_k=min(max(1, int(top_k)), 10),
    )
    return json.dumps(res, ensure_ascii=False)


def upsert_kb_section_impl(
    rel_path: str,
    section_heading: str,
    content: str,
    doc_title: str = "",
    url: str = "",
) -> str:
    """Create or replace a ``## section_heading`` block in a KB markdown file and re-index."""
    try:
        clean, full = _safe_kb_path(rel_path)
    except ValueError as exc:
        return json.dumps({"ok": False, "error": str(exc)})

    heading = (section_heading or "").strip().lstrip("#").strip()
    body = (content or "").strip()
    if not heading or not body:
        return json.dumps(
            {"ok": False, "error": "section_heading and content must not be empty"}
        )

    section_lines = [f"## {heading}", ""]
    if (url or "").strip():
        section_lines.append(f"- **Link:** {url.strip()}")
        section_lines.append("")
    section_lines.append(body)
    new_block = "\n".join(section_lines).rstrip() + "\n"

    os.makedirs(os.path.dirname(full), exist_ok=True)
    if os.path.exists(full):
        with open(full, encoding="utf-8") as fh:
            existing = fh.read()
        pattern = re.compile(
            rf"(?ms)^##\s+{re.escape(heading)}\s*\n.*?(?=^##\s+|\Z)"
        )
        if pattern.search(existing):
            updated_text = pattern.sub(new_block + "\n", existing, count=1)
            mode = "updated_section"
        else:
            sep = "\n\n" if existing.strip() else ""
            updated_text = existing.rstrip() + sep + new_block
            mode = "appended_section"
    else:
        title = (doc_title or "").strip() or os.path.splitext(os.path.basename(clean))[0].replace("-", " ").title()
        updated_text = f"# {title}\n\n{new_block}"
        mode = "created_doc"

    with open(full, "w", encoding="utf-8") as fh:
        fh.write(updated_text.rstrip() + "\n")

    idx_stats = _reindex()
    return json.dumps(
        {
            "ok": True,
            "mode": mode,
            "path": clean,
            "section": heading,
            **idx_stats,
        },
        ensure_ascii=False,
    )


def rebuild_kb_index_impl() -> str:
    return json.dumps({"ok": True, **_reindex()}, ensure_ascii=False)


def build_mcp_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("ops-kb")

    @mcp.tool()
    def list_kb_docs(category: str = "") -> str:
        """List markdown knowledge base files (optional category: runbooks, architecture, features)."""
        return list_kb_docs_impl(category)

    @mcp.tool()
    def read_kb_doc(rel_path: str) -> str:
        """Read a markdown knowledge base document by relative path (e.g. 'runbooks/example-runbook.md')."""
        return read_kb_doc_impl(rel_path)

    @mcp.tool()
    def search_kb(query: str, top_k: int = 5) -> str:
        """Search the indexed knowledge base using BM25 and return matching chunks with citations."""
        return search_kb_impl(query, top_k=top_k)

    @mcp.tool()
    def upsert_kb_section(
        rel_path: str,
        section_heading: str,
        content: str,
        doc_title: str = "",
        url: str = "",
    ) -> str:
        """Create or update a '## section_heading' feature-flow section in knowledge/<rel_path> (with optional web URL) and auto-rebuild data/kb_index.json."""
        return upsert_kb_section_impl(
            rel_path=rel_path,
            section_heading=section_heading,
            content=content,
            doc_title=doc_title,
            url=url,
        )

    @mcp.tool()
    def rebuild_kb_index() -> str:
        """Rebuild data/kb_index.json from all markdown files under knowledge/."""
        return rebuild_kb_index_impl()

    return mcp


if __name__ == "__main__":
    build_mcp_server().run(transport="stdio")
