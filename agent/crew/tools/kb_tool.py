"""Knowledge base retrieval tool wrapping ``agent.tools.answer_from_docs``."""

from __future__ import annotations

import json
import os
from pydantic import BaseModel, Field

from agent.tools import answer_from_docs


def search_knowledge_base(
    query: str,
    docs_dir: str = "knowledge",
    index_path: str | None = None,
    top_k: int = 3,
) -> str:
    """Search internal Markdown runbooks and SOPs via BM25; returns JSON with citations."""
    resolved_index = index_path
    if resolved_index is None and os.path.exists("data/kb_index.json"):
        resolved_index = "data/kb_index.json"
    result = answer_from_docs(
        query,
        docs_dir=docs_dir,
        index_path=resolved_index,
        top_k=min(max(1, int(top_k)), 10),
    )
    return json.dumps(result, ensure_ascii=False)


class KbToolInput(BaseModel):
    query: str = Field(..., description="Keywords or question to search internal runbooks/SOPs.")
    top_k: int = Field(default=3, description="Number of chunks to retrieve (1 to 10).")


class _FallbackKbTool:
    name: str = "kb_tool"
    description: str = (
        "Search the internal Markdown knowledge base (architecture, SOPs, "
        "runbooks, troubleshooting) using BM25 and return cited chunks."
    )
    args_schema: type[BaseModel] = KbToolInput

    def __init__(self, settings):
        self._settings = settings

    def _run(self, query: str, top_k: int = 3) -> str:
        docs_dir = getattr(self._settings, "docs_dir", "knowledge")
        return search_knowledge_base(query, docs_dir=docs_dir, top_k=top_k)

    def run(self, **kwargs) -> str:
        return self._run(**kwargs)


def build_kb_tool(settings):
    """Build a CrewAI-compatible ``kb_tool`` instance."""
    try:
        from crewai.tools import BaseTool as CrewBaseTool
    except ImportError:
        return _FallbackKbTool(settings)

    class CrewKbTool(CrewBaseTool):
        name: str = "kb_tool"
        description: str = _FallbackKbTool.description
        args_schema: type[BaseModel] = KbToolInput

        def _run(self, query: str, top_k: int = 3) -> str:
            return _FallbackKbTool(settings)._run(query=query, top_k=top_k)

    return CrewKbTool()
