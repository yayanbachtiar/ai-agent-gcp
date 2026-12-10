"""Ingest CLI: chunk the markdown knowledge base and build the BM25 index.

Usage (from the project root):

    python -m agent.ingest [--docs knowledge] [--index data/kb_index.json]

Re-run it after adding or editing docs — the agent loads the index file when
it exists, and falls back to building it in memory otherwise.
"""

from __future__ import annotations

import argparse
import os
import sys

from .retrieval import DEFAULT_EMBEDDING_MODEL, GeminiEmbedder, build_index, save_index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest markdown docs into the KB index.")
    parser.add_argument("--docs", default="knowledge", help="Docs folder (default: knowledge)")
    parser.add_argument(
        "--index", default="data/kb_index.json", help="Index output path (default: data/kb_index.json)"
    )
    parser.add_argument(
        "--with-embeddings",
        action="store_true",
        help="Compute Gemini semantic embeddings for Hybrid BM25+Vector search (requires GEMINI_API_KEY).",
    )
    parser.add_argument(
        "--embedding-model",
        default=os.environ.get("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        help=f"Gemini embedding model (default: {DEFAULT_EMBEDDING_MODEL})",
    )
    args = parser.parse_args(argv)

    if not os.path.isdir(args.docs):
        print(f"docs folder not found: {args.docs}", file=sys.stderr)
        return 1

    embedder = None
    if args.with_embeddings:
        from config import load_config

        cfg = load_config()
        api_key = cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            print("GEMINI_API_KEY is required when using --with-embeddings", file=sys.stderr)
            return 1
        embedder = GeminiEmbedder(api_key, model=args.embedding_model)

    index = build_index(args.docs, embedder=embedder, embedding_model=args.embedding_model)
    save_index(index, args.index)
    docs = {chunk["doc"] for chunk in index["chunks"]}
    mode = f"hybrid ({index.get('embedding_model')})" if index.get("embeddings") else "bm25-only"
    print(
        f"indexed {len(docs)} doc(s), {index['chunk_count']} chunk(s) [{mode}] "
        f"from {args.docs} -> {args.index}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
