"""kb_mcp server - the MCP entry point.

Wires the hybrid retrieval pipeline into the Model Context Protocol using the
official `mcp` SDK's high-level FastMCP API. Exposes the full protocol surface:

  * Tools     - actions the LLM can call (search, add, stats, evaluate)
  * Resources - read-only data the host can load into context
  * Prompts   - reusable prompt templates

Run it directly for stdio transport:

    python -m kb_mcp.server

or test it interactively with the MCP Inspector:

    npx @modelcontextprotocol/inspector python -m kb_mcp.server
"""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from .evaluate import format_table, run_comparison
from .store import HybridStore

# --------------------------------------------------------------------------
# Configuration (overridable via environment variables - a production habit)
# --------------------------------------------------------------------------
DOCS_DIR = Path(os.environ.get("KB_DOCS_DIR", "sample_docs")).expanduser()
INDEX_PATH = Path(os.environ.get("KB_INDEX_PATH", ".kb_index.json")).expanduser()

mcp = FastMCP("knowledge-base")
store = HybridStore()


# --------------------------------------------------------------------------
# Indexing helpers
# --------------------------------------------------------------------------
def _index_docs_folder() -> int:
    """Index every .txt / .md file in DOCS_DIR. Returns the document count."""
    if not DOCS_DIR.exists():
        return 0
    count = 0
    for path in sorted(DOCS_DIR.glob("**/*")):
        if path.suffix.lower() in {".txt", ".md"} and path.is_file():
            store.add_document(title=path.stem, text=path.read_text(encoding="utf-8"))
            count += 1
    return count


def _bootstrap() -> None:
    """Load a cached index if possible, otherwise build one from DOCS_DIR."""
    if store.load(INDEX_PATH):
        return
    if _index_docs_folder() > 0:
        store.save(INDEX_PATH)


# --------------------------------------------------------------------------
# Tools - the LLM can call these
# --------------------------------------------------------------------------
@mcp.tool()
def search_knowledge_base(query: str, top_k: int = 4, mode: str = "hybrid") -> str:
    """Search the knowledge base for passages relevant to a question.

    Uses a two-stage hybrid retrieval pipeline: dense (semantic) search and
    BM25 (lexical) search are fused with Reciprocal Rank Fusion, then a
    cross-encoder reranks the best candidates for precision.

    Use this whenever the user asks something that might be answered by the
    indexed documents.

    Args:
        query: A natural-language question or set of keywords.
        top_k: How many passages to return (1-10). Defaults to 4.
        mode:  Retrieval mode - "hybrid" (default, best), "dense" (semantic
               only), or "sparse" (keyword only). Use non-default modes only
               to compare retriever behaviour.
    """
    top_k = max(1, min(int(top_k), 10))
    mode = mode if mode in {"hybrid", "dense", "sparse"} else "hybrid"
    results = store.search(query, top_k=top_k, mode=mode, rerank=True)
    if not results:
        return "No documents are indexed yet. Use `add_document` first."

    lines = [f'Top {len(results)} results for: "{query}"  (pipeline: {results[0].stage})\n']
    for i, r in enumerate(results, start=1):
        snippet = r.chunk.text.strip().replace("\n", " ")
        if len(snippet) > 500:
            snippet = snippet[:500] + "..."
        lines.append(
            f"[{i}] source: {r.chunk.doc_title}\n"
            f"    rerank={r.score:.3f}  dense={r.dense_score:.3f}  "
            f"sparse={r.sparse_score:.3f}  fused={r.fused_score:.4f}\n"
            f"    {snippet}\n"
        )
    return "\n".join(lines)


@mcp.tool()
def add_document(title: str, content: str) -> str:
    """Add a new document to the knowledge base so it becomes searchable.

    The document is automatically chunked, embedded into the dense index,
    added to the BM25 lexical index, and persisted to disk.

    Args:
        title: A short human-readable name for the document.
        content: The full plain-text body of the document.
    """
    if not content.strip():
        return "Error: `content` is empty - nothing to index."
    summary = store.add_document(title=title.strip() or "untitled", text=content)
    store.save(INDEX_PATH)
    return (
        f"Indexed '{summary['title']}' "
        f"(id {summary['doc_id']}, {summary['chunks_added']} chunks) "
        "into both the dense and BM25 indexes. It is now searchable."
    )


@mcp.tool()
def knowledge_base_stats() -> str:
    """Report what is currently in the knowledge base.

    Returns document and chunk counts, the active embedding backend, the
    active reranker, and vector dimensionality.
    """
    s = store.stats()
    docs = store.list_documents()
    lines = [
        "Knowledge base status",
        "---------------------",
        f"documents : {s['documents']}",
        f"chunks    : {s['chunks']}",
        f"embedder  : {s['embedder']}",
        f"reranker  : {s['reranker']}",
        f"vector dim: {s['vector_dim']}",
    ]
    if docs:
        lines.append("\nIndexed documents:")
        for d in docs:
            lines.append(f"  - {d['title']}  ({d['chunks']} chunks)")
    return "\n".join(lines)


@mcp.tool()
def evaluate_retrieval() -> str:
    """Run the retrieval evaluation harness and report quality metrics.

    Compares four configurations (sparse, dense, hybrid, hybrid+rerank)
    against a labelled gold query set and reports Recall@k, MRR and nDCG@k.
    Use this to demonstrate, with numbers, that each pipeline stage helps.
    """
    rows = run_comparison(store, k=4)
    return (
        "Retrieval quality by configuration (higher is better)\n\n"
        + format_table(rows, k=4)
    )


# --------------------------------------------------------------------------
# Resources - read-only context the host can load
# --------------------------------------------------------------------------
@mcp.resource("kb://documents")
def list_all_documents() -> str:
    """A plain-text listing of every document in the knowledge base."""
    docs = store.list_documents()
    if not docs:
        return "The knowledge base is empty."
    return "\n".join(f"- {d['title']} (id {d['doc_id']})" for d in docs)


@mcp.resource("kb://stats")
def stats_resource() -> str:
    """Current index statistics as a loadable resource."""
    return knowledge_base_stats()


# --------------------------------------------------------------------------
# Prompts - reusable templates the host can offer the user
# --------------------------------------------------------------------------
@mcp.prompt()
def answer_from_kb(question: str) -> str:
    """A grounded-answer prompt: instructs the model to use only KB context."""
    return (
        "You are a careful research assistant. Use the `search_knowledge_base` "
        "tool to find relevant passages, then answer the question using ONLY "
        "the retrieved information. If the knowledge base does not contain the "
        "answer, say so explicitly - do not guess.\n\n"
        f"Question: {question}"
    )


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def main() -> None:
    _bootstrap()
    # stdio is the standard transport for desktop hosts like Claude Desktop.
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
