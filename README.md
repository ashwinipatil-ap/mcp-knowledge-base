# 🧠 Hybrid-Retrieval Knowledge Base — MCP Server

A production-style **RAG knowledge base** exposed to any LLM through the
**Model Context Protocol (MCP)**. Drop in your documents and an MCP-compatible
host — Claude Desktop, an IDE, an agent — can search them with a real
two-stage hybrid retrieval pipeline.

> Built as an AI/ML engineering portfolio project: hybrid retrieval, BM25,
> dense embeddings, Reciprocal Rank Fusion, cross-encoder reranking, and a
> proper evaluation harness — all wired into the MCP protocol.

---

## Why this project stands out

| Decision | What it signals to an interviewer |
|---|---|
| **Two-stage hybrid pipeline** — dense + BM25 → RRF → cross-encoder rerank | You know what production RAG actually looks like, not just `vectordb.search()`. |
| **Evaluation harness** — Recall@k, MRR, nDCG across 4 configs | You can *measure* an ML system. This is the senior-vs-junior line. |
| **BM25 implemented from scratch** | You understand lexical retrieval, not just how to import a library. |
| **RRF implemented from scratch** | You can explain why score-fusion needs rank, not raw scores. |
| **Full MCP surface** — 4 Tools, 2 Resources, 1 Prompt | You understand the whole protocol. |
| **Graceful degradation** — neural backends with pure-Python fallbacks | Real dependency judgment; the project always runs. |
| **27 unit tests + a real end-to-end client check** | You care about correctness. |

---

## The retrieval pipeline

```
              query
                │
        ┌───────┴────────┐
        ▼                ▼
  dense retrieval    sparse retrieval
  (embeddings,       (BM25, lexical —
   cosine sim)        catches exact tokens)
        │                │
        └───────┬────────┘
                ▼
     Reciprocal Rank Fusion        ← fuses ranked lists, no score normalisation
                │
                ▼
     cross-encoder reranking       ← precision stage on the top candidates
                │
                ▼
          top-k results
```

Each stage exists for a reason:
- **Dense** retrieval catches paraphrases and semantic matches.
- **BM25** catches exact tokens dense search silently misses — error codes, IDs, rare terms.
- **RRF** fuses the two ranked lists robustly; BM25 scores and cosine scores live on different scales, so it fuses *ranks*, not scores.
- **Reranking** runs an expensive, accurate cross-encoder over only the small candidate pool.

---

## Project layout

| File | Responsibility |
|---|---|
| `src/kb_mcp/server.py` | MCP entry point — 4 tools, 2 resources, 1 prompt |
| `src/kb_mcp/store.py` | Hybrid store — fusion, candidate selection, rerank orchestration |
| `src/kb_mcp/embeddings.py` | Dense embedding backends (neural + hashing fallback), batching, cache |
| `src/kb_mcp/bm25.py` | From-scratch Okapi BM25 sparse retriever |
| `src/kb_mcp/rerank.py` | Cross-encoder reranker + lexical fallback |
| `src/kb_mcp/evaluate.py` | Evaluation harness — Recall@k, MRR, nDCG |
| `tests/test_kb.py` | 27 unit tests |

---

## Quick start

Requires **Python 3.10+**.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .

pytest                             # 27 passing tests
python -m kb_mcp.evaluate          # retrieval-quality comparison table
npx @modelcontextprotocol/inspector python -m kb_mcp.server
```

The server auto-indexes everything in `sample_docs/` on first run.

### Recommended: enable the neural backends

```bash
pip install -e ".[neural]"         # sentence-transformers
```

This upgrades the dense embedder to a real neural model and the reranker to a
real cross-encoder — **no code change required**, the factory functions detect
it. Without it the project still runs end-to-end on lexical fallbacks.

---

## Connecting to Claude Desktop

Add to `claude_desktop_config.json`
(`~/Library/Application Support/Claude/` on macOS,
`%APPDATA%\Claude\` on Windows):

```json
{
  "mcpServers": {
    "knowledge-base": {
      "command": "python",
      "args": ["-m", "kb_mcp.server"],
      "env": {
        "PYTHONPATH": "/absolute/path/to/mcp-knowledge-base/src",
        "KB_DOCS_DIR": "/absolute/path/to/mcp-knowledge-base/sample_docs"
      }
    }
  }
}
```

Restart Claude Desktop, then ask: *"Search my knowledge base for why hybrid
retrieval beats pure vector search."*

---

## MCP capabilities exposed

**Tools**
- `search_knowledge_base(query, top_k, mode)` — hybrid retrieval; `mode` can be `hybrid`/`dense`/`sparse` to compare retrievers
- `add_document(title, content)` — index into both the dense and BM25 indexes
- `knowledge_base_stats()` — inspect index + active backends
- `evaluate_retrieval()` — run the eval harness and return the metrics table

**Resources** — `kb://documents`, `kb://stats`
**Prompts** — `answer_from_kb(question)`

---

## Configuration

| Env var | Default | Purpose |
|---|---|---|
| `KB_DOCS_DIR` | `sample_docs` | Folder to auto-index (`.txt`, `.md`) |
| `KB_INDEX_PATH` | `.kb_index.json` | Where the persisted index is stored |