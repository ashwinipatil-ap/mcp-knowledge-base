"""Retrieval evaluation harness.

Most portfolio RAG projects *build* a retriever. Very few *measure* one.
This module is the differentiator: it runs a labelled query set through the
pipeline and reports standard information-retrieval metrics, and it compares
retrieval modes (dense vs sparse vs hybrid, with/without reranking) so you can
show — with numbers — that each stage of the pipeline actually helps.

Metrics implemented:
  * Recall@k — did the relevant document appear in the top k results?
  * MRR      — Mean Reciprocal Rank: 1/rank of the first relevant hit.
  * nDCG@k   — Normalised Discounted Cumulative Gain: rank-weighted quality.

Run as a script:  python -m kb_mcp.evaluate
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .store import HybridStore


@dataclass
class EvalQuery:
    """A labelled evaluation example."""

    query: str
    relevant_titles: set[str]   # document titles that count as correct hits


# A small gold set keyed to the sample_docs corpus. In a real project this
# would be a larger, independently-labelled file — the structure is the point.
GOLD_SET: list[EvalQuery] = [
    EvalQuery("how does retrieval augmented generation work", {"rag_basics"}),
    EvalQuery("what is reciprocal rank fusion", {"hybrid_retrieval"}),
    EvalQuery("why combine BM25 with vector search", {"hybrid_retrieval"}),
    EvalQuery("what are MCP tools resources and prompts", {"mcp_overview"}),
    EvalQuery("what makes a strong portfolio project", {"interview_tips"}),
    EvalQuery("how are documents split into chunks", {"rag_basics"}),
    EvalQuery("what transport does MCP use for desktop", {"mcp_overview"}),
    EvalQuery("how to measure retrieval quality", {"hybrid_retrieval"}),
]


# --------------------------------------------------------------------------
# Metric functions
#
# Relevance is defined at the *document* level, but one document yields many
# chunks, so the retriever can return several results with the same title.
# We therefore dedupe retrieved titles to their first (best-ranked)
# occurrence before scoring — this keeps every metric on a clean [0, 1] scale.
# --------------------------------------------------------------------------
def _dedupe_titles(titles: list[str]) -> list[str]:
    """Collapse repeated titles, keeping each title's first occurrence."""
    seen: set[str] = set()
    out: list[str] = []
    for t in titles:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def recall_at_k(retrieved_titles: list[str], relevant: set[str], k: int) -> float:
    """1.0 if any relevant title is within the top-k results, else 0.0."""
    titles = _dedupe_titles(retrieved_titles)
    return 1.0 if set(titles[:k]) & relevant else 0.0


def reciprocal_rank(retrieved_titles: list[str], relevant: set[str]) -> float:
    """1 / (rank of first relevant result), or 0 if none retrieved."""
    titles = _dedupe_titles(retrieved_titles)
    for rank, title in enumerate(titles, start=1):
        if title in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_titles: list[str], relevant: set[str], k: int) -> float:
    """Normalised Discounted Cumulative Gain over binary relevance.

    Always returns a value in [0, 1].
    """
    titles = _dedupe_titles(retrieved_titles)
    dcg = 0.0
    for i, title in enumerate(titles[:k]):
        if title in relevant:
            dcg += 1.0 / math.log2(i + 2)  # +2 because i is 0-indexed
    # Ideal DCG: all relevant docs ranked first.
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


# --------------------------------------------------------------------------
# Evaluation runner
# --------------------------------------------------------------------------
def evaluate_mode(
    store: HybridStore,
    mode: str,
    rerank: bool,
    k: int = 4,
    gold: list[EvalQuery] | None = None,
) -> dict:
    """Run the whole gold set through one configuration and average metrics."""
    gold = gold or GOLD_SET
    recalls, rrs, ndcgs = [], [], []
    for example in gold:
        results = store.search(
            example.query, top_k=k, mode=mode, rerank=rerank
        )
        titles = [r.chunk.doc_title for r in results]
        recalls.append(recall_at_k(titles, example.relevant_titles, k))
        rrs.append(reciprocal_rank(titles, example.relevant_titles))
        ndcgs.append(ndcg_at_k(titles, example.relevant_titles, k))
    n = len(gold)
    return {
        "config": f"{mode}{'+rerank' if rerank else ''}",
        f"recall@{k}": sum(recalls) / n,
        "mrr": sum(rrs) / n,
        f"ndcg@{k}": sum(ndcgs) / n,
    }


def run_comparison(store: HybridStore, k: int = 4) -> list[dict]:
    """Evaluate every retrieval configuration and return a results table."""
    configs = [
        ("sparse", False),
        ("dense", False),
        ("hybrid", False),
        ("hybrid", True),   # the full pipeline
    ]
    return [evaluate_mode(store, mode, rr, k=k) for mode, rr in configs]


def format_table(rows: list[dict], k: int = 4) -> str:
    """Render the comparison as a readable fixed-width table."""
    header = f"{'config':<18}{'recall@'+str(k):>12}{'mrr':>10}{'ndcg@'+str(k):>12}"
    lines = [header, "-" * len(header)]
    for row in rows:
        lines.append(
            f"{row['config']:<18}"
            f"{row[f'recall@{k}']:>12.3f}"
            f"{row['mrr']:>10.3f}"
            f"{row[f'ndcg@{k}']:>12.3f}"
        )
    return "\n".join(lines)


def main() -> None:
    """Build the index from sample_docs and print the evaluation table."""
    from pathlib import Path

    store = HybridStore()
    docs_dir = Path("sample_docs")
    if not docs_dir.exists():
        print("sample_docs/ not found — run from the project root.")
        return
    for path in sorted(docs_dir.glob("*.md")):
        store.add_document(path.stem, path.read_text(encoding="utf-8"))

    print(f"\nIndexed {store.stats()['documents']} documents, "
          f"{store.stats()['chunks']} chunks")
    print(f"Embedder: {store.stats()['embedder']}  |  "
          f"Reranker: {store.stats()['reranker']}\n")
    print("Retrieval quality by configuration")
    print("(higher is better for every metric)\n")
    rows = run_comparison(store, k=4)
    print(format_table(rows, k=4))
    print(
        "\nReading the table: each row adds one capability. A well-built "
        "pipeline should show metrics rising as you go from a single "
        "retriever to hybrid fusion to hybrid + reranking."
    )


if __name__ == "__main__":
    main()
