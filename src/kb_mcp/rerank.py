"""Cross-encoder reranking — the precision stage of the pipeline.

Two-stage retrieval is the production standard:

  Stage 1 (recall)    : hybrid BM25 + dense search returns ~30-50 candidates
  Stage 2 (precision) : a cross-encoder rescoring the *top* candidates

A bi-encoder (used in stage 1) embeds the query and the document
*separately* — fast, but it never lets the two texts "see" each other.
A cross-encoder feeds the query and document **together** through a
transformer, so it can model fine-grained interactions. It is far more
accurate but too slow to run over the whole corpus — hence it only reranks
the small candidate set from stage 1.

If `sentence-transformers` is unavailable, we fall back to a lightweight
lexical-overlap reranker so the pipeline still demonstrably *has* a rerank
stage and the project still runs with zero heavy dependencies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from .bm25 import tokenize


class Reranker(ABC):
    """Abstract reranking stage."""

    name: str

    @abstractmethod
    def score(self, query: str, document: str) -> float:
        """Return a relevance score for a single (query, document) pair."""

    def rerank(
        self, query: str, documents: list[str], top_k: int
    ) -> list[tuple[int, float]]:
        """Rescore `documents` and return the top_k as `(index, score)`."""
        scored = [
            (i, self.score(query, doc)) for i, doc in enumerate(documents)
        ]
        scored.sort(key=lambda p: p[1], reverse=True)
        return scored[:top_k]


class CrossEncoderReranker(Reranker):
    """Neural cross-encoder reranker (optional, needs sentence-transformers)."""

    name = "CrossEncoderReranker"

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder  # lazy import

        self._model = CrossEncoder(model_name)

    def score(self, query: str, document: str) -> float:
        return float(self._model.predict([(query, document)])[0])

    def rerank(
        self, query: str, documents: list[str], top_k: int
    ) -> list[tuple[int, float]]:
        if not documents:
            return []
        # Batch all pairs in a single forward pass — far faster than looping.
        pairs = [(query, doc) for doc in documents]
        scores = self._model.predict(pairs)
        ranked = sorted(
            enumerate(float(s) for s in scores),
            key=lambda p: p[1],
            reverse=True,
        )
        return ranked[:top_k]


class LexicalOverlapReranker(Reranker):
    """Dependency-free fallback reranker.

    Scores a (query, document) pair by token-overlap (a Jaccard-style
    measure). Not as sharp as a cross-encoder, but it keeps the two-stage
    architecture intact when no ML libraries are installed.
    """

    name = "LexicalOverlapReranker"

    def score(self, query: str, document: str) -> float:
        q = set(tokenize(query))
        d = set(tokenize(document))
        if not q or not d:
            return 0.0
        intersection = len(q & d)
        union = len(q | d)
        # Blend Jaccard with query-coverage so longer docs are not penalised.
        jaccard = intersection / union
        coverage = intersection / len(q)
        return 0.5 * jaccard + 0.5 * coverage


def get_reranker() -> Reranker:
    """Return the best reranker available in the current environment."""
    try:
        return CrossEncoderReranker()
    except Exception:
        return LexicalOverlapReranker()
