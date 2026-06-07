"""Hybrid retrieval store — the heart of the upgraded project.

Implements the production-standard two-stage RAG retrieval pipeline:

    query
      |
      +-- dense retrieval  (embeddings + cosine)   --+
      |                                             +-- Reciprocal Rank Fusion
      +-- sparse retrieval (BM25, lexical)         --+        |
      |                                                      v
      +---------------------------  cross-encoder reranking  --> top-k results

Why each stage exists:
  * Dense  catches paraphrases / semantic matches.
  * BM25   catches exact tokens dense search misses (codes, IDs, rare terms).
  * RRF    fuses the two ranked lists without needing score normalisation.
  * Rerank applies an expensive, accurate model to the small candidate set.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .bm25 import BM25Index
from .embeddings import Embedder, cosine_similarity, get_embedder
from .rerank import Reranker, get_reranker

# Default pipeline sizes - chosen from published hybrid-RAG ablations:
# retrieve a wide candidate pool, then let the reranker narrow it.
DENSE_CANDIDATES = 30
SPARSE_CANDIDATES = 30
RRF_K = 60  # RRF damping constant; 60 is the value from the original paper.


@dataclass
class Chunk:
    """A single retrievable unit of text."""

    id: str
    doc_id: str
    doc_title: str
    text: str
    vector: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "text": self.text,
            "vector": self.vector,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


@dataclass
class SearchResult:
    """A ranked result, carrying per-stage scores for transparency."""

    chunk: Chunk
    score: float                       # final score (reranker, or fused)
    dense_score: float = 0.0
    sparse_score: float = 0.0
    fused_score: float = 0.0
    stage: str = "hybrid"              # which pipeline produced the ranking


def chunk_text(text: str, chunk_size: int = 280, overlap: int = 60) -> list[str]:
    """Split `text` into overlapping word windows.

    Overlap (~20%) preserves context that would otherwise be cut mid-thought
    at a chunk boundary - a standard RAG technique.
    """
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if window:
            chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]], k: int = RRF_K
) -> dict[int, float]:
    """Fuse several ranked ID lists into one score map.

    RRF score for an item = sum over lists of 1 / (k + rank).
    It needs no score normalisation, which is why it is robust when fusing
    BM25 scores and cosine similarities (which live on different scales).
    """
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, item_id in enumerate(ranked):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


class HybridStore:
    """Hybrid dense + sparse retrieval store with a reranking stage."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.embedder: Embedder = embedder or get_embedder()
        self.reranker: Reranker = reranker or get_reranker()
        self._chunks: list[Chunk] = []
        self._bm25: BM25Index = BM25Index()
        self._bm25_dirty: bool = False

    # ----- indexing -------------------------------------------------------
    def add_document(self, title: str, text: str) -> dict:
        """Chunk, embed, and index a document into both retrievers."""
        doc_id = str(uuid.uuid4())[:8]
        pieces = chunk_text(text)
        vectors = self.embedder.embed_many(pieces)  # batched encode
        for piece, vec in zip(pieces, vectors):
            chunk = Chunk(
                id=str(uuid.uuid4())[:8],
                doc_id=doc_id,
                doc_title=title,
                text=piece,
                vector=vec,
            )
            self._chunks.append(chunk)
            self._bm25.add(piece)
        self._bm25_dirty = True
        return {"doc_id": doc_id, "title": title, "chunks_added": len(pieces)}

    def _ensure_bm25_ready(self) -> None:
        if self._bm25_dirty:
            self._bm25.finalize()
            self._bm25_dirty = False

    # ----- retrieval stages ----------------------------------------------
    def _dense_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        q_vec = self.embedder.embed(query)
        scored = [
            (i, cosine_similarity(q_vec, c.vector))
            for i, c in enumerate(self._chunks)
        ]
        scored.sort(key=lambda p: p[1], reverse=True)
        return scored[:top_k]

    def _sparse_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        self._ensure_bm25_ready()
        return self._bm25.search(query, top_k)

    # ----- public search API ---------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = 4,
        mode: str = "hybrid",
        rerank: bool = True,
    ) -> list[SearchResult]:
        """Run the retrieval pipeline.

        Args:
            query : the natural-language query.
            top_k : number of final results to return.
            mode  : "hybrid" (default), "dense", or "sparse" - lets you
                    demonstrate each retriever in isolation.
            rerank: whether to apply the cross-encoder rerank stage.
        """
        if not self._chunks:
            return []

        dense = self._dense_search(query, DENSE_CANDIDATES)
        sparse = self._sparse_search(query, SPARSE_CANDIDATES)
        dense_map = dict(dense)
        sparse_map = dict(sparse)

        # --- candidate selection per mode --------------------------------
        if mode == "dense":
            ordered = [i for i, _ in dense]
            fused_map = {i: s for i, s in dense}
        elif mode == "sparse":
            ordered = [i for i, _ in sparse]
            fused_map = {i: s for i, s in sparse}
        else:  # hybrid
            fused_map = reciprocal_rank_fusion(
                [[i for i, _ in dense], [i for i, _ in sparse]]
            )
            ordered = sorted(fused_map, key=lambda i: fused_map[i], reverse=True)

        if not ordered:
            return []

        # --- stage 2: rerank the candidate pool --------------------------
        if rerank and len(ordered) > 1:
            candidate_idxs = ordered[: max(top_k * 5, 10)]
            docs = [self._chunks[i].text for i in candidate_idxs]
            reranked = self.reranker.rerank(query, docs, top_k=top_k)
            final = [
                SearchResult(
                    chunk=self._chunks[candidate_idxs[local_i]],
                    score=rr_score,
                    dense_score=dense_map.get(candidate_idxs[local_i], 0.0),
                    sparse_score=sparse_map.get(candidate_idxs[local_i], 0.0),
                    fused_score=fused_map.get(candidate_idxs[local_i], 0.0),
                    stage=f"{mode}+rerank",
                )
                for local_i, rr_score in reranked
            ]
            return final

        # --- no rerank: return the fused ranking directly ----------------
        return [
            SearchResult(
                chunk=self._chunks[i],
                score=fused_map.get(i, 0.0),
                dense_score=dense_map.get(i, 0.0),
                sparse_score=sparse_map.get(i, 0.0),
                fused_score=fused_map.get(i, 0.0),
                stage=mode,
            )
            for i in ordered[:top_k]
        ]

    # ----- introspection --------------------------------------------------
    def stats(self) -> dict:
        doc_ids = {c.doc_id for c in self._chunks}
        return {
            "documents": len(doc_ids),
            "chunks": len(self._chunks),
            "embedder": self.embedder.name,
            "reranker": self.reranker.name,
            "vector_dim": self.embedder.dim,
        }

    def list_documents(self) -> list[dict]:
        seen: dict[str, dict] = {}
        for c in self._chunks:
            if c.doc_id not in seen:
                seen[c.doc_id] = {
                    "doc_id": c.doc_id,
                    "title": c.doc_title,
                    "chunks": 0,
                }
            seen[c.doc_id]["chunks"] += 1
        return list(seen.values())

    # ----- persistence ----------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embedder": self.embedder.name,
            "dim": self.embedder.dim,
            "chunks": [c.to_dict() for c in self._chunks],
        }
        path.write_text(json.dumps(payload, indent=2))

    def load(self, path: str | Path) -> bool:
        """Restore the index from disk. Returns False if no valid cache."""
        path = Path(path)
        if not path.exists():
            return False
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            return False
        if payload.get("embedder") != self.embedder.name:
            return False  # cache built with a different embedder - rebuild
        self._chunks = [Chunk.from_dict(c) for c in payload.get("chunks", [])]
        # The BM25 index is not serialised - rebuild it from chunk text.
        self._bm25 = BM25Index()
        for c in self._chunks:
            self._bm25.add(c.text)
        self._bm25_dirty = True
        return True
