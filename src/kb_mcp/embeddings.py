"""Embedding backends — the dense-retrieval half of hybrid search.

Design:
  * The **neural** backend (sentence-transformers) is the *intended* path.
    It is what an AI/ML engineer would ship.
  * A pure-Python **hashing** backend is kept as a fallback so the project
    still runs (and its tests still pass) on a machine with no ML stack.

Both backends support batch encoding and an in-process cache, because
re-embedding the same chunk twice is wasted compute.
"""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Embedder(ABC):
    """Abstract embedding backend with batching + caching."""

    dim: int
    name: str

    def __init__(self) -> None:
        self._cache: dict[str, list[float]] = {}

    @abstractmethod
    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts (subclasses implement this)."""

    def embed(self, text: str) -> list[float]:
        """Embed a single text, using the cache when possible."""
        if text in self._cache:
            return self._cache[text]
        vec = self._embed_batch([text])[0]
        self._cache[text] = vec
        return vec

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Embed many texts, encoding only the cache misses in one batch."""
        missing = [t for t in texts if t not in self._cache]
        if missing:
            for t, v in zip(missing, self._embed_batch(missing)):
                self._cache[t] = v
        return [self._cache[t] for t in texts]


class SentenceTransformerEmbedder(Embedder):
    """Neural dense embedder — the primary, production-intended backend."""

    name = "SentenceTransformerEmbedder"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        super().__init__()
        from sentence_transformers import SentenceTransformer  # lazy import

        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_sentence_embedding_dimension()

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(
            texts, normalize_embeddings=True, batch_size=32
        )
        return [v.tolist() for v in vecs]


class HashingEmbedder(Embedder):
    """Dependency-free fallback embedder using the hashing trick.

    Deterministic and instant. Vectors are L2-normalised so the dot product
    equals cosine similarity.
    """

    name = "HashingEmbedder"

    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.dim = dim

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _tokenize(text)
        if not tokens:
            return vec
        for tok in tokens:
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            bucket = h % self.dim
            sign = 1.0 if (h >> 8) & 1 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


def get_embedder() -> Embedder:
    """Return the best embedder available in the current environment."""
    try:
        return SentenceTransformerEmbedder()
    except Exception:
        return HashingEmbedder()


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity for two equal-length, unit-normalised vectors."""
    if len(a) != len(b):
        raise ValueError("vectors must have equal length")
    return sum(x * y for x, y in zip(a, b))
