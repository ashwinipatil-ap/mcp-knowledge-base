"""BM25 sparse (lexical) retriever.

Dense vector search is excellent at *semantic* matching ("time off" ≈
"vacation") but fails on exact tokens — error codes, IDs, rare technical
terms — because pooling into a single vector destroys lexical identity.
BM25 is the classic lexical counterweight.

This is a from-scratch Okapi BM25 implementation (no `rank-bm25` dependency)
so the retrieval logic is fully visible and explainable in an interview.

Reference: Robertson & Zaragoza, "The Probabilistic Relevance Framework:
BM25 and Beyond" (2009).
"""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase word/number tokenizer shared across the lexical layer."""
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """Okapi BM25 ranking over a corpus of pre-tokenized documents.

    Parameters `k1` and `b` are the standard BM25 knobs:
      * k1 controls term-frequency saturation (typical 1.2-2.0)
      * b  controls document-length normalisation (typical 0.75)
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: list[list[str]] = []
        self._doc_freqs: list[Counter] = []
        self._df: Counter = Counter()       # how many docs contain each term
        self._idf: dict[str, float] = {}
        self._avg_len: float = 0.0

    def add(self, text: str) -> int:
        """Add a document; returns its integer index in the corpus."""
        tokens = tokenize(text)
        self._docs.append(tokens)
        freqs = Counter(tokens)
        self._doc_freqs.append(freqs)
        for term in freqs:
            self._df[term] += 1
        return len(self._docs) - 1

    def finalize(self) -> None:
        """Compute IDF and average length. Call once after all `add()` calls."""
        n = len(self._docs)
        if n == 0:
            return
        self._avg_len = sum(len(d) for d in self._docs) / n
        # BM25's IDF with the +0.5 smoothing terms.
        for term, df in self._df.items():
            self._idf[term] = math.log(1 + (n - df + 0.5) / (df + 0.5))

    def score(self, query: str, doc_index: int) -> float:
        """BM25 score of one document against the query."""
        if not self._docs:
            return 0.0
        freqs = self._doc_freqs[doc_index]
        doc_len = len(self._docs[doc_index])
        score = 0.0
        for term in tokenize(query):
            if term not in freqs:
                continue
            idf = self._idf.get(term, 0.0)
            tf = freqs[term]
            denom = tf + self.k1 * (
                1 - self.b + self.b * doc_len / (self._avg_len or 1.0)
            )
            score += idf * (tf * (self.k1 + 1)) / denom
        return score

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """Return `(doc_index, score)` pairs for the top_k lexical matches."""
        scored = [
            (i, self.score(query, i)) for i in range(len(self._docs))
        ]
        scored = [pair for pair in scored if pair[1] > 0]
        scored.sort(key=lambda p: p[1], reverse=True)
        return scored[:top_k]
