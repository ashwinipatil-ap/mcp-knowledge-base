"""Unit tests for kb_mcp.

Run with:  pytest

Tests exercise the retrieval logic directly (no MCP transport), which is the
right way to test an MCP server's business logic. The suite covers
embeddings, chunking, BM25, RRF fusion, reranking, the hybrid store, and the
evaluation metrics.
"""

import tempfile
from pathlib import Path

from kb_mcp.bm25 import BM25Index, tokenize
from kb_mcp.embeddings import HashingEmbedder, cosine_similarity
from kb_mcp.evaluate import ndcg_at_k, recall_at_k, reciprocal_rank
from kb_mcp.rerank import LexicalOverlapReranker
from kb_mcp.store import HybridStore, chunk_text, reciprocal_rank_fusion

# --------------------------------------------------------------------------
# Embedding tests
# --------------------------------------------------------------------------


def test_embedding_is_deterministic():
    e = HashingEmbedder()
    assert e.embed("hello world") == e.embed("hello world")


def test_embedding_is_unit_normalised():
    e = HashingEmbedder()
    vec = e.embed("the quick brown fox jumps over the lazy dog")
    norm = sum(v * v for v in vec) ** 0.5
    assert abs(norm - 1.0) < 1e-6


def test_embedding_cache_returns_same_object():
    e = HashingEmbedder()
    first = e.embed("cached text")
    second = e.embed("cached text")
    assert first is second  # served from cache, not recomputed


def test_embed_many_batches_correctly():
    e = HashingEmbedder()
    texts = ["alpha", "beta", "gamma"]
    vecs = e.embed_many(texts)
    assert len(vecs) == 3
    assert vecs[0] == e.embed("alpha")


def test_cosine_similarity_self_is_one():
    e = HashingEmbedder()
    vec = e.embed("machine learning is fun")
    assert abs(cosine_similarity(vec, vec) - 1.0) < 1e-6


# --------------------------------------------------------------------------
# Chunking tests
# --------------------------------------------------------------------------


def test_short_text_is_single_chunk():
    assert chunk_text("just a few words") == ["just a few words"]


def test_long_text_is_split_with_overlap():
    text = " ".join(f"word{i}" for i in range(1000))
    chunks = chunk_text(text, chunk_size=280, overlap=60)
    assert len(chunks) > 1
    first_tail = set(chunks[0].split()[-60:])
    second_head = set(chunks[1].split()[:60])
    assert first_tail & second_head


def test_empty_text_produces_no_chunks():
    assert chunk_text("") == []


# --------------------------------------------------------------------------
# BM25 tests
# --------------------------------------------------------------------------


def test_tokenize_lowercases_and_splits():
    assert tokenize("Hello, World! 123") == ["hello", "world", "123"]


def test_bm25_ranks_keyword_match_first():
    idx = BM25Index()
    idx.add("python is a programming language")
    idx.add("coffee is a popular morning beverage")
    idx.finalize()
    results = idx.search("programming language", top_k=2)
    assert results
    assert results[0][0] == 0  # the python doc


def test_bm25_finds_exact_rare_token():
    # The classic dense-search failure case: an exact identifier.
    idx = BM25Index()
    idx.add("the server returned error code E4071 on startup")
    idx.add("a general discussion of distributed systems design")
    idx.finalize()
    results = idx.search("E4071", top_k=1)
    assert results and results[0][0] == 0


def test_bm25_empty_query_returns_nothing():
    idx = BM25Index()
    idx.add("some document text")
    idx.finalize()
    assert idx.search("zzz nonexistent", top_k=5) == []


# --------------------------------------------------------------------------
# Reciprocal Rank Fusion tests
# --------------------------------------------------------------------------


def test_rrf_rewards_agreement_across_lists():
    # Doc 1 appears high in both lists; doc 9 in only one.
    fused = reciprocal_rank_fusion([[1, 2, 3], [1, 9, 8]])
    assert fused[1] > fused[9]


def test_rrf_handles_empty_lists():
    assert reciprocal_rank_fusion([[], []]) == {}


# --------------------------------------------------------------------------
# Reranker tests
# --------------------------------------------------------------------------


def test_lexical_reranker_prefers_overlapping_doc():
    rr = LexicalOverlapReranker()
    docs = [
        "an unrelated passage about gardening and soil",
        "a passage about neural network training and gradients",
    ]
    ranked = rr.rerank("neural network gradients", docs, top_k=2)
    assert ranked[0][0] == 1  # the overlapping doc ranks first


# --------------------------------------------------------------------------
# Hybrid store tests
# --------------------------------------------------------------------------


def _store_with_docs() -> HybridStore:
    store = HybridStore(
        embedder=HashingEmbedder(), reranker=LexicalOverlapReranker()
    )
    store.add_document("Python", "Python is a high level programming language.")
    store.add_document("Coffee", "Coffee is a brewed drink made from roasted beans.")
    return store


def test_add_document_updates_stats():
    store = _store_with_docs()
    stats = store.stats()
    assert stats["documents"] == 2
    assert stats["chunks"] >= 2


def test_hybrid_search_returns_results():
    store = _store_with_docs()
    results = store.search("programming language", top_k=2, mode="hybrid")
    assert results
    assert results[0].chunk.doc_title == "Python"


def test_dense_and_sparse_modes_work():
    store = _store_with_docs()
    assert store.search("brewed drink", top_k=1, mode="dense")
    assert store.search("brewed drink", top_k=1, mode="sparse")


def test_search_on_empty_store_returns_empty():
    store = HybridStore(
        embedder=HashingEmbedder(), reranker=LexicalOverlapReranker()
    )
    assert store.search("anything") == []


def test_search_result_carries_stage_scores():
    store = _store_with_docs()
    result = store.search("programming language", top_k=1)[0]
    assert "rerank" in result.stage
    assert hasattr(result, "dense_score")
    assert hasattr(result, "sparse_score")


def test_save_and_load_roundtrip():
    store = _store_with_docs()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "index.json"
        store.save(path)
        restored = HybridStore(
            embedder=HashingEmbedder(), reranker=LexicalOverlapReranker()
        )
        assert restored.load(path) is True
        assert restored.stats()["chunks"] == store.stats()["chunks"]
        # BM25 must be rebuilt on load, so sparse search should still work.
        assert restored.search("programming language", top_k=1, mode="sparse")


def test_load_missing_file_returns_false():
    store = HybridStore(
        embedder=HashingEmbedder(), reranker=LexicalOverlapReranker()
    )
    assert store.load("/nonexistent/path/index.json") is False


# --------------------------------------------------------------------------
# Evaluation metric tests
# --------------------------------------------------------------------------


def test_recall_at_k_hit_and_miss():
    assert recall_at_k(["a", "b", "c"], {"b"}, k=3) == 1.0
    assert recall_at_k(["a", "b", "c"], {"z"}, k=3) == 0.0


def test_recall_respects_k_cutoff():
    # Relevant doc is at position 3, but k=2 should not see it.
    assert recall_at_k(["x", "y", "target"], {"target"}, k=2) == 0.0


def test_reciprocal_rank_uses_first_hit_position():
    assert reciprocal_rank(["x", "target", "y"], {"target"}) == 0.5
    assert reciprocal_rank(["target", "x"], {"target"}) == 1.0
    assert reciprocal_rank(["x", "y"], {"target"}) == 0.0


def test_ndcg_perfect_ranking_is_one():
    assert abs(ndcg_at_k(["target"], {"target"}, k=4) - 1.0) < 1e-9


def test_ndcg_lower_when_relevant_doc_ranked_later():
    early = ndcg_at_k(["target", "x", "y"], {"target"}, k=3)
    late = ndcg_at_k(["x", "y", "target"], {"target"}, k=3)
    assert early > late
