import numpy as np
import pytest

from app.bm25 import BM25Index
from app.cache import SemanticCache
from app.chunking import chunk_document
from app.context import pack_context
from app.embeddings import HashingEmbedder
from app.retriever import RetrievedChunk
from app.vector_store import VectorStore


def test_chunking_respects_sections_and_size():
    text = "# Guide\n\n## Alpha\n" + "Alpha sentence number one. " * 60 + "\n\n## Beta\nBeta is short."
    chunks = chunk_document("d1", "Guide", text, max_tokens=80, overlap_tokens=15)
    assert {c.section for c in chunks} == {"Alpha", "Beta"}
    assert all(c.text.startswith("Guide > ") for c in chunks)
    assert sum(c.section == "Alpha" for c in chunks) > 1  # long section was split
    assert chunks[-1].text.endswith("Beta is short.")


def test_chunking_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_document("d", "t", "text", max_tokens=10, overlap_tokens=10)


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(dim=256)
    a, b = e.embed(["reset my password", "reset my password"])
    assert np.allclose(a, b)
    assert abs(np.linalg.norm(a) - 1.0) < 1e-5
    sim_close = float(e.embed(["password reset link"])[0] @ a)
    sim_far = float(e.embed(["invoice GST billing"])[0] @ a)
    assert sim_close > sim_far


def test_vector_store_search_filter_delete_and_persist(tmp_path):
    e = HashingEmbedder(dim=128)
    chunks = chunk_document("a", "A", "Cats purr loudly.") + chunk_document("b", "B", "Dogs bark at night.", {"lang": "en"})
    store = VectorStore(128)
    store.add(chunks, e.embed([c.text for c in chunks]))
    top = store.search(e.embed(["dogs bark"])[0], k=1)
    assert top[0][0].doc_id == "b"
    assert all(c.doc_id == "b" for c, _ in store.search(e.embed(["cats"])[0], k=2, where={"lang": "en"}))
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert len(loaded) == 2
    assert loaded.delete_doc("a") == 1 and len(loaded) == 1


def test_bm25_ranks_exact_terms_first():
    idx = BM25Index()
    idx.add(chunk_document("x", "X", "Webhooks are signed with HMAC.") + chunk_document("y", "Y", "Invoices are PDF."))
    assert idx.search("hmac signature")[0][0].doc_id == "x"
    idx.delete_doc("x")
    assert idx.search("hmac") == []


def test_semantic_cache_hits_on_near_duplicate_queries():
    e = HashingEmbedder()
    cache = SemanticCache(threshold=0.8)
    cache.put("k1", e.embed(["how do i reset my password"])[0], "answer")
    assert cache.get("k2", e.embed(["how do I reset my password?"])[0]) == "answer"
    assert cache.get("k3", e.embed(["what is the refund policy"])[0]) is None


def test_pack_context_dedupes_and_respects_budget():
    base = chunk_document("d", "T", "Refunds take five to ten business days to arrive.")[0]
    dup = chunk_document("e", "T", "Refunds take five to ten business days to arrive!")[0]
    big = chunk_document("f", "T", "word " * 2000)[0]
    packed = pack_context("refund time?", [RetrievedChunk(base, 1), RetrievedChunk(dup, 0.9), RetrievedChunk(big, 0.5)],
                          budget_tokens=200)
    assert len(packed.passages) == 1
    assert packed.dropped_duplicates == 1 and packed.dropped_budget == 1
    assert "[1]" in packed.prompt and packed.tokens <= 200
