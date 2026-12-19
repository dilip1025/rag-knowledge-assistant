"""Hybrid retrieval: dense vectors + BM25 fused with Reciprocal Rank Fusion (RRF).

RRF ignores raw score scales (cosine vs BM25), so the two retrievers can be
combined without tuning a weight: score(d) = sum(1 / (k + rank_i(d))).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .bm25 import BM25Index
from .chunking import Chunk
from .embeddings import Embedder
from .vector_store import VectorStore

Mode = Literal["dense", "bm25", "hybrid"]


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None


class HybridRetriever:
    def __init__(self, store: VectorStore, bm25: BM25Index, embedder: Embedder,
                 rrf_k: int = 60, candidates: int = 20) -> None:
        self.store, self.bm25, self.embedder = store, bm25, embedder
        self.rrf_k, self.candidates = rrf_k, candidates

    def retrieve(self, query: str, k: int = 4, mode: Mode = "hybrid", where: dict | None = None) -> list[RetrievedChunk]:
        if mode == "bm25":
            return [RetrievedChunk(c, s, bm25_rank=i) for i, (c, s) in enumerate(self.bm25.search(query, k, where))]

        qvec = self.embedder.embed([query])[0]
        dense = self.store.search(qvec, self.candidates if mode == "hybrid" else k, where)
        if mode == "dense":
            return [RetrievedChunk(c, s, dense_rank=i) for i, (c, s) in enumerate(dense)]

        lexical = self.bm25.search(query, self.candidates, where)
        fused: dict[str, RetrievedChunk] = {}
        for rank, (chunk, _) in enumerate(dense):
            item = fused.setdefault(chunk.id, RetrievedChunk(chunk, 0.0))
            item.score += 1.0 / (self.rrf_k + rank + 1)
            item.dense_rank = rank
        for rank, (chunk, _) in enumerate(lexical):
            item = fused.setdefault(chunk.id, RetrievedChunk(chunk, 0.0))
            item.score += 1.0 / (self.rrf_k + rank + 1)
            item.bm25_rank = rank
        return sorted(fused.values(), key=lambda r: r.score, reverse=True)[:k]
