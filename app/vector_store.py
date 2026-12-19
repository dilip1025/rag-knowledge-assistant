"""In-memory cosine-similarity vector store backed by NumPy, with disk persistence.

Vectors are L2-normalised so similarity is a single matrix-vector product. The
interface (add / search / delete / save / load) mirrors what you'd get from a
hosted vector database, so swapping in pgvector, Qdrant or Chroma only means
re-implementing this class.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import Chunk


class VectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self._chunks: list[Chunk] = []

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if len(chunks) == 0:
            return
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        self._vectors = np.vstack([self._vectors, vectors.astype(np.float32)])
        self._chunks.extend(chunks)

    def search(self, query: np.ndarray, k: int = 5, where: dict | None = None) -> list[tuple[Chunk, float]]:
        if not self._chunks:
            return []
        scores = self._vectors @ query.astype(np.float32).ravel()
        if where:
            mask = np.array([all(c.metadata.get(key) == val for key, val in where.items()) for c in self._chunks])
            scores = np.where(mask, scores, -np.inf)
        k = min(k, len(self._chunks))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self._chunks[i], float(scores[i])) for i in top if np.isfinite(scores[i])]

    def delete_doc(self, doc_id: str) -> int:
        keep = [i for i, c in enumerate(self._chunks) if c.doc_id != doc_id]
        removed = len(self._chunks) - len(keep)
        self._chunks = [self._chunks[i] for i in keep]
        self._vectors = self._vectors[keep] if keep else np.zeros((0, self.dim), dtype=np.float32)
        return removed

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "vectors.npy", self._vectors)
        with open(path / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self._chunks:
                f.write(json.dumps(asdict(c)) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> VectorStore:
        path = Path(path)
        vectors = np.load(path / "vectors.npy")
        store = cls(vectors.shape[1])
        with open(path / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        store.add(chunks, vectors)
        return store
