"""Okapi BM25 keyword index: the lexical half of hybrid retrieval."""
from __future__ import annotations

import math
from collections import Counter

from .chunking import Chunk
from .text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._chunks: list[Chunk] = []
        self._tfs: list[Counter] = []
        self._lens: list[int] = []
        self._df: Counter = Counter()

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[Chunk]) -> None:
        for c in chunks:
            tokens = tokenize(c.text)
            tf = Counter(tokens)
            self._chunks.append(c)
            self._tfs.append(tf)
            self._lens.append(len(tokens))
            self._df.update(tf.keys())

    def delete_doc(self, doc_id: str) -> None:
        kept = [(c, tf, n) for c, tf, n in zip(self._chunks, self._tfs, self._lens) if c.doc_id != doc_id]
        self._chunks, self._tfs, self._lens, self._df = [], [], [], Counter()
        for c, tf, n in kept:
            self._chunks.append(c)
            self._tfs.append(tf)
            self._lens.append(n)
            self._df.update(tf.keys())

    def search(self, query: str, k: int = 5, where: dict | None = None) -> list[tuple[Chunk, float]]:
        if not self._chunks:
            return []
        n_docs = len(self._chunks)
        avg_len = sum(self._lens) / n_docs or 1.0
        terms = set(tokenize(query))
        scored = []
        for chunk, tf, length in zip(self._chunks, self._tfs, self._lens):
            if where and any(chunk.metadata.get(key) != val for key, val in where.items()):
                continue
            score = 0.0
            for term in terms:
                f = tf.get(term)
                if not f:
                    continue
                idf = math.log(1 + (n_docs - self._df[term] + 0.5) / (self._df[term] + 0.5))
                score += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / avg_len))
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]
