"""Embedding backends.

* ``HashingEmbedder``: deterministic, dependency-free feature hashing of word
  unigrams, bigrams and character trigrams. Good enough for local development and
  tests, and needs no API key.
* ``OpenAIEmbedder``: any OpenAI-compatible ``/embeddings`` endpoint (OpenAI,
  Azure OpenAI, vLLM, Ollama, LM Studio...).
* ``SentenceTransformerEmbedder``: local transformer models, if
  ``sentence-transformers`` is installed.
"""
from __future__ import annotations

import hashlib
from typing import Protocol

import httpx
import numpy as np

from .text import tokenize


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashingEmbedder:
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        return h % self.dim, 1.0 if (h >> 63) & 1 else -1.0

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            words = tokenize(text)
            features = [f"w:{w}" for w in words]
            features += [f"b:{a}_{b}" for a, b in zip(words, words[1:])]
            for w in words:
                padded = f"#{w}#"
                features += [f"c:{padded[i:i + 3]}" for i in range(len(padded) - 2)]
            for f in features:
                idx, sign = self._bucket(f)
                weight = 1.0 if f[0] == "w" else (0.7 if f[0] == "b" else 0.25)
                out[row, idx] += sign * weight
        return _normalize(out)


class OpenAIEmbedder:
    def __init__(self, model: str, api_key: str, base_url: str = "https://api.openai.com/v1",
                 dim: int = 1536, timeout: float = 30.0, batch_size: int = 64) -> None:
        self.model, self.dim, self.batch_size = model, dim, batch_size
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout, headers={"Authorization": f"Bearer {api_key}"}
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = self._client.post("/embeddings", json={"model": self.model, "input": texts[i : i + self.batch_size]})
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda d: d["index"])
            vectors.extend(d["embedding"] for d in data)
        m = np.asarray(vectors, dtype=np.float32)
        self.dim = m.shape[1] if m.size else self.dim
        return _normalize(m)


class SentenceTransformerEmbedder:  # pragma: no cover - optional heavy dependency
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model)
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.asarray(self._model.encode(texts, normalize_embeddings=True)))
