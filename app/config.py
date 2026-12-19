"""Configuration from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    llm_api_key: str | None = None
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    embedding_backend: str = "hashing"  # hashing | openai | sentence-transformers
    embedding_model: str = "text-embedding-3-small"
    index_path: str | None = None
    chunk_tokens: int = 220
    chunk_overlap: int = 40
    context_budget: int = 900
    cache_threshold: float = 0.95
    seed_docs_dir: str | None = "data/docs"

    @classmethod
    def from_env(cls) -> Settings:
        env = os.getenv
        return cls(
            llm_api_key=env("LLM_API_KEY") or None,
            llm_base_url=env("LLM_BASE_URL", cls.llm_base_url),
            llm_model=env("LLM_MODEL", cls.llm_model),
            embedding_backend=env("EMBEDDING_BACKEND", cls.embedding_backend),
            embedding_model=env("EMBEDDING_MODEL", cls.embedding_model),
            index_path=env("INDEX_PATH") or None,
            chunk_tokens=int(env("CHUNK_TOKENS", str(cls.chunk_tokens))),
            chunk_overlap=int(env("CHUNK_OVERLAP", str(cls.chunk_overlap))),
            context_budget=int(env("CONTEXT_BUDGET_TOKENS", str(cls.context_budget))),
            cache_threshold=float(env("CACHE_THRESHOLD", str(cls.cache_threshold))),
            seed_docs_dir=env("SEED_DOCS_DIR", cls.seed_docs_dir) or None,
        )
