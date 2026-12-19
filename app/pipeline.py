"""The RAG pipeline: ingest -> chunk -> embed -> index, and query -> retrieve -> pack -> generate."""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .bm25 import BM25Index
from .cache import SemanticCache
from .chunking import chunk_document
from .config import Settings
from .context import SYSTEM_PROMPT, pack_context
from .embeddings import Embedder, HashingEmbedder, OpenAIEmbedder
from .llm import LLM, ExtractiveLLM, OpenAICompatibleLLM
from .retriever import HybridRetriever, Mode
from .text import estimate_tokens
from .vector_store import VectorStore

log = logging.getLogger("rag")


@dataclass
class Citation:
    index: int
    doc_id: str
    title: str
    chunk_id: str
    score: float
    snippet: str


@dataclass
class Answer:
    answer: str
    citations: list[Citation]
    mode: str
    model: str
    prompt_tokens: int
    completion_tokens: int | None
    latency_ms: float
    cached: bool = False
    stages_ms: dict = field(default_factory=dict)


class RAGPipeline:
    def __init__(self, embedder: Embedder, llm: LLM, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.embedder, self.llm = embedder, llm
        self.store = VectorStore(embedder.dim)
        self.bm25 = BM25Index()
        self.retriever = HybridRetriever(self.store, self.bm25, embedder)
        self.cache = SemanticCache(self.settings.cache_threshold)
        self.documents: dict[str, dict] = {}

    @classmethod
    def from_settings(cls, settings: Settings) -> RAGPipeline:
        if settings.embedding_backend == "openai" and settings.llm_api_key:
            embedder: Embedder = OpenAIEmbedder(settings.embedding_model, settings.llm_api_key, settings.llm_base_url)
        elif settings.embedding_backend == "sentence-transformers":
            from .embeddings import SentenceTransformerEmbedder

            embedder = SentenceTransformerEmbedder(settings.embedding_model)
        else:
            embedder = HashingEmbedder()
        llm: LLM = (
            OpenAICompatibleLLM(settings.llm_model, settings.llm_api_key, settings.llm_base_url)
            if settings.llm_api_key
            else ExtractiveLLM()
        )
        pipeline = cls(embedder, llm, settings)
        if settings.index_path and Path(settings.index_path, "vectors.npy").exists():
            pipeline.load(settings.index_path)
        elif settings.seed_docs_dir and Path(settings.seed_docs_dir).is_dir():
            pipeline.ingest_directory(settings.seed_docs_dir)
        return pipeline

    # ---------------------------------------------------------------- ingest
    def ingest(self, text: str, title: str, doc_id: str | None = None, metadata: dict | None = None) -> dict:
        doc_id = doc_id or uuid.uuid4().hex[:12]
        if doc_id in self.documents:
            self.delete(doc_id)
        chunks = chunk_document(doc_id, title, text, metadata, self.settings.chunk_tokens, self.settings.chunk_overlap)
        if chunks:
            self.store.add(chunks, self.embedder.embed([c.text for c in chunks]))
            self.bm25.add(chunks)
        self.documents[doc_id] = {"doc_id": doc_id, "title": title, "chunks": len(chunks), "metadata": metadata or {}}
        self.cache.clear()  # answers may change once the corpus changes
        self._persist()
        return self.documents[doc_id]

    def ingest_directory(self, folder: str | Path) -> list[dict]:
        out = []
        for path in sorted(Path(folder).glob("*.md")):
            text = path.read_text(encoding="utf-8")
            first = text.lstrip().splitlines()[0] if text.strip() else path.stem
            title = first.lstrip("# ").strip() if first.startswith("#") else path.stem
            out.append(self.ingest(text, title, doc_id=path.stem, metadata={"source": path.name}))
        return out

    def delete(self, doc_id: str) -> bool:
        if doc_id not in self.documents:
            return False
        self.store.delete_doc(doc_id)
        self.bm25.delete_doc(doc_id)
        del self.documents[doc_id]
        self.cache.clear()
        self._persist()
        return True

    # ----------------------------------------------------------------- query
    def query(self, question: str, top_k: int = 4, mode: Mode = "hybrid", where: dict | None = None,
              use_cache: bool = True) -> Answer:
        t0 = time.perf_counter()
        stages: dict[str, float] = {}
        cache_key = f"{mode}|{top_k}|{sorted((where or {}).items())}|{question.strip().lower()}"
        qvec = self.embedder.embed([question])[0]
        if use_cache and (hit := self.cache.get(cache_key, qvec)) is not None:
            return Answer(**{**hit.__dict__, "cached": True, "latency_ms": (time.perf_counter() - t0) * 1000})

        t = time.perf_counter()
        results = self.retriever.retrieve(question, k=top_k * 2, mode=mode, where=where)
        stages["retrieve"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        # Retrieve 2x candidates so dropping near-duplicates still leaves top_k passages.
        packed = pack_context(question, results, self.settings.context_budget, max_passages=top_k)
        stages["pack"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        if packed.passages:
            completion = self.llm.complete(SYSTEM_PROMPT, packed.prompt)
        else:
            from .llm import Completion

            completion = Completion("I don't know based on the available documents.")
        stages["generate"] = (time.perf_counter() - t) * 1000

        citations = [
            Citation(i, r.chunk.doc_id, r.chunk.title, r.chunk.id, round(r.score, 4), r.chunk.text[:240])
            for i, r in enumerate(packed.passages, start=1)
        ]
        answer = Answer(
            answer=completion.text,
            citations=citations,
            mode=mode,
            model=self.llm.name,
            prompt_tokens=completion.prompt_tokens or packed.tokens,
            completion_tokens=completion.completion_tokens or estimate_tokens(completion.text),
            latency_ms=(time.perf_counter() - t0) * 1000,
            stages_ms={k: round(v, 2) for k, v in stages.items()},
        )
        log.info("query mode=%s passages=%d tokens=%d latency=%.1fms", mode, len(citations),
                 answer.prompt_tokens, answer.latency_ms)
        if use_cache:
            self.cache.put(cache_key, qvec, answer)
        return answer

    # ----------------------------------------------------------- persistence
    def _persist(self) -> None:
        if self.settings.index_path:
            self.store.save(self.settings.index_path)

    def load(self, path: str) -> None:
        self.store = VectorStore.load(path)
        self.bm25 = BM25Index()
        self.bm25.add(self.store.chunks)
        self.retriever = HybridRetriever(self.store, self.bm25, self.embedder)
        self.documents = {}
        for c in self.store.chunks:
            d = self.documents.setdefault(c.doc_id, {"doc_id": c.doc_id, "title": c.title, "chunks": 0, "metadata": c.metadata})
            d["chunks"] += 1

    def stats(self) -> dict:
        return {
            "documents": len(self.documents),
            "chunks": len(self.store),
            "embedding_dim": self.embedder.dim,
            "model": self.llm.name,
            "cache": {"entries": len(self.cache), "hits": self.cache.hits, "misses": self.cache.misses},
        }
