"""Expose the hybrid retriever as a LangChain ``BaseRetriever`` so it plugs into any
LangChain chain or agent (e.g. ``create_retrieval_chain`` or as an agent tool).

    from app.integrations.langchain_retriever import HybridLangChainRetriever
    retriever = HybridLangChainRetriever(pipeline=pipeline, k=4)
    docs = retriever.invoke("How do I rotate an API key?")
"""
from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from ..pipeline import RAGPipeline


class HybridLangChainRetriever(BaseRetriever):
    pipeline: Any  # RAGPipeline (Any keeps pydantic from validating the class)
    k: int = 4
    mode: str = "hybrid"

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        pipeline: RAGPipeline = self.pipeline
        results = pipeline.retriever.retrieve(query, k=self.k, mode=self.mode)  # type: ignore[arg-type]
        return [
            Document(
                page_content=r.chunk.text,
                metadata={"doc_id": r.chunk.doc_id, "title": r.chunk.title, "chunk_id": r.chunk.id,
                          "score": r.score, **r.chunk.metadata},
            )
            for r in results
        ]
