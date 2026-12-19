"""FastAPI service exposing ingestion and question answering.

Run:  uvicorn app.api:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


class DocumentIn(BaseModel):
    title: str = Field(..., min_length=1, max_length=300)
    text: str = Field(..., min_length=1)
    doc_id: str | None = Field(None, pattern=r"^[A-Za-z0-9_\-]{1,64}$")
    metadata: dict = Field(default_factory=dict)


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(..., min_length=1, max_length=100)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(4, ge=1, le=20)
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    filters: dict | None = None
    use_cache: bool = True


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline or RAGPipeline.from_settings(Settings.from_env())
        yield

    app = FastAPI(title="RAG Knowledge Assistant", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def timing(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
        return response

    def rag(request: Request) -> RAGPipeline:
        return request.app.state.pipeline

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/stats")
    def stats(request: Request) -> dict:
        return rag(request).stats()

    @app.get("/documents")
    def list_documents(request: Request) -> list[dict]:
        return list(rag(request).documents.values())

    @app.post("/documents", status_code=201)
    def ingest(body: IngestRequest, request: Request) -> dict:
        p = rag(request)
        added = [p.ingest(d.text, d.title, d.doc_id, d.metadata) for d in body.documents]
        return {"ingested": added, "total_chunks": len(p.store)}

    @app.delete("/documents/{doc_id}")
    def delete(doc_id: str, request: Request) -> dict:
        if not rag(request).delete(doc_id):
            raise HTTPException(status_code=404, detail="document not found")
        return {"deleted": doc_id}

    @app.post("/query")
    def query(body: QueryRequest, request: Request) -> dict:
        p = rag(request)
        if not len(p.store):
            raise HTTPException(status_code=409, detail="index is empty; POST /documents first")
        result = p.query(body.question, body.top_k, body.mode, body.filters, body.use_cache)
        return asdict(result)

    return app


app = create_app()
