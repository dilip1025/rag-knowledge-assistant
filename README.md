# RAG Knowledge Assistant

A FastAPI service that answers questions over your documents with **retrieval-augmented generation**. It uses hybrid retrieval (dense vectors + BM25, fused with Reciprocal Rank Fusion), packs context into a token budget, gives answers with inline citations, and caches repeat questions semantically.

It runs **fully offline** by default (hashing embeddings + an extractive answerer), so you can clone it and run it without an API key. Set one environment variable to switch to any OpenAI-compatible LLM and embedding endpoint (OpenAI, Azure OpenAI, vLLM, Ollama, LM Studio).

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![LangChain](https://img.shields.io/badge/LangChain-retriever-1C3C3C) ![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

## How it works

```mermaid
flowchart LR
    subgraph Ingest
      D[Markdown / text] --> C[Heading-aware chunker<br/>token limit + overlap]
      C --> E[Embedder]
      E --> V[(Vector store)]
      C --> B[(BM25 index)]
    end
    subgraph Query
      Q[Question] --> SC{Semantic cache}
      SC -- hit --> A[Answer]
      SC -- miss --> R1[Dense top-20] & R2[BM25 top-20]
      R1 & R2 --> F[RRF fusion]
      F --> P[Context packer<br/>dedupe + token budget]
      P --> L[LLM] --> A[Answer + citations]
    end
```

| Stage | What it does | Why it matters |
|---|---|---|
| Chunking | Splits on Markdown headings, then packs sentences up to `CHUNK_TOKENS` with overlap. Each chunk is prefixed with `Title > Section` | Chunks keep their context, and short chunks still retrieve well |
| Hybrid retrieval | Dense cosine search + Okapi BM25, merged with Reciprocal Rank Fusion | BM25 catches exact terms (error codes, plan names). Embeddings catch paraphrases |
| Context packing | Drops near-duplicate passages (Jaccard ≥ 0.8) and stops at `CONTEXT_BUDGET_TOKENS` | Prompt size and inference cost stay bounded |
| Grounded prompting | Numbered passages, "answer only from context, cite [n], else say you don't know" | Fewer hallucinations, and answers can be checked |
| Semantic cache | Reuses an answer when a new question embeds at cosine ≥ 0.95 to a cached one. Cleared on ingest | Repeat questions skip retrieval and generation |
| Observability | Per-stage timings (`retrieve`/`pack`/`generate`) in every response, an `X-Process-Time-Ms` header, structured logs | You can see where latency goes |

## Quick start

```bash
pip install -r requirements.txt
uvicorn app.api:app --reload          # indexes data/docs on startup
```

Open http://localhost:8000/docs, or:

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "Can I get a refund on my annual plan?"}' | jq
```

```json
{
  "answer": "Annual plans can be refunded on a pro-rated basis if cancelled within the first 60 days. [1] ...",
  "citations": [{"index": 1, "doc_id": "billing", "title": "Billing and Plans", "score": 0.0328, "...": "..."}],
  "mode": "hybrid",
  "prompt_tokens": 312,
  "stages_ms": {"retrieve": 0.37, "pack": 0.48, "generate": 0.24},
  "cached": false
}
```

### Use a real LLM

```bash
export LLM_API_KEY=sk-...                 # any OpenAI-compatible provider
export LLM_MODEL=gpt-4o-mini
export EMBEDDING_BACKEND=openai           # or sentence-transformers (local)
uvicorn app.api:app
```

### Docker

```bash
docker build -t rag-knowledge-assistant .
docker run -p 8000:8000 -e LLM_API_KEY=$LLM_API_KEY rag-knowledge-assistant
```

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `GET` | `/stats` | Documents, chunks, model, cache hit/miss counts |
| `GET` | `/documents` | List indexed documents |
| `POST` | `/documents` | Ingest up to 100 documents `{title, text, doc_id?, metadata?}` |
| `DELETE` | `/documents/{doc_id}` | Remove a document and its chunks |
| `POST` | `/query` | `{question, top_k, mode: hybrid\|dense\|bm25, filters?, use_cache}` |

`filters` match chunk metadata exactly, for example `{"source": "billing.md"}`.

## Evaluation

`scripts/evaluate.py` scores each retrieval mode on a labelled QA set (`data/eval/qa.jsonl`). A hit means the retrieved passage comes from the right document **and** contains the expected answer span.

```bash
python scripts/evaluate.py
```

Results on the bundled sample corpus (25 questions, 25 chunks, offline hashing embedder):

| Mode | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| BM25 (baseline) | 84% | 96% | 0.893 |
| Dense | 88% | 88% | 0.880 |
| **Hybrid (RRF)** | **92%** | 92% | **0.920** |

Hybrid gives the best top-1 accuracy. The hashing embedder is mostly lexical, so the remaining misses are paraphrases like *"money back"* → *refund*. Running with `EMBEDDING_BACKEND=openai` or `sentence-transformers` is the way to close that gap. The corpus is small, so treat these as regression numbers, not a benchmark. CI runs the evaluation on every push and the test suite fails if Hit@3 drops below 80%.

## LangChain integration

The retriever is also exposed as a LangChain `BaseRetriever`, so it drops into any chain or agent:

```python
from app.integrations.langchain_retriever import HybridLangChainRetriever
retriever = HybridLangChainRetriever(pipeline=pipeline, k=4)
docs = retriever.invoke("How are webhooks signed?")
```

## Project layout

```
app/
  api.py              FastAPI routes, validation, timing middleware
  pipeline.py         ingest + query orchestration, persistence, stats
  chunking.py         heading-aware, token-bounded chunking with overlap
  embeddings.py       hashing / OpenAI-compatible / sentence-transformers
  vector_store.py     NumPy cosine store with metadata filters + save/load
  bm25.py             Okapi BM25
  retriever.py        dense, BM25, and RRF hybrid retrieval
  context.py          dedupe + token-budget context packing, system prompt
  llm.py              OpenAI-compatible chat client + offline extractive fallback
  cache.py            semantic LRU answer cache
  integrations/       LangChain retriever adapter
data/docs             sample knowledge base (a made-up SaaS product)
data/eval/qa.jsonl    labelled questions for retrieval evaluation
scripts/evaluate.py   retrieval benchmark
tests/                pytest suite (unit + API)
```

## Development

```bash
pip install -r requirements-dev.txt
ruff check . && pytest -q
```

## License
MIT
