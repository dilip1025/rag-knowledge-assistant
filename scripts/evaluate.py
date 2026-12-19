"""Retrieval evaluation: compare BM25, dense and hybrid retrieval on a labelled QA set.

A retrieved chunk counts as relevant when it comes from the expected document AND
contains the expected answer span, so this measures passage-level precision rather
than "found the right file".

    python scripts/evaluate.py                       # offline hashing embeddings
    EMBEDDING_BACKEND=openai LLM_API_KEY=... python scripts/evaluate.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.pipeline import RAGPipeline  # noqa: E402


def evaluate(pipeline: RAGPipeline, qa: list[dict], mode: str, k: int) -> dict:
    hits1 = hitsk = 0
    rr_total = 0.0
    latency = 0.0
    for item in qa:
        t = time.perf_counter()
        results = pipeline.retriever.retrieve(item["question"], k=k, mode=mode)  # type: ignore[arg-type]
        latency += (time.perf_counter() - t) * 1000
        rank = next(
            (i for i, r in enumerate(results, start=1)
             if r.chunk.doc_id == item["doc_id"] and item["answer_contains"].lower() in r.chunk.text.lower()),
            None,
        )
        if rank == 1:
            hits1 += 1
        if rank is not None:
            hitsk += 1
            rr_total += 1.0 / rank
    n = len(qa)
    return {"mode": mode, "hit@1": hits1 / n, f"hit@{k}": hitsk / n, "mrr": rr_total / n, "avg_ms": latency / n}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa", default=str(ROOT / "data" / "eval" / "qa.jsonl"))
    parser.add_argument("--docs", default=str(ROOT / "data" / "docs"))
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument("--json", action="store_true", help="print machine-readable results")
    args = parser.parse_args()

    settings = Settings.from_env()
    pipeline = RAGPipeline.from_settings(Settings(**{**settings.__dict__, "seed_docs_dir": args.docs, "index_path": None}))
    qa = [json.loads(line) for line in Path(args.qa).read_text(encoding="utf-8").splitlines() if line.strip()]

    rows = [evaluate(pipeline, qa, mode, args.k) for mode in ("bm25", "dense", "hybrid")]
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print(f"{len(qa)} questions, {len(pipeline.store)} chunks, embedder={type(pipeline.embedder).__name__}\n")
    print(f"{'mode':<8} {'hit@1':>7} {f'hit@{args.k}':>7} {'MRR':>7} {'ms/query':>9}")
    for r in rows:
        print(f"{r['mode']:<8} {r['hit@1']:>7.2%} {r[f'hit@{args.k}']:>7.2%} {r['mrr']:>7.3f} {r['avg_ms']:>9.2f}")
    base = rows[0]["mrr"]
    if base:
        print(f"\nhybrid vs BM25 baseline: {(rows[2]['mrr'] - base) / base:+.1%} MRR")


if __name__ == "__main__":
    main()
