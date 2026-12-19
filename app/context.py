"""Context packing: fit the most relevant, non-redundant chunks into a token budget.

Sending every retrieved chunk wastes tokens on near-duplicates (overlapping
chunks, boilerplate repeated across docs). This step drops near-duplicates and
stops at the budget, which keeps prompt size and inference cost predictable.
"""
from __future__ import annotations

from dataclasses import dataclass

from .retriever import RetrievedChunk
from .text import estimate_tokens, jaccard

SYSTEM_PROMPT = (
    "You are a support assistant. Answer ONLY from the numbered context passages. "
    "Cite passages inline like [1] or [2]. If the context does not contain the answer, "
    "say you don't know instead of guessing. Be concise."
)


@dataclass
class PackedContext:
    passages: list[RetrievedChunk]
    prompt: str
    tokens: int
    dropped_duplicates: int
    dropped_budget: int


def pack_context(question: str, results: list[RetrievedChunk], budget_tokens: int = 900,
                 dedupe_threshold: float = 0.8, max_passages: int | None = None) -> PackedContext:
    selected: list[RetrievedChunk] = []
    used = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(question) + 20
    dup = over = 0
    for r in results:
        if max_passages is not None and len(selected) >= max_passages:
            break
        if any(jaccard(r.chunk.text, s.chunk.text) >= dedupe_threshold for s in selected):
            dup += 1
            continue
        cost = estimate_tokens(r.chunk.text) + 6
        if used + cost > budget_tokens and selected:
            over += 1
            continue
        selected.append(r)
        used += cost

    lines = [f"[{i}] ({r.chunk.title}) {r.chunk.text}" for i, r in enumerate(selected, start=1)]
    prompt = "Context:\n" + "\n\n".join(lines) + f"\n\nQuestion: {question}\nAnswer:"
    return PackedContext(selected, prompt, used, dup, over)
