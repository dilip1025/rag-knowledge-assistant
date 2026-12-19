"""LLM backends: any OpenAI-compatible chat endpoint, or an offline extractive fallback."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

import httpx

from .text import tokenize


@dataclass
class Completion:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLM(Protocol):
    name: str

    def complete(self, system: str, prompt: str) -> Completion: ...


class OpenAICompatibleLLM:
    """Chat completions over HTTP: works with OpenAI, Azure OpenAI, vLLM, Ollama, LM Studio."""

    def __init__(self, model: str, api_key: str, base_url: str = "https://api.openai.com/v1",
                 temperature: float = 0.1, max_tokens: int = 400, timeout: float = 60.0) -> None:
        self.name = model
        self.temperature, self.max_tokens = temperature, max_tokens
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout, headers={"Authorization": f"Bearer {api_key}"}
        )

    def complete(self, system: str, prompt: str) -> Completion:
        resp = self._client.post(
            "/chat/completions",
            json={
                "model": self.name,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            },
        )
        resp.raise_for_status()
        body = resp.json()
        usage = body.get("usage", {})
        return Completion(
            body["choices"][0]["message"]["content"].strip(),
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
        )


class ExtractiveLLM:
    """No-API-key fallback: returns the context sentences that best match the question,
    with citations. Useful for local development, CI, and as a cheap baseline."""

    name = "extractive-fallback"
    _PASSAGE_RE = re.compile(r"^\[(\d+)\] \([^)]*\) (.*)$")

    def __init__(self, max_sentences: int = 2) -> None:
        self.max_sentences = max_sentences

    def complete(self, system: str, prompt: str) -> Completion:
        context, _, question = prompt.rpartition("Question:")
        question = question.replace("Answer:", "").strip()
        context = context.removeprefix("Context:").strip()
        q_terms = set(tokenize(question))
        candidates: list[tuple[float, int, str]] = []
        for block in context.split("\n\n"):
            m = self._PASSAGE_RE.match(block.strip())
            if not m:
                continue
            idx, text = int(m.group(1)), m.group(2)
            body = text.split(": ", 1)[-1]
            for sentence in re.split(r"(?<=[.!?])\s+", body):
                terms = set(tokenize(sentence))
                if not terms:
                    continue
                overlap = len(q_terms & terms) / (len(q_terms) or 1)
                candidates.append((overlap - idx * 0.01, idx, sentence.strip()))
        candidates.sort(reverse=True)
        best = [c for c in candidates if c[0] > 0][: self.max_sentences]
        if not best:
            return Completion("I don't know based on the available documents.")
        return Completion(" ".join(f"{s} [{i}]" for _, i, s in best))
