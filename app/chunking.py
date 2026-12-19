"""Markdown-aware chunking with token-based size limits and overlap.

Documents are first split on headings so a chunk never spans two sections, then
long sections are packed sentence by sentence into chunks of at most
``max_tokens`` with ``overlap_tokens`` of trailing context carried forward.
Each chunk is prefixed with its section heading, which noticeably improves
retrieval for short chunks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import estimate_tokens

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str
    section: str = ""
    metadata: dict = field(default_factory=dict)


def _sections(text: str) -> list[tuple[str, str]]:
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [("", text.strip())]
    sections = []
    if matches[0].start() > 0 and text[: matches[0].start()].strip():
        sections.append(("", text[: matches[0].start()].strip()))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() : end].strip()
        if body:
            sections.append((m.group(2).strip(), body))
    return sections


def chunk_document(
    doc_id: str,
    title: str,
    text: str,
    metadata: dict | None = None,
    max_tokens: int = 220,
    overlap_tokens: int = 40,
) -> list[Chunk]:
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens")
    chunks: list[Chunk] = []

    def flush(section: str, sentences: list[str]) -> None:
        if not sentences:
            return
        prefix = f"{title} > {section}: " if section else f"{title}: "
        chunks.append(
            Chunk(
                id=f"{doc_id}::{len(chunks)}",
                doc_id=doc_id,
                title=title,
                section=section,
                text=prefix + " ".join(sentences),
                metadata=dict(metadata or {}),
            )
        )

    for section, body in _sections(text):
        sentences = [s.strip() for s in _SENTENCE_RE.split(body) if s.strip()]
        current: list[str] = []
        current_tokens = 0
        for sentence in sentences:
            n = estimate_tokens(sentence)
            if current and current_tokens + n > max_tokens:
                flush(section, current)
                # Carry trailing sentences forward as overlap.
                carried: list[str] = []
                carried_tokens = 0
                for prev in reversed(current):
                    t = estimate_tokens(prev)
                    if carried_tokens + t > overlap_tokens:
                        break
                    carried.insert(0, prev)
                    carried_tokens += t
                current, current_tokens = carried, carried_tokens
            current.append(sentence)
            current_tokens += n
        flush(section, current)
    return chunks
