"""Small text utilities shared by chunking, BM25 and token budgeting."""
from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """a an and are as at be by can do does for from has have how i if in is it its of on or our
    that the their then there these this to was what when where which who why will with you your""".split()
)

try:  # Exact token counts when tiktoken is installed, a fast estimate otherwise.
    import tiktoken

    _ENCODING = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - optional dependency
    _ENCODING = None


def stem(token: str) -> str:
    """Very light plural stemming ("webhooks" -> "webhook", "policies" -> "policy")."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [stem(t) for t in tokens]


def estimate_tokens(text: str) -> int:
    """LLM token count: exact with tiktoken, otherwise ~4 characters per token."""
    if _ENCODING is not None:
        return len(_ENCODING.encode(text))
    return max(1, (len(text) + 3) // 4)


def jaccard(a: str, b: str) -> float:
    sa, sb = set(tokenize(a)), set(tokenize(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
