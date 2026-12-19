"""Semantic answer cache: reuse an answer when a new question embeds very close to a
previous one ("how do I reset my password" vs "how can I reset my password?").
Skipping retrieval and generation for repeat questions is the cheapest latency win."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np


class SemanticCache:
    def __init__(self, threshold: float = 0.95, max_entries: int = 512) -> None:
        self.threshold, self.max_entries = threshold, max_entries
        self._entries: OrderedDict[str, tuple[np.ndarray, Any]] = OrderedDict()
        self.hits = self.misses = 0

    def get(self, key: str, vector: np.ndarray) -> Any | None:
        if key in self._entries:
            self._entries.move_to_end(key)
            self.hits += 1
            return self._entries[key][1]
        best_key, best_sim = None, -1.0
        for k, (vec, _) in self._entries.items():
            sim = float(vec @ vector)
            if sim > best_sim:
                best_key, best_sim = k, sim
        if best_key is not None and best_sim >= self.threshold:
            self._entries.move_to_end(best_key)
            self.hits += 1
            return self._entries[best_key][1]
        self.misses += 1
        return None

    def put(self, key: str, vector: np.ndarray, value: Any) -> None:
        self._entries[key] = (vector, value)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
