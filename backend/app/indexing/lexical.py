from __future__ import annotations

import math
import re
from collections import Counter


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents: dict[str, str] = {}
        self._avg_len = 0.0
        self._term_sets: dict[str, set[str]] = {}
        self._lengths: dict[str, int] = {}
        self._document_frequency: Counter[str] = Counter()
        self._total_length = 0

    def add(self, item_id: str, text: str) -> None:
        tokens = self._tokens(text)
        if item_id in self.documents:
            self._document_frequency.subtract(self._term_sets[item_id])
            self._total_length -= self._lengths[item_id]
        self.documents[item_id] = text
        self._term_sets[item_id] = set(tokens)
        self._lengths[item_id] = len(tokens)
        self._document_frequency.update(self._term_sets[item_id])
        self._total_length += len(tokens)
        self._avg_len = self._total_length / len(self.documents)

    def search(self, query: str, k: int = 5) -> list[dict]:
        q = Counter(self._tokens(query))
        n = len(self.documents)
        scored = []
        for item_id in self.documents:
            score = 0.0
            for term, count in q.items():
                if term not in self._term_sets[item_id]:
                    continue
                df = self._document_frequency[term]
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
                score += idf * count
            scored.append({"id": item_id, "score": score})
        return sorted(scored, key=lambda x: x["score"], reverse=True)[:k]

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())
