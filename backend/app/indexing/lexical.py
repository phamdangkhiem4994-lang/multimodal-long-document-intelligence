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

    def add(self, item_id: str, text: str) -> None:
        self.documents[item_id] = text
        self._avg_len = sum(len(self._tokens(x)) for x in self.documents.values()) / max(len(self.documents), 1)

    def search(self, query: str, k: int = 5) -> list[dict]:
        q = Counter(self._tokens(query))
        n = len(self.documents)
        scored = []
        for item_id, text in self.documents.items():
            tokens = self._tokens(text)
            freq = Counter(tokens)
            score = 0.0
            for term, count in q.items():
                if term not in freq:
                    continue
                df = sum(term in self._tokens(doc) for doc in self.documents.values())
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
                score += idf * count
            scored.append({"id": item_id, "score": score})
        return sorted(scored, key=lambda x: x["score"], reverse=True)[:k]

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())
