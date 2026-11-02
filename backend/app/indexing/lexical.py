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
        self._term_frequencies: dict[str, Counter[str]] = {}
        self._lengths: dict[str, int] = {}
        self._document_frequency: Counter[str] = Counter()
        self._total_length = 0

    def add(self, item_id: str, text: str) -> None:
        tokens = self._tokens(text)
        if item_id in self.documents:
            self._document_frequency.subtract(self._term_sets[item_id])
            self._total_length -= self._lengths[item_id]
        self.documents[item_id] = text
        frequencies = Counter(tokens)
        self._term_frequencies[item_id] = frequencies
        self._term_sets[item_id] = set(frequencies)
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
            # Standard Okapi BM25: IDF, saturated term frequency, and
            # document-length normalization. Repeated query terms retain the
            # existing query multiplicity semantics.
            length_norm = 1 - self.b + self.b * self._lengths[item_id] / (self._avg_len or 1.0)
            for term, query_count in q.items():
                tf = self._term_frequencies[item_id].get(term, 0)
                if not tf:
                    continue
                df = self._document_frequency[term]
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
                score += query_count * idf * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)
            scored.append({"id": item_id, "score": score})
        return sorted(scored, key=lambda x: x["score"], reverse=True)[:k]

    def search_coverage(self, query: str, k: int = 5) -> list[dict]:
        """Complement BM25 with distinct term coverage for long evidence.

        Reuse the cached token sets so repeated queries do not tokenize the
        corpus. This is a candidate-recall signal, not a substitute for BM25.
        """
        terms = set(self._tokens(query))
        if not terms or k < 1:
            return []
        scored = [
            {"id": item_id, "score": len(terms & item_terms) / len(terms)}
            for item_id, item_terms in self._term_sets.items()
            if terms & item_terms
        ]
        return sorted(scored, key=lambda hit: (-hit["score"], hit["id"]))[:k]

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())
