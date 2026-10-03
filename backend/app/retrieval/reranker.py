from __future__ import annotations

import re


class CandidateReranker:
    """Lightweight offline reranker used before an optional model reranker."""

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"\w+", text.lower()))

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        query_tokens = self._tokens(query)
        ranked = []
        for candidate in candidates:
            content_tokens = self._tokens(candidate.get("content", ""))
            exact = len(query_tokens & content_tokens) / max(len(query_tokens), 1)
            hierarchy = 1.0 if candidate.get("section_id") else 0.0
            components = dict(candidate.get("component_scores", {}))
            components.update({"exact_match": exact, "hierarchy": hierarchy})
            score = components.get("fusion", 0.0) + 0.15 * exact + 0.05 * hierarchy
            ranked.append({**candidate, "score": score, "component_scores": components})
        ranked.sort(key=lambda item: (-item["score"], item["evidence_id"]))
        return ranked[:top_k]
