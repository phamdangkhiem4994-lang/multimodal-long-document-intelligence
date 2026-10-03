from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .reranker import CandidateReranker


@dataclass
class RetrievalResult:
    evidence: list[dict[str, Any]] = field(default_factory=list)
    query: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class HybridRetrievalService:
    def __init__(self, indexer: Any | None = None, reranker: CandidateReranker | None = None) -> None:
        self.indexer = indexer
        self.reranker = reranker or CandidateReranker()

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_id: str | None = None,
    ) -> RetrievalResult:
        if self.indexer is None:
            return RetrievalResult(query=query, metadata={"mode": "empty"})
        candidate_k = max(top_k * 4, 10)
        visual_intent = any(
            phrase in query.lower()
            for phrase in (
                "hình",
                "ảnh",
                "biểu đồ",
                "đồ thị",
                "sơ đồ",
                "bảng",
                "figure",
                "chart",
                "plot",
                "table",
                "visual",
            )
        )
        sources = {
            "lexical": [
                hit
                for hit in self.indexer.search_text(query, candidate_k, document_id)
                if float(hit["score"]) > 0
            ],
            "dense": [
                hit
                for hit in self.indexer.search_vector(query, candidate_k, document_id)
                if float(hit["score"]) > 0
            ],
            "visual": [
                hit
                for hit in (
                    self.indexer.search_visual(query, candidate_k, document_id)
                    if hasattr(self.indexer, "search_visual")
                    else []
                )
                if float(hit["score"]) > 0
            ],
        }
        fused: dict[str, dict[str, Any]] = {}
        for source, hits in sources.items():
            maximum = max((max(float(hit["score"]), 0.0) for hit in hits), default=0.0)
            for rank, hit in enumerate(hits, start=1):
                key = hit.get("_index_key", hit["id"])
                candidate = fused.setdefault(
                    key,
                    {
                        **{
                            k: v
                            for k, v in hit.items()
                            if k not in {"id", "_index_key", "score"}
                        },
                        "provenance": [],
                        "component_scores": {},
                    },
                )
                normalized = max(float(hit["score"]), 0.0) / maximum if maximum else 0.0
                candidate["component_scores"][source] = normalized
                candidate["component_scores"][f"{source}_rrf"] = 1.0 / (60 + rank)
                candidate["provenance"].append(source)

        weights = (
            {"dense": 0.30, "lexical": 0.20, "visual": 0.45}
            if visual_intent
            else {"dense": 0.45, "lexical": 0.35, "visual": 0.15}
        )
        for candidate in fused.values():
            components = candidate["component_scores"]
            candidate["component_scores"]["fusion"] = (
                weights["dense"] * components.get("dense", 0.0)
                + weights["lexical"] * components.get("lexical", 0.0)
                + weights["visual"] * components.get("visual", 0.0)
                + 0.05
                * sum(
                    components.get(f"{source}_rrf", 0.0)
                    for source in ("dense", "lexical", "visual")
                )
            )

        evidence = self.reranker.rerank(query, list(fused.values()), top_k)
        return RetrievalResult(
            query=query,
            evidence=evidence,
            metadata={
                "top_k": top_k,
                "candidate_count": len(fused),
                "sources": [name for name, hits in sources.items() if hits],
                "visual_intent": visual_intent,
                "reranker": getattr(self.reranker, "mode", self.reranker.__class__.__name__),
            },
        )

    def expand(self, evidence: list[dict]) -> list[dict]:
        if self.indexer is None:
            return evidence
        first_hop = [*evidence, *self.indexer.related(evidence)]
        return [*first_hop, *self.indexer.related(first_hop)]
