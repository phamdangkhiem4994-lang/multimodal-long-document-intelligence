from __future__ import annotations

from dataclasses import dataclass, field
import re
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

    @staticmethod
    def requested_pages(query: str) -> set[int]:
        return {
            int(value)
            for value in re.findall(r"\b(?:trang|page)\s*(\d{1,4})\b", query.lower())
        }

    def _page_anchor_hits(self, pages: set[int], document_id: str | None) -> list[dict]:
        if not pages or document_id is None or self.indexer is None:
            return []
        elements = getattr(self.indexer, "elements", {})
        hits = []
        for key, item in elements.items():
            if item.get("document_id") != document_id:
                continue
            if int(item.get("page") or 0) not in pages:
                continue
            hits.append(
                {
                    **item,
                    "id": item["evidence_id"],
                    "_index_key": key,
                    "score": 1.0,
                }
            )
        return hits

    def page_render_evidence(self, document_id: str, pages: set[int]) -> list[dict]:
        if self.indexer is None or not pages:
            return []
        document = getattr(self.indexer, "documents", {}).get(document_id)
        if not document:
            return []
        rendered = []
        for page in document.get("pages", []):
            page_number = int(page.get("number") or 0)
            if page_number not in pages:
                continue
            rendered.append(
                {
                    "evidence_id": f"{document_id}:page:{page_number}:visual",
                    "document_id": document_id,
                    "page": page_number,
                    "bbox": {
                        "x0": 0.0,
                        "y0": 0.0,
                        "x1": float(page.get("width") or 0.0),
                        "y1": float(page.get("height") or 0.0),
                    },
                    "type": "page_image",
                    "content": str(page.get("raw_text", "")).strip(),
                    "caption": f"Trang {page_number}",
                    "level": "page",
                    "provenance": ["visual:page_render", "page_anchor"],
                }
            )
        return rendered

    @staticmethod
    def _is_ocr_text(item: dict[str, Any]) -> bool:
        if str(item.get("type", "")).lower() not in {"text", "paragraph"}:
            return False
        provenance = [
            *(item.get("provenance", []) or []),
            *(item.get("source_provenance", []) or []),
        ]
        return any("ocr" in str(source).lower() for source in provenance)

    def _ocr_neighbors(self, evidence: list[dict], radius: int = 2) -> list[dict]:
        if self.indexer is None or radius < 1:
            return []

        seen = {
            (item.get("document_id"), item.get("evidence_id"))
            for item in evidence
        }
        neighbors: list[dict] = []
        documents = getattr(self.indexer, "documents", {})
        evidence_fn = getattr(self.indexer, "evidence", None)

        for seed in evidence:
            if not self._is_ocr_text(seed):
                continue
            document_id = seed.get("document_id")
            page_number = int(seed.get("page") or 0)
            evidence_id = seed.get("evidence_id")
            document = documents.get(document_id)
            if not document or not evidence_id or page_number < 1:
                continue

            page = next(
                (
                    item
                    for item in document.get("pages", [])
                    if int(item.get("number") or 0) == page_number
                ),
                None,
            )
            if page is None:
                continue

            page_elements = page.get("elements", [])
            position = next(
                (
                    index
                    for index, item in enumerate(page_elements)
                    if item.get("element_id") == evidence_id
                ),
                None,
            )
            if position is None:
                continue

            start = max(0, position - radius)
            stop = min(len(page_elements), position + radius + 1)
            for sibling in page_elements[start:stop]:
                sibling_id = sibling.get("element_id")
                identity = (document_id, sibling_id)
                if not sibling_id or identity in seen or not self._is_ocr_text(sibling):
                    continue
                hydrated = evidence_fn(document_id, sibling_id) if callable(evidence_fn) else None
                neighbor = dict(hydrated or sibling)
                neighbor.setdefault("evidence_id", sibling_id)
                neighbor.setdefault("document_id", document_id)
                neighbor.setdefault("page", page_number)
                neighbor.setdefault("level", "element")
                neighbors.append(neighbor)
                seen.add(identity)

        return neighbors

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_id: str | None = None,
    ) -> RetrievalResult:
        if self.indexer is None:
            return RetrievalResult(query=query, metadata={"mode": "empty"})
        candidate_k = max(top_k * 4, 10)
        requested_pages = self.requested_pages(query)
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
            "page_anchor": self._page_anchor_hits(requested_pages, document_id),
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
                        "source_provenance": list(hit.get("provenance", []) or []),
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
                + 0.75 * components.get("page_anchor", 0.0)
                + 0.05
                * sum(
                    components.get(f"{source}_rrf", 0.0)
                    for source in ("dense", "lexical", "visual", "page_anchor")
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
                "requested_pages": sorted(requested_pages),
                "reranker": getattr(self.reranker, "mode", self.reranker.__class__.__name__),
            },
        )

    def expand(self, evidence: list[dict]) -> list[dict]:
        if self.indexer is None:
            return evidence
        seeds = [dict(item) for item in evidence]
        ocr_neighbors = self._ocr_neighbors(seeds)
        neighbors_by_page: dict[tuple[Any, int], list[str]] = {}
        for neighbor in ocr_neighbors:
            identity = (
                neighbor.get("document_id"),
                int(neighbor.get("page") or 0),
            )
            neighbors_by_page.setdefault(identity, []).append(neighbor["evidence_id"])

        for seed in seeds:
            if not self._is_ocr_text(seed):
                continue
            identity = (seed.get("document_id"), int(seed.get("page") or 0))
            contextual_ids = neighbors_by_page.get(identity, [])
            if not contextual_ids:
                continue
            related_ids = list(seed.get("related_evidence_ids", []) or [])
            seed["related_evidence_ids"] = list(
                dict.fromkeys([*related_ids, *contextual_ids])
            )

        first_hop = [
            *seeds,
            *ocr_neighbors,
            *self.indexer.related(evidence),
        ]
        return [*first_hop, *self.indexer.related(first_hop)]
