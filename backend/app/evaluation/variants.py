"""Evaluation-only runtime switches for baselines and ablations.

These adapters leave production indexing, retrieval and query code unchanged.
Unsupported model families fail explicitly; no backend is silently substituted.
"""
from __future__ import annotations

import re
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace

from app.indexing.indexer import HierarchicalIndexer
from app.query.pipeline import QueryPipeline
from app.reasoning.pipeline import ReasoningPipeline
from app.retrieval.service import HybridRetrievalService, RetrievalResult


@dataclass(frozen=True, slots=True)
class PipelineVariant:
    name: str
    hierarchy: bool = True
    dense_text: bool = True
    visual_retrieval: bool = True
    lexical_retrieval: bool = True
    bm25: bool = True
    structural_retrieval: bool = True
    reranker: bool = True
    query_decomposition: bool = True
    evidence_expansion: bool = True
    evidence_graph: bool = True
    verification: bool = True
    visual_backend: str = "auto"
    vector_backend: str = "numpy"


def proposed_variant() -> PipelineVariant:
    return PipelineVariant(name="proposed")


BASELINES: dict[str, PipelineVariant] = {
    "baseline_a": PipelineVariant(
        name="baseline_a", hierarchy=False, visual_retrieval=False,
        lexical_retrieval=False, bm25=False, structural_retrieval=False,
        reranker=False, query_decomposition=False, evidence_expansion=False,
        evidence_graph=False, verification=False, visual_backend="none",
        vector_backend="faiss",
    ),
    "baseline_b": PipelineVariant(
        name="baseline_b", hierarchy=False, lexical_retrieval=False,
        bm25=False, structural_retrieval=False, reranker=False,
        query_decomposition=False, evidence_expansion=False,
        evidence_graph=False, verification=False, visual_backend="clip",
        vector_backend="faiss",
    ),
    "baseline_c": PipelineVariant(
        name="baseline_c", hierarchy=False, lexical_retrieval=False,
        bm25=False, structural_retrieval=False, reranker=False,
        query_decomposition=False, evidence_expansion=False,
        evidence_graph=False, verification=False,
        visual_backend="colpali_colqwen", vector_backend="faiss",
    ),
}

_ABLATION_FIELDS = {
    "without_hierarchy": "hierarchy",
    "without_visual_retrieval": "visual_retrieval",
    "without_bm25": "bm25",
    "without_reranker": "reranker",
    "without_query_decomposition": "query_decomposition",
    "without_evidence_expansion": "evidence_expansion",
    "without_evidence_graph": "evidence_graph",
    "without_verification": "verification",
}

ABLATIONS: dict[str, PipelineVariant] = {
    name: replace(proposed_variant(), name=name, **{field: False})
    for name, field in _ABLATION_FIELDS.items()
}
VARIANTS: dict[str, PipelineVariant] = {
    "proposed": proposed_variant(), **BASELINES, **ABLATIONS,
}


def effective_variant(variant: PipelineVariant, *, mode: str,
                      visual_provider: str) -> PipelineVariant:
    """Resolve available visual capability, refusing a no-op visual ablation."""
    if variant.visual_backend == "colpali_colqwen":
        raise ValueError("ColPali/ColQwen retrieval is not implemented in this runtime")
    if variant.vector_backend not in {"faiss", "numpy"}:
        raise ValueError(f"Unsupported vector backend: {variant.vector_backend}")
    has_visual = mode == "visual_vlm" and visual_provider in {"clip", "siglip"}
    if variant.name == "without_visual_retrieval" and not has_visual:
        raise ValueError(
            "without_visual_retrieval requires visual_vlm and a local CLIP/SigLIP model"
        )
    if variant.visual_retrieval and has_visual:
        if variant.visual_backend not in {"auto", visual_provider}:
            raise ValueError(
                f"Variant {variant.name} requires {variant.visual_backend}, "
                f"but the local visual model is {visual_provider}"
            )
        return replace(variant, visual_backend=visual_provider)
    return replace(variant, visual_retrieval=False, visual_backend="none")


class VariantIndexer(HierarchicalIndexer):
    """Variant-aware index, preserving the underlying production algorithms."""

    def __init__(self, variant: PipelineVariant, **kwargs):
        self.variant = variant
        super().__init__(**kwargs)

    def _context_paths(self, document):
        return super()._context_paths(document) if self.variant.hierarchy else {}

    def _item_level_evidence(self, parent):
        # Item-level children are part of the hierarchy, so the hierarchy
        # ablation removes them as well as section-title context.
        return super()._item_level_evidence(parent) if self.variant.hierarchy else []

    def _add_index_item(self, key, item, deferred=None):
        if not self.variant.hierarchy:
            item = {k: v for k, v in item.items()
                    if k not in {"section_id", "context_path"}}
        super()._add_index_item(key, item, deferred)

    def search_text(self, query, k=5, document_id=None):
        if not self.variant.lexical_retrieval:
            return []
        if self.variant.bm25:
            # Okapi BM25 with document term frequency and length normalization.
            return super().search_text(query, k, document_id)
        # Disabling the IDF scorer keeps lexical retrieval on, with a real
        # term-overlap scorer. The two flags therefore have distinct effects.
        terms = set(re.findall(r"\w+", query.casefold(), flags=re.UNICODE))
        if not terms:
            return []
        hits = []
        for key, item in self.elements.items():
            if document_id is not None and item["document_id"] != document_id:
                continue
            tokens = set(re.findall(r"\w+", self._retrieval_text(item).casefold(),
                                    flags=re.UNICODE))
            overlap = len(terms & tokens)
            if overlap:
                hits.append({"id": key, "score": overlap / len(terms)})
        hits.sort(key=lambda hit: (-hit["score"], hit["id"]))
        return self._hydrate(hits, k, document_id)

    def search_text_coverage(self, query, k=5, document_id=None):
        # This complementary lexical channel belongs to the BM25 variant;
        # the without_bm25 ablation uses only its explicit overlap scorer.
        if not (self.variant.lexical_retrieval and self.variant.bm25):
            return []
        return super().search_text_coverage(query, k, document_id)

    def search_vector(self, query, k=5, document_id=None):
        return (super().search_vector(query, k, document_id)
                if self.variant.dense_text else [])

    def search_visual(self, query, k=5, document_id=None):
        return (super().search_visual(query, k, document_id)
                if self.variant.visual_retrieval else [])


class FusionOnlyReranker:
    mode = "fusion-only"

    @staticmethod
    def rerank(query, candidates, top_k):
        ranked = sorted(candidates, key=lambda item: (
            -float(item.get("component_scores", {}).get("fusion", 0.0)),
            item["evidence_id"],
        ))
        return [
            {**item, "score": float(item.get("component_scores", {}).get("fusion", 0.0))}
            for item in ranked[:top_k]
        ]


class VariantRetriever(HybridRetrievalService):
    def __init__(self, indexer, variant: PipelineVariant):
        self.variant = variant
        self._original_query = ContextVar("evaluation_primary_query", default=None)
        super().__init__(indexer, reranker=None if variant.reranker else FusionOnlyReranker())

    def _page_anchor_hits(self, pages, document_id):
        return (super()._page_anchor_hits(pages, document_id)
                if self.variant.structural_retrieval else [])

    def search(self, query, top_k=5, document_id=None):
        primary = self._original_query.get()
        if primary is not None and not self.variant.query_decomposition and query != primary:
            return RetrievalResult(query=query, evidence=[],
                                   metadata={"query_decomposition": "disabled"})
        return super().search(query, top_k=top_k, document_id=document_id)

    def expand(self, evidence):
        return (super().expand(evidence) if self.variant.evidence_expansion
                else [dict(item) for item in evidence])

    def resolve_chart_percentage(self, document_id, query, evidence):
        # Baselines compare generic retrieval/reasoning; the proposed method's
        # deterministic PDF chart OCR would otherwise leak into their scores.
        if self.variant.name in BASELINES:
            return None
        return super().resolve_chart_percentage(document_id, query, evidence)


class VariantReasoningPipeline(ReasoningPipeline):
    def __init__(self, variant: PipelineVariant):
        super().__init__()
        self.variant = variant

    def prepare_answer_context(self, evidence, seed_ids, claims):
        if self.variant.evidence_graph:
            return super().prepare_answer_context(evidence, seed_ids, claims)
        # Preserve search/expansion order without graph traversal or reranking.
        distinct = list({item["evidence_id"]: item for item in evidence}.values())
        return {"evidence": distinct, "claims": self.verifier.verify(claims, distinct)}


class VariantQueryPipeline(QueryPipeline):
    def __init__(self, retriever: VariantRetriever, variant: PipelineVariant,
                 *, multimodal_reasoner=None):
        super().__init__(retriever, multimodal_reasoner=multimodal_reasoner)
        self.variant = variant
        self.reasoning = VariantReasoningPipeline(variant)

    def run(self, question, *, document_id=None, top_k=5, claims=None):
        token = self.retriever._original_query.set(question)
        try:
            result = super().run(
                question, document_id=document_id, top_k=top_k,
                claims=claims if self.variant.verification else [],
            )
        finally:
            self.retriever._original_query.reset(token)
        metadata = result.setdefault("metadata", {})
        if not self.variant.query_decomposition:
            metadata.get("retrieval", {}).pop("subqueries", None)
            metadata.get("retrieval", {}).pop("supplemental_clause_top_k", None)
            metadata["query_decomposition"] = "disabled"
        if not self.variant.verification:
            metadata["claim_verification"] = "disabled"
        return result


def variant_configuration(variant: PipelineVariant) -> dict:
    return {**asdict(variant), "lexical_method": (
        "disabled" if not variant.lexical_retrieval else
        "okapi_bm25" if variant.bm25 else
        "term_overlap"
    ), "verification_scope": "caller-provided claims"}
