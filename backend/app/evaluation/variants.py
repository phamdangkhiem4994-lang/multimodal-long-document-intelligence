from __future__ import annotations

from dataclasses import dataclass, replace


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
    visual_backend: str = "colpali_colqwen"
    vector_backend: str = "qdrant_faiss"


def proposed_variant() -> PipelineVariant:
    return PipelineVariant(name="proposed")


BASELINES: dict[str, PipelineVariant] = {
    "baseline_a": PipelineVariant(
        name="baseline_a",
        hierarchy=False,
        visual_retrieval=False,
        lexical_retrieval=False,
        bm25=False,
        structural_retrieval=False,
        reranker=False,
        query_decomposition=False,
        evidence_expansion=False,
        evidence_graph=False,
        verification=False,
        visual_backend="none",
        vector_backend="faiss",
    ),
    "baseline_b": PipelineVariant(
        name="baseline_b",
        hierarchy=False,
        visual_retrieval=True,
        lexical_retrieval=False,
        bm25=False,
        structural_retrieval=False,
        reranker=False,
        query_decomposition=False,
        evidence_expansion=False,
        evidence_graph=False,
        verification=False,
        visual_backend="clip",
        vector_backend="faiss",
    ),
    "baseline_c": PipelineVariant(
        name="baseline_c",
        hierarchy=False,
        visual_retrieval=True,
        lexical_retrieval=False,
        bm25=False,
        structural_retrieval=False,
        reranker=False,
        query_decomposition=False,
        evidence_expansion=False,
        evidence_graph=False,
        verification=False,
        visual_backend="colpali_colqwen",
        vector_backend="faiss",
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
