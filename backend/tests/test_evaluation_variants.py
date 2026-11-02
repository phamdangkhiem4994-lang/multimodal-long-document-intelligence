"""Evaluation adapters must change real behavior, not just the report label."""
from dataclasses import fields, replace

import pytest

from app.evaluation.benchmark import evaluate_cases
from app.evaluation.variants import (
    ABLATIONS, BASELINES, VARIANTS, FusionOnlyReranker, PipelineVariant,
    VariantIndexer, VariantQueryPipeline, VariantReasoningPipeline,
    VariantRetriever, effective_variant, proposed_variant, variant_configuration,
)
from app.indexing.indexer import HierarchicalIndexer
from app.retrieval.reranker import CandidateReranker
from app.retrieval.service import HybridRetrievalService, RetrievalResult


def _document():
    items = [
        {"element_id": "a", "page": 1, "type": "text",
         "section_id": "sec", "content": "Revenue increased by 20%",
         "related_evidence_ids": ["b"]},
        {"element_id": "b", "page": 1, "type": "text",
         "section_id": "sec", "content": "Profit increased by 10%",
         "related_evidence_ids": []},
    ]
    return {
        "document_id": "doc", "sections": [{"section_id": "sec", "title": "Financial highlights"}],
        "pages": [{"number": 1, "elements": items}], "elements": items,
    }


def _indexer(variant):
    indexer = VariantIndexer(variant, embedder=None, visual_embedder=None)
    indexer.index(_document())
    return indexer


def test_every_declared_ablation_changes_only_its_named_flag():
    parent = proposed_variant()
    for name, variant in ABLATIONS.items():
        field = name.removeprefix("without_")
        assert getattr(variant, field) is False
        assert [f.name for f in fields(parent) if f.name != "name" and
                getattr(variant, f.name) != getattr(parent, f.name)] == [field]
    assert set(VARIANTS) == {"proposed", *BASELINES, *ABLATIONS}


def test_visual_backend_is_verified_and_unavailable_colpali_fails():
    with pytest.raises(ValueError, match="ColPali/ColQwen"):
        effective_variant(BASELINES["baseline_c"], mode="visual_vlm", visual_provider="clip")
    with pytest.raises(ValueError, match="requires clip"):
        effective_variant(BASELINES["baseline_b"], mode="visual_vlm", visual_provider="siglip")
    with pytest.raises(ValueError, match="requires visual_vlm"):
        effective_variant(ABLATIONS["without_visual_retrieval"], mode="text_only",
                          visual_provider="none")
    effective = effective_variant(proposed_variant(), mode="text_only", visual_provider="none")
    assert effective.visual_retrieval is False
    assert effective.visual_backend == "none"
    assert effective_variant(proposed_variant(), mode="visual_vlm",
                             visual_provider="siglip").visual_backend == "siglip"


@pytest.mark.parametrize("baseline", ["baseline_a", "baseline_b"])
def test_baselines_do_not_inherit_proposed_chart_ocr_resolver(baseline, monkeypatch):
    calls = []

    def proposed_chart(self, document_id, query, evidence):
        calls.append((document_id, query))
        return {"answer": "22%"}

    monkeypatch.setattr(HybridRetrievalService, "resolve_chart_percentage", proposed_chart)
    assert VariantRetriever(None, BASELINES[baseline]).resolve_chart_percentage(
        "doc", "What percent does Beta represent in the chart?", [],
    ) is None
    assert calls == []
    assert VariantRetriever(None, proposed_variant()).resolve_chart_percentage(
        "doc", "What percent does Beta represent in the chart?", [],
    ) == {"answer": "22%"}
    assert len(calls) == 1


def test_hierarchy_changes_indexed_context_and_query_hits():
    with_hierarchy = _indexer(proposed_variant())
    without_hierarchy = _indexer(ABLATIONS["without_hierarchy"])
    assert with_hierarchy.elements["doc:a"]["context_path"] == ["Financial highlights"]
    assert "context_path" not in without_hierarchy.elements["doc:a"]
    assert "section_id" not in without_hierarchy.elements["doc:a"]
    assert any(hit["score"] > 0 for hit in
               with_hierarchy.search_text("highlights", document_id="doc"))
    assert not any(hit["score"] > 0 for hit in
                   without_hierarchy.search_text("highlights", document_id="doc"))


def test_hierarchy_ablation_also_disables_derived_item_children():
    source = _document()
    source["elements"][0]["content"] = "1. First step 2. Second step 3. Third step"
    source["pages"][0]["elements"][0]["content"] = source["elements"][0]["content"]
    parent = VariantIndexer(proposed_variant(), embedder=None)
    parent.index(source)
    no_hierarchy = VariantIndexer(ABLATIONS["without_hierarchy"], embedder=None)
    no_hierarchy.index(source)
    assert any(":item:" in key for key in parent.elements)
    assert not any(":item:" in key for key in no_hierarchy.elements)


def test_lexical_and_idf_toggle_independently_from_dense():
    enabled = _indexer(proposed_variant())
    overlap = _indexer(ABLATIONS["without_bm25"])
    disabled = _indexer(replace(proposed_variant(), lexical_retrieval=False))
    assert enabled.search_text("revenue", document_id="doc")
    assert enabled.search_text_coverage("revenue", document_id="doc")
    assert overlap.search_text("revenue", document_id="doc")
    assert overlap.search_text_coverage("revenue", document_id="doc") == []
    assert disabled.search_text("revenue", document_id="doc") == []
    assert disabled.search_text_coverage("revenue", document_id="doc") == []
    assert overlap.search_text("revenue", document_id="doc")[0]["score"] == 1.0
    assert variant_configuration(ABLATIONS["without_bm25"])["lexical_method"] == "term_overlap"
    assert variant_configuration(proposed_variant())["lexical_method"] == "okapi_bm25"


def test_dense_text_and_visual_search_have_separate_gates(monkeypatch):
    class Embedder:
        def encode(self, text):
            return [1.0, 0.0] if "revenue" in text.lower() else [0.0, 1.0]

    dense = VariantIndexer(proposed_variant(), embedder=Embedder())
    dense.index(_document())
    disabled = VariantIndexer(replace(proposed_variant(), dense_text=False),
                              embedder=Embedder())
    disabled.index(_document())
    assert dense.search_vector("revenue", document_id="doc")
    assert disabled.search_vector("revenue", document_id="doc") == []

    seen = []

    def search_visual(self, query, k, document_id):
        seen.append(query)
        return [{"evidence_id": "visual", "page": 1, "score": 0.8}]

    monkeypatch.setattr(HierarchicalIndexer, "search_visual", search_visual)
    assert dense.search_visual("chart", 5, "doc")
    no_visual = _indexer(ABLATIONS["without_visual_retrieval"])
    assert no_visual.search_visual("chart", 5, "doc") == []
    assert seen == ["chart"]


def test_page_anchor_is_a_separate_structural_retrieval_switch():
    enabled = VariantRetriever(_indexer(proposed_variant()), proposed_variant())
    disabled = VariantRetriever(_indexer(replace(proposed_variant(),
                                               structural_retrieval=False)),
                                replace(proposed_variant(), structural_retrieval=False))
    assert len(enabled._page_anchor_hits({1}, "doc")) == 2
    assert disabled._page_anchor_hits({1}, "doc") == []


def test_reranker_ablation_uses_fusion_score_without_query_heuristics():
    candidates = [
        {"evidence_id": "a", "content": "irrelevant",
         "component_scores": {"fusion": 0.8}},
        {"evidence_id": "b", "content": "revenue increased",
         "component_scores": {"fusion": 0.3}},
    ]
    fusion = FusionOnlyReranker().rerank("revenue increased", candidates, 2)
    assert [item["evidence_id"] for item in fusion] == ["a", "b"]
    assert fusion[0]["score"] == 0.8
    assert isinstance(VariantRetriever(None, proposed_variant()).reranker, CandidateReranker)
    assert isinstance(VariantRetriever(None, ABLATIONS["without_reranker"]).reranker,
                      FusionOnlyReranker)


def test_query_decomposition_off_skips_clause_searches(monkeypatch):
    searched = []

    def search(self, query, top_k=5, document_id=None):
        searched.append(query)
        return RetrievalResult(query=query, evidence=[], metadata={"visual_intent": False})

    monkeypatch.setattr(HybridRetrievalService, "search", search)
    question = "What was revenue in 2025 and what was profit in 2025?"
    enabled = VariantQueryPipeline(VariantRetriever(None, proposed_variant()),
                                   proposed_variant())
    enabled.run(question, document_id="doc")
    assert any(query != question for query in searched)
    searched.clear()
    disabled_variant = ABLATIONS["without_query_decomposition"]
    disabled = VariantQueryPipeline(VariantRetriever(None, disabled_variant),
                                    disabled_variant)
    result = disabled.run(question, document_id="doc")
    assert searched and set(searched) == {question}
    assert result["metadata"]["query_decomposition"] == "disabled"


def test_evidence_expansion_off_stops_related_evidence_loading():
    seed = dict(_indexer(proposed_variant()).elements["doc:a"])
    on = VariantRetriever(_indexer(proposed_variant()), proposed_variant())
    off = VariantRetriever(_indexer(ABLATIONS["without_evidence_expansion"]),
                           ABLATIONS["without_evidence_expansion"])
    assert "b" in [item["evidence_id"] for item in on.expand([seed])]
    assert [item["evidence_id"] for item in off.expand([seed])] == ["a"]


def test_evidence_graph_ablation_preserves_original_order():
    a = {"evidence_id": "a", "content": "source"}
    b = {"evidence_id": "b", "content": "related", "related_evidence_ids": ["a"]}
    on = VariantReasoningPipeline(proposed_variant()).prepare_answer_context([a, b], ["b"], [])
    off = VariantReasoningPipeline(ABLATIONS["without_evidence_graph"]).prepare_answer_context(
        [a, b], ["b"], []
    )
    assert [item["evidence_id"] for item in on["evidence"]] == ["b", "a"]
    assert [item["evidence_id"] for item in off["evidence"]] == ["a", "b"]


def test_disabling_claim_verification_changes_claim_output_without_fabricating_support(monkeypatch):
    evidence = [{"evidence_id": "a", "document_id": "doc", "page": 1,
                 "type": "text", "content": "Revenue increased by 20%", "score": 0.9}]

    def search(self, query, top_k=5, document_id=None):
        return RetrievalResult(query=query, evidence=evidence,
                               metadata={"visual_intent": False})

    monkeypatch.setattr(HybridRetrievalService, "search", search)
    claims = [{"claim_id": "c", "evidence_ids": ["a"], "text": "Revenue decreased by 50%"}]
    enabled = VariantQueryPipeline(VariantRetriever(None, proposed_variant()),
                                   proposed_variant())
    on = enabled.run("What was revenue?", document_id="doc", claims=claims)
    variant = ABLATIONS["without_verification"]
    off = VariantQueryPipeline(VariantRetriever(None, variant), variant).run(
        "What was revenue?", document_id="doc", claims=claims
    )
    assert on["claims"][0]["status"] == "unsupported"
    assert off["claims"] == []
    assert off["metadata"]["claim_verification"] == "disabled"


def test_case_validation_rejects_duplicate_ids_and_bad_claims():
    class Pipeline:
        def run(self, question, **kwargs):
            return {"answer": "ok", "pages": [1], "evidence": [], "metadata": {}}

    case = {"id": "dup", "question": "q", "document_id": "doc",
            "answers": ["ok"], "pages": [1]}
    with pytest.raises(ValueError, match="Duplicate case id"):
        evaluate_cases(Pipeline(), [case, dict(case)])
    with pytest.raises(ValueError, match="claims"):
        evaluate_cases(Pipeline(), [{**case, "claims": "fake"}])


def test_invalid_pipeline_output_scores_zero_and_preserves_denominator():
    class Pipeline:
        def run(self, question, **kwargs):
            if question == "invalid":
                return {"answer": "ok", "pages": "not-a-list"}
            return {"answer": "ok", "pages": [1], "evidence": [], "metadata": {}}

    cases = [{"id": q, "question": q, "document_id": "doc",
              "answers": ["ok"], "pages": [1]} for q in ("valid", "invalid")]
    report = evaluate_cases(Pipeline(), cases)
    assert report["summary"]["cases"] == 2
    assert report["summary"]["failed_cases"] == 1
    assert report["summary"]["exact_match"] == 0.5
