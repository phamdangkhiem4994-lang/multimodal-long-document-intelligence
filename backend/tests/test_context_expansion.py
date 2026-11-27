"""Isolated tests, run with: python -m pytest -q backend/tests/test_context_expansion.py"""
from app.retrieval.context_expansion import expand_context

DOC = "testdoc"

def make_item(page: int, block: int, content: str, doc: str = DOC) -> dict:
    return {
        "evidence_id": f"{doc}:page:{page}:block:{block}",
        "document_id": doc,
        "page": page,
        "type": "text",
        "content": content,
        "provenance": ["test"],
        "bbox": [0, 0, 1, 1],
    }


def test_radius_one_finds_neighbor_preserves_metadata():
    records = [make_item(8, 5, "before"), make_item(8, 6, "heading"), make_item(8, 7, "answer")]
    lookup = {r["evidence_id"]: r for r in records}
    result = expand_context([f"{DOC}:page:8:block:6"], lookup)
    assert result["retrieved_ids"] == [f"{DOC}:page:8:block:6"]
    assert result["context_ids"] == [f"{DOC}:page:8:block:5", f"{DOC}:page:8:block:7"]
    assert result["context_elements"][1]["provenance"] == ["test"]
    assert result["context_elements"][1]["bbox"] == [0, 0, 1, 1]


def test_no_cross_page_or_document_and_skip_empty():
    records = [make_item(8, 6, "heading"), make_item(8, 7, ""), make_item(9, 7, "next page"), make_item(8, 7, "other doc", "other")]
    lookup = {r["evidence_id"]: r for r in records}
    result = expand_context([f"{DOC}:page:8:block:6"], lookup)
    assert result["context_ids"] == []


def test_deduplication_and_limits():
    records = [make_item(8, x, f"text{x}") for x in range(4, 9)]
    lookup = {r["evidence_id"]: r for r in records}
    result = expand_context([f"{DOC}:page:8:block:6", f"{DOC}:page:8:block:7"], lookup, max_added=1, max_added_characters=5)
    assert result["context_ids"] == [f"{DOC}:page:8:block:5"]
    assert len(set(result["context_ids"])) == 1


def test_radius_zero():
    records = [make_item(8, 5, "before"), make_item(8, 6, "heading")]
    lookup = {r["evidence_id"]: r for r in records}
    assert expand_context([f"{DOC}:page:8:block:6"], lookup, radius=0)["context_ids"] == []


def test_adjacent_retrieval_context_reaches_reasoning_with_provenance():
    from types import SimpleNamespace
    from app.retrieval.service import HybridRetrievalService
    from app.reasoning.pipeline import ReasoningPipeline

    seed = make_item(8, 6, "main passage")
    neighbor = {**make_item(8, 7, "section title"), "type": "heading"}
    other_page = make_item(9, 7, "unrelated page")
    lookup = {(item["document_id"], item["evidence_id"]): item
              for item in (seed, neighbor, other_page)}
    indexer = SimpleNamespace(evidence=lambda doc, eid: lookup.get((doc, eid)))
    service = HybridRetrievalService(indexer)
    seeds = [seed["evidence_id"]]
    expanded = service.expand_adjacent([seed], seeds)
    context = ReasoningPipeline().prepare_answer_context(expanded, seeds, [])
    assert {item["evidence_id"] for item in context["evidence"]} == {
        seed["evidence_id"], neighbor["evidence_id"]}
    assert next(item for item in context["evidence"]
                if item["evidence_id"] == neighbor["evidence_id"]) == neighbor
    assert "related_evidence_ids" not in seed
