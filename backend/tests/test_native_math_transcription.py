"""Regression for PDFs whose embedded math font has a broken ToUnicode map."""

from pathlib import Path

import pymupdf
import pytest

from app.ingestion.layout import extract_vector_formulas
from app.ingestion import math_glyphs
from app.ingestion.pipeline import DocumentIngestionPipeline
from app.indexing.indexer import HierarchicalIndexer
from app.query.pipeline import QueryPipeline
from app.retrieval.service import HybridRetrievalService


_TNU = Path(__file__).resolve().parents[2] / "workspace/evaluation/documents/tnu-15000-vi.pdf"


@pytest.fixture
def simple_fraction_page(monkeypatch, request):
    """Use real PDF text geometry with a controlled decoded glyph map."""
    with pymupdf.open() as document:
        page = document.new_page(width=300, height=150)
        page.insert_text((10, 60), "Precision:", fontsize=8)
        page.insert_text((230, 60), "(2)", fontsize=8)
        before, numerator, denominator = getattr(request, "param", ("P=", "TP", "TP+FP"))
        page.insert_text((60, 60), before, fontsize=10)
        page.insert_text((110, 50), numerator, fontsize=10)
        page.insert_text((105, 68), denominator, fontsize=10)
        page.draw_line((100, 55), (165, 55))
        page.insert_text((10, 110), "Unrelated prose", fontname="cour", fontsize=10)

        def glyph_maps(source):
            return {"Helvetica": {
                gid: chr(code) for span in source.get_texttrace()
                if span["font"] == "Helvetica"
                for code, gid, *_ in span["chars"]
            }}

        monkeypatch.setattr(math_glyphs, "_glyph_maps", glyph_maps)
        yield page


@pytest.mark.parametrize("simple_fraction_page, expected", [
    (("P=", "TP", "TP+FP"), "P=(TP)/(TP+FP)"),
    (("R=", "TP", "TP+FN"), "R=(TP)/(TP+FN)"),
    (("F1=2.", "P.R", "P+R"), "F1=2·(P·R)/(P+R)"),
    (("P=", "T P", "TP + FP"), "P=(TP)/(TP+FP)"),
], indirect=["simple_fraction_page"])
def test_simple_fraction_preserves_supported_native_transcription(simple_fraction_page, expected):
    formula, = extract_vector_formulas(simple_fraction_page)
    assert formula["metadata"]["transcription"] == expected
    assert formula["metadata"]["transcription_status"] == "native_math_glyphs"


@pytest.mark.parametrize("failure", ["missing_glyph", "unrecognized_span"])
def test_fraction_rejects_incomplete_decoding(simple_fraction_page, monkeypatch, failure):
    if failure == "missing_glyph":
        original_maps = math_glyphs._glyph_maps

        def missing_operator(page):
            return {font: {gid: char for gid, char in mapping.items() if char != "+"}
                    for font, mapping in original_maps(page).items()}

        monkeypatch.setattr(math_glyphs, "_glyph_maps", missing_operator)
    else:
        # A meaningful operator in another font must not silently disappear.
        simple_fraction_page.insert_text((123, 50), "+", fontname="cour", fontsize=10)

    formula, = extract_vector_formulas(simple_fraction_page)
    assert formula["metadata"]["transcription_status"] == "visual_only"
    assert "transcription" not in formula["metadata"]
    assert "pdf_native:embedded_math_glyphs" not in formula["provenance"]


def test_fraction_ignores_nearby_prose_but_not_formula_operators(simple_fraction_page):
    # Like the real research PDF, ordinary text can share the broad equation
    # label envelope without belonging to the expression itself.
    simple_fraction_page.insert_text((110, 80), "Explanation", fontname="cour", fontsize=10)
    simple_fraction_page.insert_text((48, 45), " ", fontname="cour", fontsize=10)
    formula, = extract_vector_formulas(simple_fraction_page)
    assert formula["metadata"]["transcription"] == "P=(TP)/(TP+FP)"


@pytest.mark.parametrize("position, x, baseline", [
    ("numerator", 125, 50),
    ("denominator", 140, 68),
    ("before", 80, 60),
    ("after", 185, 60),
])
@pytest.mark.parametrize("offset", [-4, 4], ids=["superscript", "subscript"])
@pytest.mark.parametrize("fontsize", [6, 10], ids=["smaller", "same_size"])
def test_fraction_rejects_script_geometry(simple_fraction_page, position, x, baseline, offset, fontsize):
    if position == "after":
        simple_fraction_page.insert_text((175, 60), "x", fontsize=10)
    simple_fraction_page.insert_text((x, baseline + offset), "2", fontsize=fontsize)

    formula, = extract_vector_formulas(simple_fraction_page)
    assert formula["metadata"]["transcription_status"] == "visual_only"
    assert "transcription" not in formula["metadata"]


def _formula(label: str, expression: str, *, evidence_id: str):
    return {
        "type": "formula", "content": f"{label}: (4)\n{expression}",
        "evidence_id": evidence_id, "page": 7,
        "bbox": {"x0": 1, "y0": 2, "x1": 10, "y1": 20},
        "metadata": {"transcription_status": "native_math_glyphs",
                     "transcription": expression, "equation_number": "4"},
        "provenance": ["pdf_native:embedded_math_glyphs"],
    }


def test_only_named_native_glyph_formula_is_grounded():
    f1 = _formula("F1-score", "F1=2·(P·R)/(P+R)", evidence_id="f1")
    precision = _formula("Precision", "P=(TP)/(TP+FP)", evidence_id="p")
    result = QueryPipeline._native_formula_answer(
        "Công thức F1 trong phần chỉ số đánh giá theo Precision P và Recall R?",
        [precision, f1], {"sources": ["formula_anchor"]}, [],
    )
    assert result["answer"] == "F1=2·(P·R)/(P+R)"
    assert result["grounding_status"] == "grounded"
    assert result["pages"] == [7]
    assert result["metadata"]["answer_evidence_ids"] == ["f1"]
    assert result["evidence"] == [f1]


def test_native_glyph_grounding_rejects_unmatched_ambiguous_and_unverified_inputs():
    f1 = _formula("F1-score", "F1=2·(P·R)/(P+R)", evidence_id="f1")
    precision = _formula("Precision", "P=(TP)/(TP+FP)", evidence_id="precision")
    recall = _formula("Recall", "R=(TP)/(TP+FN)", evidence_id="recall")
    assert QueryPipeline._native_formula_answer("Công thức Recall?", [f1], {}, []) is None
    assert QueryPipeline._native_formula_answer(
        "Công thức Precision và Recall được tính như thế nào?", [precision, recall], {}, [],
    ) is None
    assert QueryPipeline._native_formula_answer("Công thức F1?", [f1, f1], {}, []) is None
    assert QueryPipeline._native_formula_answer("Công thức F1?", [f1], {},
                                                 [{"status": "unsupported"}]) is None
    unsupported = {**f1, "metadata": {"transcription_status": "visual_only"}}
    assert QueryPipeline._native_formula_answer("Công thức F1?", [unsupported], {}, []) is None


def test_native_formula_shortcut_respects_requested_page():
    formula = _formula("F1-score", "F1=2·(P·R)/(P+R)", evidence_id="f1")
    assert QueryPipeline._native_formula_answer(
        "Công thức F1 ở trang 8?", [formula], {}, []) is None
    same_page = QueryPipeline._native_formula_answer(
        "Công thức F1 ở trang 7?", [formula], {}, [])
    assert same_page is not None and same_page["pages"] == [7]
    other = {**formula, "page": 8, "evidence_id": "other-f1"}
    selected = QueryPipeline._native_formula_answer(
        "Công thức F1 ở page 8?", [formula, other], {}, [])
    assert selected is not None
    assert selected["metadata"]["answer_evidence_ids"] == ["other-f1"]


@pytest.mark.skipif(not _TNU.is_file(), reason="Optional TNU research PDF fixture unavailable")
def test_tnu_pdf_math_glyphs_recover_three_distinct_numbered_fractions():
    with pymupdf.open(_TNU) as pdf:
        recovered = extract_vector_formulas(pdf[6])
    decoded = {e["metadata"]["equation_number"]: e for e in recovered}
    assert decoded["2"]["metadata"]["transcription"] == "P=(TP)/(TP+FP)"
    assert decoded["3"]["metadata"]["transcription"] == "R=(TP)/(TP+FN)"
    assert decoded["4"]["metadata"]["transcription"] == "F1=2·(P·R)/(P+R)"
    assert all(e["metadata"]["transcription_status"] == "native_math_glyphs"
               for e in decoded.values())
    assert all(e["bbox"]["y1"] < 307 for e in decoded.values())


@pytest.mark.skipif(not _TNU.is_file(), reason="Optional TNU research PDF fixture unavailable")
def test_tnu_pdf_formula_grounding_survives_indexing_and_retrieval():
    """Verify source provenance and exact page citation through the real pipeline."""
    document = DocumentIngestionPipeline().ingest(_TNU)
    indexer = HierarchicalIndexer()
    indexer.index(document)
    retriever = HybridRetrievalService(indexer)
    question = "Công thức F1 trong phần chỉ số đánh giá theo Precision P và Recall R?"
    retrieval = retriever.search(question, top_k=8, document_id=document["document_id"])
    f1 = [item for item in retrieval.evidence
          if item.get("type") == "formula" and "F1-score" in item.get("content", "")]
    assert len(f1) == 1
    assert "formula_anchor" in f1[0]["provenance"]
    assert "pdf_native:embedded_math_glyphs" in f1[0]["source_provenance"]

    result = QueryPipeline(retriever).run(question, document_id=document["document_id"], top_k=8)
    assert result["answer"] == "F1=2·(P·R)/(P+R)"
    assert result["grounding_status"] == "grounded"
    assert result["pages"] == [7]
    assert result["metadata"]["generator"] == "native-math-glyphs"
    assert result["metadata"]["answer_evidence_ids"] == [f1[0]["evidence_id"]]
    assert result["evidence"][0]["bbox"] == f1[0]["bbox"]
