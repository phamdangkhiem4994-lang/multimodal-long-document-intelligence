from app.ingestion.pipeline import DocumentIngestionPipeline
from app.ingestion.structure import build_structure
from app.ingestion.routing import text_quality


def test_heading_sections_cover_cross_page_elements(sample_heading_pdf):
    ir = DocumentIngestionPipeline().ingest(sample_heading_pdf)
    assert len(ir["sections"]) == 2
    assert ir["sections"][0]["title"] == "1. Results"
    assert ir["sections"][1]["start_page"] == 2
    revenue = next(e for e in ir["elements"] if "Revenue 2024" in e["content"])
    assert revenue["section_id"] == ir["sections"][0]["section_id"]
    assert revenue["element_id"] in ir["sections"][0]["element_ids"]


def item(identity, kind, text, y, page=1):
    return {"element_id": identity, "type": kind, "content": text, "page": page,
            "bbox": {"x0": 50, "x1": 350, "y0": y, "y1": y + 20},
            "provenance": []}


def test_caption_links_only_to_matching_nearby_modality():
    elements = [item("h", "heading", "Results", 20),
                item("c", "caption", "Table 1. Revenue", 100),
                item("f", "figure", "", 125),
                item("t", "table", "2025 | 130", 140),
                item("d", "text", "Demand increased. See Table 1.", 200)]
    sections, relations = build_structure("doc", elements, 1)
    table = elements[3]
    assert table["caption"] == "Table 1. Revenue"
    assert "c" in table["related_evidence_ids"]
    assert "d" in table["related_evidence_ids"]
    assert "caption" not in elements[2]
    assert any(r["type"] == "references" and r["source_id"] == "d"
               and r["target_id"] == "t" for r in relations)
    from app.indexing.indexer import HierarchicalIndexer
    from app.query.pipeline import QueryPipeline
    from app.retrieval.service import HybridRetrievalService
    indexer = HierarchicalIndexer()
    indexer.index({"document_id": "doc", "elements": elements, "sections": sections})
    result = QueryPipeline(HybridRetrievalService(indexer)).run("Demand", top_k=1)
    assert {e["evidence_id"] for e in result["evidence"]} == {"d", "t", "c"}


def test_text_quality_does_not_misclassify_vietnamese_accents():
    assert text_quality("Doanh thu tăng trưởng năm 2025, đạt 130 tỷ đồng.") > 0.9
    assert text_quality("\ufffd\ufffd\ufffd\x00\ufffd") < 0.5
