"""Scoping and deep-row recall for ownership questions in long reports."""

from app.indexing.indexer import HierarchicalIndexer
from app.retrieval.service import HybridRetrievalService


QUESTION = (
    "Tỷ lệ biểu quyết và tỷ lệ lợi ích của Công ty Cổ phần Sản xuất "
    "Thiết bị Sao Bắc là bao nhiêu?"
)
ENTITY = "Công ty Cổ phần Sản xuất Thiết bị Sao Bắc"


def _table(element_id: str, voting: str, interest: str) -> dict:
    return {
        "element_id": element_id,
        "type": "table",
        "page": 171,
        "bbox": {"x0": 10, "y0": 20, "x1": 450, "y1": 600},
        "content": f"{ENTITY} | {voting} | {interest} " + "phụ lục " * 1500,
        "metadata": {
            "rows": [["59", ENTITY, "Sao Bắc", voting, interest, "", ""]],
            "column_headers": [
                "STT", "Tên công ty", "Tên viết tắt", "Tỷ lệ biểu quyết",
                "Tỷ lệ lợi ích", "Trụ sở", "Ngành nghề",
            ],
            "cell_bboxes": [[{"x0": n * 12.0} for n in range(7)]],
        },
    }


def test_ownership_recall_recovers_table_beyond_lexical_top_k_and_keeps_region():
    index = HierarchicalIndexer()
    # A short exact-token sentence systematically outranks a long PDF table
    # under Okapi BM25 length normalization, even if the table has the row.
    distractors = [
        {"element_id": f"text-{n}", "type": "text", "page": n + 1,
         "content": QUESTION}
        for n in range(90)
    ]
    index.index({"document_id": "annual", "elements": [*distractors, _table("actual", "99,90", "50,62")]})
    index.index({"document_id": "other", "elements": [_table("other-entity", "20,00", "30,00")]})

    assert "actual" not in {hit["id"] for hit in index.search_text(QUESTION, k=40, document_id="annual")}
    result = HybridRetrievalService(index).search(QUESTION, top_k=5, document_id="annual")

    chosen = next(item for item in result.evidence if item["evidence_id"] == "actual")
    assert chosen["document_id"] == "annual"
    assert chosen["page"] == 171
    assert chosen["bbox"] == {"x0": 10, "y0": 20, "x1": 450, "y1": 600}
    assert chosen["metadata"]["cell_bboxes"][0][3]["x0"] == 36.0
    assert "ownership_row" in chosen["provenance"]
    assert "other-entity" not in {item["evidence_id"] for item in result.evidence}


def test_ownership_row_recall_requires_exact_legal_name():
    index = HierarchicalIndexer()
    wrong = _table("different-company", "99,90", "50,62")
    wrong["metadata"]["rows"][0][1] = "Công ty Cổ phần Đầu tư Thiết bị Sao Bắc"
    index.index({"document_id": "annual", "elements": [wrong]})

    result = HybridRetrievalService(index).search(QUESTION, document_id="annual")
    assert "ownership_row" not in result.metadata["sources"]
