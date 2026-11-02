"""Financial growth evidence must stay together without inventing cell coordinates."""

import pytest

from app.query.pipeline import QueryPipeline
from app.reasoning.structured_synthesis import synthesize
from app.retrieval.service import HybridRetrievalService, RetrievalResult


QUERY = "So sánh doanh thu thuần năm 2024 so với năm 2023, tăng bao nhiêu tỷ đồng và bao nhiêu phần trăm?"


def test_explicit_prose_growth_rate_remains_extractive():
    question = "Doanh thu năm 2024 tăng với tỷ lệ phần trăm nào?"
    blocks = [_item(1, "Doanh thu năm 2024 đạt 120 tỷ đồng, tăng 20% so với năm 2023. "
                      "Doanh thu năm 2023 đạt 100 tỷ đồng.")]

    class FixedRetriever:
        def search(self, query, top_k=5, document_id=None):
            return RetrievalResult(query=query, evidence=blocks, metadata={"visual_intent": False})

        def expand(self, evidence):
            return list(evidence)

    assert synthesize(question, blocks, document_id="annual") is None
    result = QueryPipeline(FixedRetriever()).run(question, document_id="annual")
    assert result["grounding_status"] == "grounded", result
    assert "20%" in result["answer"]
    assert result["metadata"]["answer_evidence_ids"] == [blocks[0]["evidence_id"]]
    assert result["metadata"]["selected_cells"] == []


def _item(number, content, *, doc="annual", page=7):
    return {
        "evidence_id": f"{doc}:page:{page}:block:{number}",
        "document_id": doc, "page": page, "type": "text", "content": content,
    }


def _report_blocks():
    return [
        _item(1, "Doanh thu thuần\n189.068\n161.428\n17%"),
        _item(2, "Chi phí quản lý"),
        _item(3, "Phân tích tình hình kinh doanh năm 2024"),
        _item(4, "Doanh thu thuần đạt 189.068 tỷ đồng, tăng"),
        _item(5, "27.640 tỷ đồng (tương đương 17,1%) so với năm"),
        _item(6, "2023, chủ yếu do các hoạt động kinh doanh."),
    ]


class _FakeIndex:
    def __init__(self, items):
        self.by_id = {item["evidence_id"]: item for item in items}
        self.documents = {
            "annual": {"pages": [{"number": 7, "elements": [
                {**item, "element_id": item["evidence_id"]} for item in items
            ]}]}
        }

    def evidence(self, document_id, evidence_id):
        return self.by_id[evidence_id]

    def related(self, evidence):
        return []


def test_financial_seed_expands_to_distant_same_page_narrative():
    blocks = _report_blocks()
    expanded = HybridRetrievalService(_FakeIndex(blocks)).expand([blocks[0]])
    assert {x["evidence_id"] for x in expanded} >= {
        blocks[3]["evidence_id"], blocks[4]["evidence_id"], blocks[5]["evidence_id"]
    }


def test_grounded_growth_from_split_narrative_and_table_like_text():
    result = synthesize(QUERY, _report_blocks(), document_id="annual")
    assert result["status"] == "supported"
    assert "189.068" in result["answer"]
    assert "161.428" in result["answer"]
    assert "27.640" in result["answer"]
    assert "17,1%" in result["answer"]
    assert result["pages"] == [7]
    assert result["selected_cells"] == []
    assert result["calculations"][0]["result"] == "27640"
    assert set(result["answer_evidence_ids"]) >= {
        "annual:page:7:block:4", "annual:page:7:block:5", "annual:page:7:block:6"
    }
    assert all(ref["row_index"] is None and ref["column_index"] is None
               for claim in result["claims"] for ref in claim["source_refs"])


def test_financial_narrative_rejects_wrong_metric_and_wrong_period():
    blocks = _report_blocks()
    blocks[3] = _item(4, "Lợi nhuận sau thuế đạt 189.068 tỷ đồng, tăng")
    assert synthesize(QUERY, blocks, document_id="annual")["status"] == "unsupported"
    blocks = _report_blocks()
    blocks[5] = _item(6, "2022, chủ yếu do các hoạt động kinh doanh.")
    assert synthesize(QUERY, blocks, document_id="annual")["status"] == "unsupported"


def test_financial_narrative_rejects_conflicting_row_and_document_scope():
    blocks = _report_blocks()
    blocks[0] = _item(1, "Doanh thu thuần\n189.068\n152.000\n17%")
    assert synthesize(QUERY, blocks, document_id="annual")["status"] == "unsupported"
    blocks = _report_blocks()
    blocks[4] = _item(5, blocks[4]["content"], doc="other")
    assert synthesize(QUERY, blocks, document_id="annual")["status"] == "unsupported"


def test_financial_narrative_rejects_wrong_rate_and_missing_context():
    blocks = _report_blocks()
    blocks[4] = _item(5, "27.640 tỷ đồng (tương đương 50,1%) so với năm")
    assert synthesize(QUERY, blocks, document_id="annual")["status"] == "unsupported"
    blocks = _report_blocks()
    blocks[2] = _item(3, "Phân tích tình hình kinh doanh")
    assert synthesize(QUERY, blocks, document_id="annual")["status"] == "unsupported"


def test_financial_narrative_without_evidence_remains_unsupported():
    result = synthesize(QUERY, [], document_id="annual")
    assert result is not None and result["status"] == "unsupported"


def test_conflicting_growth_claims_in_same_document_remain_unsupported():
    blocks = _report_blocks()
    blocks.extend([
        _item(1, "Phân tích kết quả kinh doanh năm 2024", page=8),
        _item(2, "Doanh thu thuần đạt 200.000 tỷ đồng, tăng", page=8),
        _item(3, "20.000 tỷ đồng (tương đương 11,1%) so với năm", page=8),
        _item(4, "2023, theo một thuyết minh khác.", page=8),
    ])
    result = synthesize(QUERY, blocks, document_id="annual")
    assert result["status"] == "unsupported"
    assert "ambiguous_narrative_growth" in result["reason"]


def test_narrative_growth_rejects_inconsistent_units():
    blocks = _report_blocks()
    blocks[4] = _item(5, "27.640 triệu đồng (tương đương 17,1%) so với năm")
    result = synthesize(QUERY, blocks, document_id="annual")
    assert result["status"] == "unsupported"


@pytest.mark.parametrize("block_count", [1, 2, 3, 4])
def test_narrative_growth_handles_up_to_four_consecutive_blocks(block_count):
    text = [
        "Doanh thu thuần đạt 189.068 tỷ đồng, tăng",
        "27.640 tỷ đồng (tương đương 17,1%)",
        "so với năm",
        "2023, chủ yếu do các hoạt động kinh doanh.",
    ]
    if block_count == 1:
        spans = [" ".join(text)]
    elif block_count == 2:
        spans = [" ".join(text[:2]), " ".join(text[2:])]
    elif block_count == 3:
        spans = [text[0], text[1], " ".join(text[2:])]
    else:
        spans = text
    items = [_item(1, "Phân tích tình hình kinh doanh năm 2024")]
    items += [_item(i + 2, content) for i, content in enumerate(spans)]
    result = synthesize(QUERY, items, document_id="annual")
    assert result["status"] == "supported"
    assert "189.068" in result["answer"]
    assert "17,1%" in result["answer"]
    assert result["selected_cells"] == []
    assert {ref["evidence_id"] for ref in result["claims"][0]["source_refs"]} == set(result["answer_evidence_ids"])


def test_proven_growth_repairs_sufficiency_metadata_without_fabricating_cells():
    blocks = _report_blocks()

    class FixedRetriever:
        def search(self, query, top_k=5, document_id=None):
            return RetrievalResult(query=query, evidence=blocks, metadata={"visual_intent": False})

        def expand(self, evidence):
            return list(evidence)

    result = QueryPipeline(FixedRetriever()).run(QUERY, document_id="annual")
    assert result["grounding_status"] == "grounded"
    assert result["metadata"]["synthesis"]["status"] == "supported"
    assert result["metadata"]["evidence_sufficiency"]["sufficient"] is True
    assert result["metadata"]["evidence_sufficiency"]["missing"] == []
    assert result["metadata"]["selected_cells"] == []
    assert result["pages"] == [7]
