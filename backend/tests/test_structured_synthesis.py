"""Behavioral contracts for deterministic claim and operand provenance."""

from app.reasoning.structured_synthesis import synthesize


QUESTION = "Doanh thu năm 2024 tăng bao nhiêu tỷ VNĐ và bao nhiêu phần trăm so với năm 2023?"


def table(evidence_id, page, year, value, *, unit="tỷ VNĐ", metric="Tổng doanh thu", document="report", bbox=None):
    return {
        "evidence_id": evidence_id, "document_id": document, "page": page,
        "type": "table", "caption": "Kết quả kinh doanh", "content": f"{metric} {year}: {value}",
        "metadata": {
            "unit": unit,
            "rows": [["Chỉ tiêu", str(year)], [metric, value]],
            "cell_bboxes": [[None, None], [None, bbox]],
        },
    }


def sources():
    return [
        table("start", 11, 2023, "52.618", bbox={"x0": 1, "y0": 2, "x1": 3, "y1": 4}),
        table("end", 35, 2024, "62.849"),
    ]


def test_cross_page_growth_has_verified_operands_and_real_source_refs():
    result = synthesize(QUESTION, sources(), document_id="report")
    assert result["status"] == "supported"
    assert result["answer"] == "Tăng 10.231 tỷ VNĐ, tương ứng khoảng 19,4%."
    assert result["pages"] == [11, 35]
    assert result["answer_evidence_ids"] == ["end", "start"]
    assert [entry["operation"] for entry in result["calculations"]] == ["subtract", "relative_growth"]
    assert [entry["validation_status"] for entry in result["calculations"]] == ["valid", "valid"]
    facts = {fact["fact_id"]: fact for fact in result["facts"]}
    operands = result["calculations"][0]["operand_fact_ids"]
    assert [facts[f]["value"] for f in operands] == ["62.849", "52.618"]
    assert [facts[f]["source_refs"][0]["evidence_id"] for f in operands] == ["end", "start"]
    assert facts[operands[0]]["source_refs"][0]["bbox"] is None
    assert facts[operands[1]]["source_refs"][0]["bbox"] == {"x0": 1, "y0": 2, "x1": 3, "y1": 4}
    assert result["claims"][0]["calculation_ids"] == ["calc-1", "calc-2"]


def test_growth_rejects_missing_operand():
    assert synthesize(QUESTION, sources()[:1], document_id="report")["status"] == "unsupported"


def test_growth_rejects_incompatible_units():
    data = sources()
    data[1]["metadata"]["unit"] = "triệu VNĐ"
    assert synthesize(QUESTION, data, document_id="report")["status"] == "unsupported"


def test_growth_rejects_metric_or_document_mismatch():
    data = sources()
    data[1]["metadata"]["rows"][1][0] = "Lợi nhuận"
    assert synthesize(QUESTION, data, document_id="report")["status"] == "unsupported"
    data = sources()
    data[1]["document_id"] = "another-report"
    assert synthesize(QUESTION, data)["status"] == "unsupported"


def test_growth_rejects_ambiguous_year_candidates():
    data = sources() + [table("other", 51, 2024, "65.000")]
    assert synthesize(QUESTION, data, document_id="report")["status"] == "unsupported"


def test_growth_rejects_zero_denominator():
    data = sources()
    data[0]["metadata"]["rows"][1][1] = "0"
    assert synthesize(QUESTION, data, document_id="report")["status"] == "unsupported"


def test_growth_and_text_claim_have_separate_sources():
    question = "Doanh thu 2024 tăng bao nhiêu phần trăm và khối nào được xác định là động lực dẫn dắt?"
    driver = {
        "evidence_id": "driver", "document_id": "report", "page": 51,
        "type": "text", "content": "Khối Công nghệ là động lực dẫn dắt, với tăng trưởng doanh thu 24,4%."
    }
    result = synthesize(question, sources() + [driver], document_id="report")
    assert result["status"] == "supported"
    assert len(result["requirements"]) == len(result["claims"]) == 2
    assert [claim["evidence_ids"] for claim in result["claims"]] == [["end", "start"], ["driver"]]
    assert set(result["pages"]) == {11, 35, 51}
    assert "19,4%" in result["answer"] and "Khối Công nghệ" in result["answer"]


def test_missing_or_negated_prose_refuses_whole_compound_answer():
    question = "Doanh thu 2024 tăng bao nhiêu phần trăm và khối nào được xác định là động lực dẫn dắt?"
    assert synthesize(question, sources(), document_id="report")["status"] == "unsupported"
    negative = {
        "evidence_id": "driver", "document_id": "report", "page": 51,
        "type": "text", "content": "Khối Công nghệ không phải là động lực dẫn dắt."
    }
    assert synthesize(question, sources() + [negative], document_id="report")["status"] == "unsupported"


def test_non_structured_questions_remain_legacy():
    assert synthesize("Ai là người phát biểu trong đoạn hội thoại?", sources()) is None
