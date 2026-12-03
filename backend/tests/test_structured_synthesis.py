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


COMPARISON = "Doanh thu thuần của Vingroup năm 2024 là bao nhiêu? So sánh với năm 2023."


def test_comparison_retains_trailing_page_scope():
    result = synthesize(
        "Doanh thu thuần năm 2024 so với năm 2023, theo báo cáo hợp nhất ở trang 125?",
        [{**comparison_table(), "page": 125, "evidence_id": "consolidated"}, comparison_table()],
        document_id="report",
    )
    assert result["status"] == "supported"
    assert result["pages"] == [125]


def test_consolidated_revenue_without_page_does_not_use_the_esg_table():
    official = {**comparison_table(), "page": 125, "evidence_id": "financial",
                "context_path": ["Báo cáo kết quả hoạt động kinh doanh hợp nhất"]}
    official["metadata"]["rows"][1] = [
        "Doanh thu thuần về bán hàng và cung cấp dịch vụ (triệu VND)", "161.427.568", "189.068.040",
    ]
    result = synthesize(
        "doanh thu thuần hợp nhất của vingroup 2024 như thế nào, so sánh với 2023",
        [comparison_table(), official], document_id="report",
    )
    assert result["status"] == "supported"
    assert result["pages"] == [125]
    assert "189.068.040" in result["answer"] and "17,12%" in result["answer"]
    wrong_page = synthesize(
        "Theo bảng trang 101, doanh thu thuần hợp nhất Vingroup năm 2024 tăng bao nhiêu % so với năm 2023?",
        [comparison_table(), official], document_id="report",
    )
    assert wrong_page["status"] == "unsupported"
    assert wrong_page["pages"] == []


def test_comparison_verifies_each_indicator_and_converts_display_units():
    evidence = comparison_table()
    evidence["metadata"]["rows"].append(["Tổng tài sản (tỷ đồng)", "150.000", "210.000"])
    checks = [
        ("Doanh thu thuần năm 2024 so với tổng tài sản năm 2023 chênh lệch bao nhiêu tỷ đồng?",
         ("186.942", "150.000", "36.942")),
        ("Tổng tài sản năm 2024 so với doanh thu thuần năm 2024 chênh lệch bao nhiêu tỷ đồng?",
         ("210.000", "186.942", "23.058")),
        ("Chênh lệch giữa doanh thu thuần năm 2023 và năm 2024 là bao nhiêu tỷ đồng?",
         ("186.942", "151.938", "35.004")),
        ("Doanh thu thuần năm 2024 là bao nhiêu triệu VNĐ và tăng bao nhiêu phần trăm so với 2023?",
         ("186.942.000", "151.938.000", "23,04%")),
    ]
    for question, expected in checks:
        result = synthesize(question, [evidence], document_id="report")
        assert result["status"] == "supported"
        assert all(term in result["answer"] for term in expected)
        assert result["pages"] == [101]


def comparison_table():
    item = table("environment", 101, 2024, "186.942", unit="")
    item["metadata"]["rows"] = [["Tiêu chí", "2023", "2024"],
                               ["Doanh thu thuần (tỷ đồng) *", "151.938", "186.942"]]
    item["metadata"]["cell_bboxes"] = [[None, None, None], [
        None, {"x0": 10, "y0": 20, "x1": 20, "y1": 30}, {"x0": 30, "y0": 20, "x1": 40, "y1": 30},
    ]]
    return item


def test_year_lookup_followed_by_comparison_explains_growth_and_cites_both_cells():
    result = synthesize(COMPARISON, [comparison_table()], document_id="report")
    assert result["status"] == "supported"
    assert all(value in result["answer"] for value in ("trang 101", "186.942", "151.938", "tăng 35.004 tỷ đồng", "23,04%"))
    refs = result["claims"][0]["source_refs"]
    assert [ref["header"] for ref in refs] == ["2024", "2023"]
    assert refs[0]["bbox"] != refs[1]["bbox"]
    assert [entry["result"] for entry in result["calculations"]] == ["35004", "23.04"]


def test_year_comparison_handles_prior_year_and_decline_without_inflating_numbers():
    item = comparison_table()
    item["metadata"]["rows"][1] = ["Lợi nhuận sau thuế (tỷ đồng)", "1.250", "1.000"]
    for query in (
        "So sánh lợi nhuận sau thuế năm 2024 với năm trước",
        "Lợi nhuận sau thuế năm 2024 so với 2023?",
        "Lợi nhuận sau thuế năm 2024 giảm bao nhiêu so với năm 2023?",
    ):
        result = synthesize(query, [item], document_id="report")
        assert result["status"] == "supported"
        assert "giảm 250 tỷ đồng" in result["answer"]
        assert "20%" in result["answer"]
        assert [entry["result"] for entry in result["calculations"]] == ["-250", "-20"]


def test_year_comparison_declines_conflicting_units_and_missing_year():
    item = comparison_table()
    item["metadata"]["unit"] = "triệu đồng"
    assert synthesize(COMPARISON, [item], document_id="report")["status"] == "unsupported"
    item = comparison_table()
    item["metadata"]["rows"][1][1] = ""
    assert synthesize(COMPARISON, [item], document_id="report")["status"] == "unsupported"


LOOKUP_QUESTION = "Doanh thu năm 2023 là bao nhiêu và lợi nhuận năm 2024 là bao nhiêu?"


def test_compound_year_lookups_preserve_cells_and_pages():
    bbox = {"x0": 1, "y0": 2, "x1": 3, "y1": 4}
    evidence = [table("revenue", 11, 2023, "52.618", bbox=bbox),
                table("profit", 35, 2024, "11.000", metric="Lợi nhuận"),
                table("other", 40, 2024, "99.000", metric="Lợi nhuận chưa phân phối")]
    result = synthesize(LOOKUP_QUESTION, evidence, document_id="report")
    assert result["status"] == "supported"
    assert result["pages"] == [11, 35]
    assert result["answer_evidence_ids"] == ["revenue", "profit"]
    assert [fact["raw_value"] for fact in result["facts"]] == ["52.618", "11.000"]
    assert [cell["header"] for cell in result["selected_cells"]] == ["2023", "2024"]
    assert result["selected_cells"][0]["bbox"] == bbox
    assert [req["kind"] for req in result["requirements"]] == ["direct_lookup", "direct_lookup"]
    assert result["calculations"] == []


def test_compound_year_lookups_reject_missing_or_ambiguous_cells():
    revenue = table("revenue", 11, 2023, "52.618")
    profit = table("profit", 35, 2024, "11.000", metric="Lợi nhuận")
    for evidence in ([revenue], [revenue, profit, table("other", 40, 2024, "99.000", metric="Lợi nhuận")],
                     [revenue, table("wrong-doc", 35, 2024, "11.000", metric="Lợi nhuận", document="another")]):
        result = synthesize(LOOKUP_QUESTION, evidence, document_id="report")
        assert result["status"] == "unsupported"
        assert result["answer"] == ""


def test_single_year_lookup_remains_legacy():
    assert synthesize("Doanh thu năm 2023 là bao nhiêu?", sources()) is None


def test_shared_year_lookup_keeps_both_metrics_on_the_requested_page():
    evidence = [table("revenue", 11, 2024, "62.849"),
                table("assets", 11, 2024, "72.000", metric="Tổng tài sản"),
                table("other", 12, 2024, "70.000", metric="Tổng tài sản")]
    result = synthesize(
        "Theo bảng trang 11, tổng doanh thu và tổng tài sản FPT năm 2024 lần lượt là bao nhiêu?",
        evidence, document_id="report", document_title="FPT-2024",
    )
    assert result["status"] == "supported"
    assert result["pages"] == [11]
    assert [fact["raw_value"] for fact in result["facts"]] == ["62.849", "72.000"]
    wrong_company = synthesize(
        "Theo bảng trang 11, tổng doanh thu và tổng tài sản FPT năm 2024 lần lượt là bao nhiêu?",
        evidence, document_id="report", document_title="Vingroup-2024",
    )
    assert wrong_company["status"] == "unsupported"

    for question in (
        "Theo bảng trang 11, tổng doanh thu và tổng tài sản FPT năm 2024 là bao nhiêu?",
        "Theo bảng trang 10 hoặc trang 11, tổng doanh thu và tổng tài sản năm 2024 lần lượt là bao nhiêu?",
        "Theo bảng trang 11, tổng doanh thu năm 2024 là bao nhiêu và tổng tài sản năm 2024 là bao nhiêu?",
    ):
        result = synthesize(question, evidence, document_id="report", document_title="FPT-2024")
        assert result["status"] == "supported"
        assert result["pages"] == [11]
        assert [fact["raw_value"] for fact in result["facts"]] == ["62.849", "72.000"]
