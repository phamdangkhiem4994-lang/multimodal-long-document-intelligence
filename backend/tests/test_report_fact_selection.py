"""Regression scenarios for similarly named entities and report metrics."""

from app.reasoning.generator import GroundedAnswerGenerator
from app.reasoning.answer_selection import select_entity_percentage_cells
from app.query.pipeline import QueryPipeline
from app.retrieval.service import HybridRetrievalService, RetrievalResult
from app.retrieval.reranker import CandidateReranker
from app.reasoning.sufficiency import assess_evidence_sufficiency


def test_emissions_quantity_recovers_unit_from_adjacent_line():
    question = "Năm 2024, tổng lượng khí nhà kính phát thải theo Phạm vi 1 và Phạm vi 2 của Vingroup là bao nhiêu?"
    evidence = [
        {"evidence_id": "report:page:100:block:30", "document_id": "report", "page": 100,
         "type": "text", "content": question.replace("bao nhiêu?", "787.615"),
         "bbox": {"x0": 168, "y0": 100, "x1": 555, "y1": 112}},
        {"evidence_id": "report:page:100:block:31", "document_id": "report", "page": 100,
         "type": "text", "content": "tCO2e, trong đó, phát thải theo Phạm vi 1 chiếm 27,8%.",
         "bbox": {"x0": 168, "y0": 113, "x1": 555, "y1": 127}},
        {"evidence_id": "table", "document_id": "report", "page": 99,
         "type": "table", "content": "Tổng các Phạm vi | 2024", "metadata": {
             "rows": [["Chỉ tiêu", "2024"], ["Tổng các Phạm vi", "218.876"]]}},
    ]
    generator = GroundedAnswerGenerator()
    answer = generator.generate(question, evidence)
    assert "787.615 tCO2e" in answer["answer"]
    assert answer["pages"] == [100]
    assert answer["metadata"]["answer_evidence_ids"] == [item["evidence_id"] for item in evidence[:2]]
    assert answer["metadata"]["selected_cells"] == []
    for paraphrase in (
        "Tổng phát thải khí nhà kính của Vingroup theo Phạm vi 1 và 2 năm 2024 là bao nhiêu?",
        "Năm 2024 Vingroup có tổng lượng khí nhà kính phát thải theo Phạm vi 1 và Phạm vi 2 là bao nhiêu?",
        "Tổng lượng phát thải khí nhà kính theo Phạm vi 2 và Phạm vi 1 của Vingroup năm 2024 đạt bao nhiêu tCO2e?",
    ):
        result = generator.generate(paraphrase, evidence)
        assert "787.615 tCO2e" in result["answer"]
        assert result["pages"] == [100]
    for different in (question.replace("2024", "2023"), question.replace("Vingroup", "VinFast"),
                      question.replace(" và Phạm vi 2", ""), question.replace("bao nhiêu?", "bao nhiêu kgCO2e?"),
                      question.replace("bao nhiêu?", "bao nhiêu so với 2023?")):
        assert generator._split_emissions_fact(different, evidence) is None
    for invalid in ({"page": 101}, {"document_id": "other"},
                    {"bbox": {"x0": 168, "y0": 300, "x1": 555, "y1": 312}},
                    {"content": "tCO2e/tỷ đồng"}):
        assert generator._split_emissions_fact(question, [evidence[0], {**evidence[1], **invalid}]) is None


def test_financial_shortcut_does_not_bind_value_to_comparison_baseline():
    evidence = [
        {**_text("annual:page:7:block:1", 7, "Kết quả kinh doanh năm 2024"), "document_id": "annual"},
        {**_text("annual:page:7:block:2", 7,
                "Lợi nhuận sau thuế đạt 5.276 tỷ đồng, tăng 156% so với năm 2023."),
         "document_id": "annual"},
        {"evidence_id": "profit-table", "type": "table", "page": 8,
         "content": "Lợi nhuận sau thuế | 2024 | 2023", "metadata": {
             "unit": "tỷ đồng", "rows": [
                 ["Chỉ tiêu", "2024", "2023"], ["Lợi nhuận sau thuế", "5.276", "2.061"]]}},
    ]
    query = "Lợi nhuận sau thuế năm 2023 là bao nhiêu tỷ đồng?"
    assert GroundedAnswerGenerator._financial_narrative_fact(query, evidence) is None
    result = GroundedAnswerGenerator().generate(query, evidence)
    assert "2.061" in result["answer"]
    assert result["metadata"]["answer_evidence_ids"] == ["profit-table"]
    assert result["metadata"]["selected_cells"][0]["column_index"] == 2
    current = GroundedAnswerGenerator._financial_narrative_fact(
        "Lợi nhuận sau thuế năm 2024 là bao nhiêu tỷ đồng?", evidence)
    assert current is not None and "5.276" in current[0]


def test_financial_shortcut_requires_unambiguous_reporting_year():
    evidence = [{**_text("annual:page:7:block:2", 7,
                            "Lợi nhuận sau thuế đạt 5.276 tỷ đồng so với năm 2023."),
                 "document_id": "annual"}]
    assert GroundedAnswerGenerator._financial_narrative_fact(
        "Lợi nhuận sau thuế năm 2023 là bao nhiêu?", evidence) is None
    assert GroundedAnswerGenerator._financial_narrative_fact(
        "Lợi nhuận sau thuế năm 2023 và 2024 là bao nhiêu?", evidence) is None


def _text(evidence_id, page, content, score=0.5):
    return {
        "evidence_id": evidence_id,
        "page": page,
        "type": "text",
        "content": content,
        "score": score,
    }


def test_profit_after_tax_does_not_select_undistributed_profit_of_subsidiary():
    evidence = [
        _text("subsidiary", 138, "Lợi nhuận sau thuế chưa phân phối của Công ty Cổ phần Vinschool: 1.942 tỷ đồng.", .99),
        _text("group", 63, "Lợi nhuận sau thuế của Tập đoàn đạt 5.276 tỷ đồng, tăng 156,6% so với năm 2023.", .30),
    ]
    result = GroundedAnswerGenerator().generate(
        "Lợi nhuận sau thuế năm 2024 của Vingroup là bao nhiêu?", evidence
    )
    assert "5.276" in result["answer"]
    assert "1.942" not in result["answer"]
    assert result["metadata"]["answer_evidence_ids"] == ["group"]
    assert result["pages"] == [63]


def test_company_development_pillars_selects_explicit_enumeration():
    evidence = [
        _text("supplier", 118, "Định hướng phát triển các lĩnh vực trọng tâm là quản lý nhà cung cấp, môi trường và phát triển bền vững.", .95),
        _text("pillars", 65, "Tập đoàn tiếp tục củng cố ba trụ cột chính: Công nghệ – Công nghiệp, Thương mại Dịch vụ và Thiện nguyện Xã hội.", .25),
    ]
    result = GroundedAnswerGenerator().generate(
        "Tập đoàn định hướng phát triển theo những lĩnh vực trọng tâm nào?", evidence
    )
    assert "Công nghệ" in result["answer"]
    assert "Thương mại Dịch vụ" in result["answer"]
    assert "Thiện nguyện Xã hội" in result["answer"]
    assert result["metadata"]["answer_evidence_ids"] == ["pillars"]


def test_company_percentage_row_preserves_exact_entity_and_selected_cells():
    evidence = [{
        "evidence_id": "subsidiaries",
        "page": 171,
        "type": "table",
        "content": "Danh sách các công ty con",
        "metadata": {
            "rows": [
                ["STT", "Tên công ty", "Tên viết tắt", "Tỷ lệ biểu quyết", "Tỷ lệ lợi ích"],
                ["58", "VinFast Auto Ltd", "VinFast Auto", "50,67", "50,67"],
                ["59", "Công ty Cổ phần Sản Xuất và Kinh Doanh VinFast", "Công ty VinFast", "99,90", "50,62"],
                ["60", "Công ty Cổ phần Đầu tư và Phát triển VinFast", "VinFast Investment", "99,90", "50,62"],
            ],
            "cell_bboxes": [],
        },
    }]
    result = GroundedAnswerGenerator().generate(
        "Công ty Cổ phần Sản xuất và Kinh doanh VinFast có tỷ lệ biểu quyết và tỷ lệ lợi ích là bao nhiêu?",
        evidence,
    )
    assert "99,90%" in result["answer"]
    assert "50,62%" in result["answer"]
    assert "Sản Xuất" in result["answer"]
    assert {(cell["row_index"], cell["column_index"]) for cell in result["metadata"]["selected_cells"]} == {(2, 3), (2, 4)}


def test_company_percentage_lookup_refuses_wrong_entity_only():
    evidence = [{
        "evidence_id": "wrong-company", "page": 171, "type": "table",
        "content": "Danh sách công ty con",
        "metadata": {"rows": [
            ["Tên công ty", "Tỷ lệ biểu quyết", "Tỷ lệ lợi ích"],
            ["Công ty Cổ phần Đầu tư và Phát triển VinFast", "99,90", "50,62"],
        ]},
    }]
    result = GroundedAnswerGenerator().generate(
        "Công ty Cổ phần Sản xuất và Kinh doanh VinFast có tỷ lệ biểu quyết và tỷ lệ lợi ích là bao nhiêu?", evidence
    )
    assert result["grounding_status"] == "unsupported"
    assert result["metadata"]["selected_cells"] == []


def _realistic_vinfast_table():
    """An external-header PDF table: rows[0] is company 55, not headers."""
    rows = [
        ["55", "Công ty TNHH Giáo dục và Đào tạo VinAcademy", "VinAcademy", "100,00", "100,00", "", ""],
        ["58", "VinFast Auto Ltd", "VinFast Auto", "50,67", "50,67", "", ""],
        ["59", "Công ty Cổ phần\nSản Xuất và Kinh\nDoanh VinFast", "VinFast", "99,90", "50,62", "", ""],
        ["60", "Công ty Cổ phần Đầu tư và Phát triển VinFast", "VinFast Invest", "99,90", "50,62", "", ""],
    ]
    return {
        "evidence_id": "vingroup:page:171:block:139", "document_id": "vingroup",
        "page": 171, "type": "table", "bbox": {
            "x0": 34.0157, "y0": 123.534, "x1": 552.7555, "y1": 770.8302,
        },
        "content": "\n".join(" | ".join(row) for row in rows),
        "metadata": {
            "rows": rows,
            "cell_bboxes": [
                [dict(x0=c, y0=r, x1=c + 0.8, y1=r + 0.8) for c in range(7)]
                for r in range(len(rows))
            ],
        },
    }


def test_entity_ownership_reranking_keeps_full_legal_name_above_partial_matches():
    question = (
        "Trong danh sách công ty con, Công ty Cổ phần Sản xuất và Kinh doanh "
        "VinFast có tỷ lệ biểu quyết và tỷ lệ lợi ích là bao nhiêu?"
    )
    correct = _realistic_vinfast_table()
    correct["component_scores"] = {"fusion": 0.12}
    distractors = [
        {
            "evidence_id": f"distractor-{n}", "type": "table",
            "content": "VinFast: tỷ lệ lợi ích và tỷ lệ biểu quyết của công ty con",
            "metadata": {"rows": [
                ["Tên công ty", "Tỷ lệ biểu quyết", "Tỷ lệ lợi ích"],
                ["Công ty Cổ phần Đầu tư và Phát triển VinFast", "99,90", "50,62"],
            ]},
            "component_scores": {"fusion": 0.9},
        }
        for n in range(10)
    ]
    result = CandidateReranker().rerank(question, [*distractors, correct], top_k=5)
    assert correct["evidence_id"] in [item["evidence_id"] for item in result]
    assert result[0]["evidence_id"] == correct["evidence_id"]


def test_entity_ownership_sufficiency_requires_correct_legal_entity_and_both_metrics():
    question = (
        "Công ty Cổ phần Sản xuất và Kinh doanh VinFast có tỷ lệ "
        "biểu quyết và tỷ lệ lợi ích là bao nhiêu?"
    )
    wrong = _realistic_vinfast_table()
    wrong["metadata"]["rows"] = [wrong["metadata"]["rows"][3]]
    wrong["metadata"]["column_headers"] = [
        "TT", "Tên công ty", "Tên viết tắt", "Tỷ lệ biểu quyết", "Tỷ lệ lợi ích",
        "Trụ sở chính", "Hoạt động chính",
    ]
    assert not assess_evidence_sufficiency(question, [wrong])["sufficient"]

    correct = _realistic_vinfast_table()
    correct["metadata"]["column_headers"] = wrong["metadata"]["column_headers"]
    assert assess_evidence_sufficiency(question, [correct])["sufficient"]


def test_external_header_rows_select_correct_entity_and_cell_bboxes():
    item = _realistic_vinfast_table()
    item["metadata"]["column_headers"] = [
        "TT", "Tên công ty", "Tên viết tắt", "Tỷ lệ biểu quyết (%) (*)",
        "Tỷ lệ lợi ích (%)", "Trụ sở chính", "Hoạt động chính",
    ]
    question = "Công ty Cổ phần Sản xuất và Kinh doanh VinFast có tỷ lệ biểu quyết và tỷ lệ lợi ích là bao nhiêu?"
    result = select_entity_percentage_cells(question, [item])
    assert result is not None
    answer, evidence_id, cells = result
    assert "99,90%" in answer and "50,62%" in answer
    assert evidence_id == item["evidence_id"]
    assert {(cell["row_index"], cell["column_index"]) for cell in cells} == {(2, 3), (2, 4)}
    assert all(cell["bbox"] == item["metadata"]["cell_bboxes"][2][cell["column_index"]] for cell in cells)


def test_declared_headers_with_header_in_first_row_preserve_row_offset():
    item = _realistic_vinfast_table()
    headers = ["TT", "Tên công ty", "Tên viết tắt", "Tỷ lệ biểu quyết", "Tỷ lệ lợi ích", "Trụ sở chính", "Hoạt động chính"]
    item["metadata"]["column_headers"] = headers
    item["metadata"]["rows"].insert(0, headers)
    question = "Công ty Cổ phần Sản xuất và Kinh doanh VinFast có tỷ lệ biểu quyết và tỷ lệ lợi ích là bao nhiêu?"
    result = select_entity_percentage_cells(question, [item])
    assert result is not None
    assert {(cell["row_index"], cell["column_index"]) for cell in result[2]} == {(3, 3), (3, 4)}


def test_ownership_selector_refuses_invalid_headers_and_wrong_entity():
    question = "Công ty Cổ phần Sản xuất và Kinh doanh VinFast có tỷ lệ biểu quyết và tỷ lệ lợi ích là bao nhiêu?"
    item = _realistic_vinfast_table()
    assert select_entity_percentage_cells(question, [item]) is None
    item["metadata"]["column_headers"] = ["TT", "Tên công ty", "Tỷ lệ biểu quyết"]
    assert select_entity_percentage_cells(question, [item]) is None
    item["metadata"]["column_headers"] = ["TT", "Tên công ty", "Tên viết tắt", "Tỷ lệ biểu quyết", "Tỷ lệ lợi ích", "Trụ sở chính", "Hoạt động chính"]
    assert select_entity_percentage_cells("Công ty Cổ phần VinFast Trading có tỷ lệ biểu quyết và tỷ lệ lợi ích là bao nhiêu?", [item]) is None


def test_legacy_header_enrichment_uses_bbox_and_keeps_parallel_tables_distinct(monkeypatch):
    from types import SimpleNamespace

    first = _realistic_vinfast_table()
    second = {**first, "evidence_id": "other-side", "bbox": {
        "x0": 637.7953, "y0": 123.534, "x1": 1156.535, "y1": 805.7571,
    }}
    headers = ["TT", "Tên công ty", "Tên viết tắt", "Tỷ lệ biểu quyết (%) (*)", "Tỷ lệ lợi ích (%)", "Trụ sở chính", "Hoạt động chính"]

    class PDF:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def __len__(self):
            return 173

        def __getitem__(self, _page):
            tables = [
                SimpleNamespace(bbox=tuple(second["bbox"].values()), col_count=7, header=SimpleNamespace(names=["other"] * 7), extract=lambda: second["metadata"]["rows"]),
                SimpleNamespace(bbox=tuple(first["bbox"].values()), col_count=7, header=SimpleNamespace(names=headers), extract=lambda: first["metadata"]["rows"]),
            ]
            return SimpleNamespace(find_tables=lambda: SimpleNamespace(tables=tables))

    monkeypatch.setattr("app.retrieval.service.pymupdf.open", lambda _: PDF())
    service = HybridRetrievalService(indexer=SimpleNamespace(documents={"vingroup": {"source_path": "example.pdf"}}))
    enriched = service.complete_table_column_headers([first, second])
    assert enriched[0]["metadata"]["column_headers"] == headers
    assert enriched[1]["metadata"]["column_headers"] == ["other"] * 7
    assert "column_headers" not in first["metadata"]


def test_legacy_enrichment_recovers_exact_row_cells_from_matched_pdf_table(monkeypatch):
    from types import SimpleNamespace

    original = _realistic_vinfast_table()
    original["metadata"].pop("cell_bboxes")
    other = {**original, "evidence_id": "right-table", "bbox": {
        "x0": 637.7953, "y0": 123.534, "x1": 1156.535, "y1": 805.7571,
    }, "metadata": {"rows": [["42", "Other Corp", "", "80,00", "20,00", "", ""]]}}
    headers = ["TT", "Tên công ty", "Tên viết tắt", "Tỷ lệ biểu quyết (%) (*)", "Tỷ lệ lợi ích (%)", "Trụ sở chính", "Hoạt động chính"]

    def mock_table(item, start):
        rows = item["metadata"]["rows"]
        return SimpleNamespace(
            bbox=tuple(item["bbox"].values()), col_count=7,
            header=SimpleNamespace(names=headers),
            rows=[SimpleNamespace(cells=[(start + c, r * 10, start + c + .9, r * 10 + 8) for c in range(7)]) for r in range(len(rows))],
            extract=lambda: rows,
        )

    class PDF:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def __len__(self):
            return 173

        def __getitem__(self, _page):
            return SimpleNamespace(find_tables=lambda: SimpleNamespace(tables=[mock_table(other, 100), mock_table(original, 0)]))

    monkeypatch.setattr("app.retrieval.service.pymupdf.open", lambda _: PDF())
    service = HybridRetrievalService(indexer=SimpleNamespace(documents={"vingroup": {"source_path": "example.pdf"}}))
    enriched = service.complete_table_column_headers([original, other])
    assert enriched[0]["metadata"]["column_headers"] == headers
    assert enriched[0]["metadata"]["cell_bboxes"][2][3] == {"x0": 3, "y0": 20, "x1": 3.9, "y1": 28}
    assert enriched[1]["metadata"]["cell_bboxes"][0][3]["x0"] == 103
    assert "cell_bboxes" not in original["metadata"]


def test_legacy_enrichment_refuses_coordinates_if_pdf_rows_mismatch(monkeypatch):
    from types import SimpleNamespace

    item = _realistic_vinfast_table()
    item["metadata"].pop("cell_bboxes")
    mismatched = [row[:] for row in item["metadata"]["rows"]]
    mismatched[2][3] = "88,88"
    table = SimpleNamespace(
        bbox=tuple(item["bbox"].values()), col_count=7,
        header=SimpleNamespace(names=["TT", "Tên công ty", "Tên viết tắt", "Tỷ lệ biểu quyết", "Tỷ lệ lợi ích", "Trụ sở chính", "Hoạt động chính"]),
        rows=[SimpleNamespace(cells=[(c, r, c + 1, r + 1) for c in range(7)]) for r in range(len(mismatched))],
        extract=lambda: mismatched,
    )

    class PDF:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def __len__(self):
            return 173

        def __getitem__(self, _page):
            return SimpleNamespace(find_tables=lambda: SimpleNamespace(tables=[table]))

    monkeypatch.setattr("app.retrieval.service.pymupdf.open", lambda _: PDF())
    service = HybridRetrievalService(indexer=SimpleNamespace(documents={"vingroup": {"source_path": "example.pdf"}}))
    enriched = service.complete_table_column_headers([item])[0]
    assert "column_headers" in enriched["metadata"]
    assert "cell_bboxes" not in enriched["metadata"]


def test_text_table_with_page_visual_does_not_get_vetoed_by_vlm():
    class Retriever:
        def search(self, question, top_k=5, document_id=None):
            return RetrievalResult(query=question, evidence=[
                {
                    "evidence_id": "row", "type": "table", "page": 171,
                    "content": "Tỷ lệ biểu quyết | Tỷ lệ lợi ích | Công ty Cổ phần Sản xuất và Kinh doanh VinFast | 99,90 | 50,62",
                    "metadata": {"rows": [
                        ["Tên công ty", "Tỷ lệ biểu quyết", "Tỷ lệ lợi ích"],
                        ["Công ty Cổ phần Sản xuất và Kinh doanh VinFast", "99,90", "50,62"],
                    ]},
                },
                {
                    "evidence_id": "visual", "type": "page_image", "page": 171,
                    "content": "Trang 171", "caption": "Bảng công ty con",
                },
            ], metadata={"visual_intent": False})

        def expand(self, evidence):
            return list(evidence)

    class RefusingReasoner:
        enabled = True

        def generate(self, *_args):
            raise AssertionError("VLM must not override a verified entity row")

    result = QueryPipeline(Retriever(), multimodal_reasoner=RefusingReasoner()).run(
        "Công ty Cổ phần Sản xuất và Kinh doanh VinFast có tỷ lệ biểu quyết và tỷ lệ lợi ích là bao nhiêu?",
    )
    assert result["grounding_status"] == "grounded"
    assert "99,90%" in result["answer"] and "50,62%" in result["answer"]
    assert result["metadata"]["answer_evidence_ids"] == ["row"]
    assert len(result["metadata"]["selected_cells"]) == 2
