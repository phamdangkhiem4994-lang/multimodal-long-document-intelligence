import pytest
from fastapi.testclient import TestClient

from app.api.main import app, reset_index
from app.api import main as api_main
from app.indexing.indexer import HierarchicalIndexer
from app.query.pipeline import QueryPipeline
from app.reasoning.generator import GroundedAnswerGenerator
from app.reasoning.sufficiency import assess_evidence_sufficiency
from app.retrieval.service import HybridRetrievalService
from app.retrieval.reranker import CandidateReranker
from app.retrieval.service import RetrievalResult


class KeywordEmbedder:
    def encode(self, text: str) -> list[float]:
        lowered = text.lower()
        return [float("revenue" in lowered), float("method" in lowered)]


@pytest.mark.parametrize("question, series, values, expected", [
    ("Trong biểu đồ doanh số bán xe ô tô và xe máy điện VinFast, số ô tô điện bán năm 2023 và 2024 "
     "là bao nhiêu, tăng bao nhiêu phần trăm?", "ô tô điện",
     {"2023": "34.855", "2024": "97.399"}, "tăng 62.544 xe (179,44%)"),
    ("Trong biểu đồ doanh số ô tô điện VinFast, số ô tô điện bán năm 2024 tăng bao nhiêu phần trăm "
     "so với năm 2023?", "ô tô điện", {"2023": "34.855", "2024": "97.399"}, "tăng 62.544 xe (179,44%)"),
    ("Trong biểu đồ doanh số ô tô điện VinFast, số ô tô điện bán năm 2023 giảm bao nhiêu % "
     "so với năm 2024?", "ô tô điện", {"2023": "34.855", "2024": "97.399"}, "giảm 62.544 xe (64,21%)"),
    ("Trong biểu đồ doanh số VinFast, số xe máy điện bán năm 2023 và 2024 là bao nhiêu, "
     "tăng bao nhiêu phần trăm?", "xe máy điện", {"2023": "70.266", "2024": "70.977"}, "tăng 711 xe (1,01%)"),
    ("Trong biểu đồ doanh số ô tô điện VinFast, số ô tô điện bán năm 2024 và 2023 là bao nhiêu, "
     "tăng bao nhiêu phần trăm?", "ô tô điện",
     {"2023": "34.855", "2024": "97.399"}, "tăng 62.544 xe (179,44%)"),
    ("Theo biểu đồ doanh số VinFast trang 17, doanh số ô tô điện năm 2024 tăng bao nhiêu % so với 2023?",
     "ô tô điện", {"2023": "34.855", "2024": "97.399"}, "tăng 62.544 xe (179,44%)"),
    ("Theo biểu đồ doanh số VinFast trang 17, doanh số xe máy điện năm 2024 tăng bao nhiêu % so với 2023?",
     "xe máy điện", {"2023": "70.266", "2024": "70.977"}, "tăng 711 xe (1,01%)"),
    ("Theo biểu đồ doanh số VinFast trang 17, số ô tô điện bán năm 2024 nhiều hơn năm 2023 bao nhiêu chiếc?",
     "ô tô điện", {"2023": "34.855", "2024": "97.399"}, "tăng 62.544 xe."),
    ("Theo biểu đồ doanh số VinFast trang 17, số xe ô tô điện bán năm 2023 ít hơn năm 2024 bao nhiêu xe?",
     "ô tô điện", {"2023": "34.855", "2024": "97.399"}, "giảm 62.544 xe."),
    ("Theo biểu đồ doanh số VinFast trang 17, số ô tô điện bán năm 2024 tăng bao nhiêu % so với năm trước?",
     "ô tô điện", {"2023": "34.855", "2024": "97.399"}, "179,44%"),
    ("Theo biểu đồ ở trang 17, VinFast bán nhiều hơn bao nhiêu xe máy điện năm 2024 so với 2023?",
     "xe máy điện", {"2023": "70.266", "2024": "70.977"}, "711 xe"),
    ("Doanh số ô tô điện VinFast năm 2024 tăng bao nhiêu so với 2023, theo trang 17?",
     "ô tô điện", {"2023": "34.855", "2024": "97.399"}, "tăng 62.544 xe (179,44%)"),
    ("Theo biểu đồ trang 17, doanh số ô tô điện VinFast năm 2024 tăng bao nhiêu so với 2023?",
     "ô tô điện", {"2023": "34.855", "2024": "97.399"}, "tăng 62.544 xe (179,44%)"),
    ("Doanh số ô tô điện vinfast năm 2024 tăng bao nhiêu so với 2023?",
     "ô tô điện", {"2023": "34.855", "2024": "97.399"}, "tăng 62.544 xe (179,44%)"),
    ("Số ô tô điện VinFast bán năm 2023 giảm bao nhiêu so với năm 2024?",
     "ô tô điện", {"2023": "34.855", "2024": "97.399"}, "giảm 62.544 xe (64,21%)"),
])
def test_vehicle_chart_growth_uses_the_same_series_without_model_retrieval(question, series, values, expected):
    class Retriever:
        requested_pages = staticmethod(HybridRetrievalService.requested_pages)

        def search(self, *args, **kwargs):
            pytest.fail("A verified chart calculation should not use model retrieval")

        def labeled_chart_values(self, document_id, company, requested_series, year, pages):
            assert company.casefold() == "vinfast" and requested_series == series
            box = {"x0": 10, "y0": int(year), "x1": 20, "y1": int(year) + 1}
            yield {"evidence_id": "chart", "document_id": document_id, "page": 17, "type": "chart",
                   "bbox": box,
                   "metadata": {"chart_label_proof": {"value": values[year],
                                                       "bbox": box}}}

    answer = QueryPipeline(Retriever()).run(question, document_id="report")
    assert answer["grounding_status"] == "grounded"
    assert answer["pages"] == [17]
    assert all(value in answer["answer"] for value in values.values())
    assert expected in answer["answer"]
    assert len(answer["evidence"]) == 2


def test_vehicle_sales_chart_inference_respects_an_explicit_table_scope():
    from app.reasoning.chart_comparison import resolve_chart_comparison

    class Retriever:
        def labeled_chart_values(self, *args):
            pytest.fail("A chart cannot be used to answer a question scoped to the table")

    assert resolve_chart_comparison(
        "Theo bảng trang 17, doanh số ô tô điện VinFast năm 2024 tăng bao nhiêu so với 2023?",
        Retriever(), "report",
    ) is None


def test_cross_series_chart_percentage_uses_the_named_comparison_series():
    class Retriever:
        def labeled_chart_values(self, document_id, company, series, year, pages):
            value = {"ô tô điện": "97.399", "xe máy điện": "70.977"}[series]
            box = {"x0": 10, "y0": 20, "x1": 30, "y1": 40}
            yield {"evidence_id": "chart", "document_id": document_id, "page": 17, "type": "chart",
                   "metadata": {"chart_label_proof": {"value": value, "bbox": box}}}

    result = QueryPipeline(Retriever()).run(
        "Theo biểu đồ doanh số bán xe máy điện và ô tô điện VinFast, năm 2024 ô tô điện bán "
        "nhiều hơn xe máy điện bao nhiêu phần trăm?",
        document_id="report",
    )
    assert result["grounding_status"] == "grounded"
    assert "37,23%" in result["answer"]
    assert result["pages"] == [17]


@pytest.mark.parametrize("question, supported", [
    ("Theo biểu đồ trang 17, VinFast bán được bao nhiêu chiếc ô tô điện trong năm 2023?", True),
    ("Theo biểu đồ doanh số VinFast trang 17, năm 2022 bán được bao nhiêu ô tô điện?", False),
    ("Theo biểu đồ doanh số VinFast trang 17, giá trung bình một ô tô điện năm 2023 là bao nhiêu đồng?", False),
])
def test_vehicle_chart_lookup_requires_the_requested_series_label_and_quantity(question, supported):
    class Retriever:
        def search(self, *args, **kwargs):
            pytest.fail("The named chart should establish the value or refuse with no generic chart excerpt")

        def labeled_chart_values(self, document_id, company, series, year, pages):
            if year == "2023" and company == "VinFast" and series == "ô tô điện":
                yield {"evidence_id": "chart", "document_id": document_id, "page": 17, "type": "chart",
                       "metadata": {"chart_label_proof": {"value": "34.855", "bbox": {"x0": 1, "y0": 2, "x1": 3, "y1": 4}}}}

    result = QueryPipeline(Retriever()).run(question, document_id="report")
    assert result["grounding_status"] == ("grounded" if supported else "unsupported")
    assert result["pages"] == ([17] if supported else [])
    assert ("34.855" in result["answer"]) == supported


@pytest.mark.parametrize("query,values,proofs", [
    ("năm 2024 bán bao nhiêu ô tô điện và bao nhiêu xe máy điện?", ("97.399", "70.977"), 2),
    ("tổng ô tô điện và xe máy điện năm 2024 là bao nhiêu xe?", ("168.376",), 2),
    ("tổng doanh số ô tô điện và xe máy điện năm 2024 tăng bao nhiêu % so với 2023?",
     ("168.376", "105.121", "60,17%"), 4),
    ("năm 2024 ô tô điện chiếm bao nhiêu phần trăm trong tổng ô tô điện và xe máy điện?",
     ("57,85%", "168.376"), 2),
    ("cộng số xe máy điện bán năm 2022, 2023 và 2024 được bao nhiêu xe?", ("201.507",), 3),
    ("liệt kê doanh số xe máy điện từng năm 2024, 2022 và 2023.", ("70.977", "60.264", "70.266"), 3),
    ("liệt kê doanh số ô tô điện từng năm 2022, 2023 và 2024, ghi rõ nếu thiếu.", ("34.855", "97.399", "thiếu"), 2),
    ("tổng doanh số ô tô điện và xe máy điện năm 2022 là bao nhiêu xe?", (), 0),
])
def test_vehicle_chart_uses_every_operand_for_multi_series_or_year_questions(query, values, proofs):
    labels = {
        "ô tô điện": {"2023": "34.855", "2024": "97.399"},
        "xe máy điện": {"2022": "60.264", "2023": "70.266", "2024": "70.977"},
    }

    class Retriever:
        def search(self, *args, **kwargs):
            pytest.fail("An explicit chart calculation should not fall back to a chart excerpt")

        def labeled_chart_values(self, document_id, company, series, year, pages):
            if raw := labels[series].get(year):
                bbox = {"x0": 1, "y0": int(year), "x1": 2, "y1": int(year) + 1}
                yield {"evidence_id": "sales", "document_id": document_id, "page": 17, "type": "chart",
                       "metadata": {"chart_label_proof": {"value": raw, "bbox": bbox}}}

    result = QueryPipeline(Retriever()).run(f"Theo biểu đồ doanh số VinFast trang 17, {query}", document_id="report")
    assert result["grounding_status"] == ("grounded" if proofs else "unsupported")
    assert len(result["evidence"]) == proofs
    assert all(value in result["answer"] for value in values)
    if "thiếu" in values:
        assert result["metadata"]["synthesis"]["status"] == "partial"
        assert "2022" in result["answer"]
    if "liệt kê doanh số xe máy" in query:
        assert [result["answer"].index(value) for value in values] == sorted(result["answer"].index(value) for value in values)


@pytest.mark.parametrize("question", [
    "Theo biểu đồ trang 17, doanh số máy bay điện VinFast năm 2024 là bao nhiêu chiếc?",
    "Theo biểu đồ trang 17, bán bao nhiêu máy bay điện năm 2024?",
])
def test_vehicle_chart_does_not_ground_an_unlisted_series(question):
    class Retriever:
        requested_pages = staticmethod(HybridRetrievalService.requested_pages)

        def search(self, *args, **kwargs):
            pytest.fail("Do not fall back to a generic excerpt of an unrelated vehicle chart")

        def vehicle_sales_chart_in_scope(self, document_id, pages):
            return document_id == "report" and pages == {17}

        def labeled_chart_values(self, *args):
            pytest.fail("Do not try to verify a label for a series the chart does not describe")

    result = QueryPipeline(Retriever()).run(question, document_id="report")
    assert result["grounding_status"] == "unsupported"
    assert result["pages"] == []


def test_annual_report_refuses_future_actual_sales_without_model_retrieval():
    from types import SimpleNamespace

    class Retriever:
        indexer = SimpleNamespace(documents={"report": {"title": "Vingroup_Annual_Report_2024_VI"}})

        def search(self, *args, **kwargs):
            pytest.fail("A future full-year actual should be rejected before retrieval")

    answer = QueryPipeline(Retriever()).run(
        "Báo cáo thường niên 2024 công bố doanh số ô tô điện VinFast thực tế cả năm 2027 là bao nhiêu?",
        document_id="report",
    )
    assert answer["grounding_status"] == "unsupported"
    assert "doanh số thực tế năm 2027" in answer["answer"]


@pytest.mark.parametrize("chart_unit, status", [
    ("(nghìn tỷ ồng)", "grounded"),
    ("(triệu USD)", "unsupported"),
])
@pytest.mark.parametrize("question, expected", [
    ("Theo biểu đồ tổng tài sản, tài sản năm 2020 và 2024 là bao nhiêu nghìn tỷ đồng? Tăng khoảng bao nhiêu lần?",
     "Năm 2024 bằng khoảng 1,98 lần năm 2020"),
    ("Theo biểu đồ tổng tài sản, năm 2024 so với năm 2020 là bao nhiêu nghìn tỷ đồng và gấp bao nhiêu lần?",
     "Năm 2024 bằng khoảng 1,98 lần năm 2020"),
    ("Theo biểu đồ tổng tài sản, năm 2020 bằng mấy lần năm 2024? Đơn vị nghìn tỷ đồng.",
     "Năm 2020 bằng khoảng 0,51 lần năm 2024"),
    ("Theo biểu đồ tổng tài sản trang 17, năm 2024 tăng bao nhiêu phần trăm so với năm 2020? "
     "Đơn vị nghìn tỷ đồng.", "Năm 2024 tăng 97,64% so với năm 2020"),
])
def test_named_asset_chart_comparison_verifies_reported_units(chart_unit, status, question, expected):
    class Retriever:
        requested_pages = staticmethod(HybridRetrievalService.requested_pages)

        def search(self, *args, **kwargs):
            pytest.fail("The named-chart proof must not switch to an unrelated chart")

        def labeled_report_chart_values(self, document_id, title, years, pages):
            assert title == "Tổng tài sản" and set(years) == {"2020", "2024"}
            yield {"document_id": document_id, "evidence_id": "assets", "page": 17, "type": "chart",
                   "content": f"Tổng tài sản\n{chart_unit}"}, {
                       "2020": {"value": "423,3", "bbox": {"x0": 1, "y0": 1, "x1": 10, "y1": 10}},
                       "2024": {"value": "836,6", "bbox": {"x0": 1, "y0": 11, "x1": 10, "y1": 20}},
                   }

    answer = QueryPipeline(Retriever()).run(question, document_id="report")
    assert answer["grounding_status"] == status
    if status == "grounded":
        assert answer["pages"] == [17]
        assert expected in answer["answer"]
    else:
        assert not answer["evidence"]


def sample_document() -> dict:
    return {
        "document_id": "annual-report",
        "title": "Annual report",
        "sections": [
            {
                "section_id": "financial-results",
                "title": "Financial results",
                "start_page": 10,
                "end_page": 12,
            }
        ],
        "pages": [
            {
                "number": 11,
                "width": 1000,
                "height": 1400,
                "elements": [
                    {
                        "element_id": "revenue-table",
                        "type": "table",
                        "page": 11,
                        "section_id": "financial-results",
                        "bbox": {"x0": 10, "y0": 20, "x1": 500, "y1": 300},
                        "content": "Revenue 2024 = 100. Revenue 2025 = 130.",
                        "related_evidence_ids": ["management-comment"],
                    },
                    {
                        "element_id": "management-comment",
                        "type": "text",
                        "page": 11,
                        "section_id": "financial-results",
                        "content": "Revenue increased because export demand recovered.",
                    },
                ],
            }
        ],
    }


def test_hybrid_retrieval_fuses_sources_and_preserves_provenance():
    indexer = HierarchicalIndexer(embedder=KeywordEmbedder())
    indexer.index(sample_document())

    result = HybridRetrievalService(indexer).search("revenue 2025", top_k=2)

    first = result.evidence[0]
    assert first["evidence_id"] == "revenue-table"
    assert {"dense", "lexical"}.issubset(first["provenance"])
    assert first["document_id"] == "annual-report"
    assert first["page"] == 11
    assert first["bbox"]["x0"] == 10
    assert first["component_scores"]["fusion"] > 0


def test_hybrid_retrieval_recovers_long_evidence_excluded_by_bm25_top_40():
    """Term coverage must contribute candidates before reranking long evidence."""
    elements = []
    for n in range(45):
        elements.extend([
            {"element_id": f"short-{n}", "type": "text", "content": "revenue 2024 profit", "page": 1},
            {"element_id": f"margin-{n}", "type": "text", "content": "margin", "page": 1},
        ])
    target_bbox = {"x0": 20, "y0": 40, "x1": 400, "y1": 600}
    elements.append({
        "element_id": "long-complete", "type": "text", "page": 7,
        "bbox": target_bbox,
        "content": "revenue 2024 profit margin " + "filler " * 200,
    })
    indexer = HierarchicalIndexer()
    indexer.index({"document_id": "coverage-report", "pages": [], "elements": elements})
    query = "revenue 2024 profit margin"
    assert all(hit["evidence_id"] != "long-complete"
               for hit in indexer.search_text(query, 40, "coverage-report"))

    result = HybridRetrievalService(indexer).search(query, document_id="coverage-report")
    target = next(item for item in result.evidence if item["evidence_id"] == "long-complete")
    assert target["bbox"] == target_bbox
    assert target["document_id"] == "coverage-report"
    assert "lexical_coverage" in target["provenance"]


def test_focused_render_evidence_expands_bbox_clamps_to_page_and_filters_target_pages():
    class DocumentOnlyIndexer:
        documents = {
            "annual-report": {
                "document_id": "annual-report",
                "pages": [
                    {"number": 53, "width": 1000, "height": 1400},
                    {"number": 54, "width": 1000, "height": 1400},
                ],
            }
        }

    retriever = HybridRetrievalService(DocumentOnlyIndexer())
    evidence = [
        {
            "evidence_id": "chart-anchor",
            "document_id": "annual-report",
            "page": 53,
            "type": "text",
            "content": "Biểu đồ tỷ trọng doanh thu theo ngành.",
            "bbox": {"x0": 10, "y0": 20, "x1": 200, "y1": 300},
        },
        {
            "evidence_id": "other-page-anchor",
            "document_id": "annual-report",
            "page": 54,
            "type": "text",
            "content": "Nội dung trang khác.",
            "bbox": {"x0": 100, "y0": 100, "x1": 300, "y1": 300},
        },
    ]

    crops = retriever.focused_render_evidence("annual-report", evidence, {53})

    assert len(crops) == 1
    crop = crops[0]
    assert crop["evidence_id"] == "chart-anchor:visual_crop"
    assert crop["page"] == 53
    assert crop["type"] == "image"
    assert crop["level"] == "region"
    assert crop["bbox"] == {"x0": 0.0, "y0": 0.0, "x1": 280.0, "y1": 692.0}
    assert crop["provenance"] == ["visual:evidence_crop", "bbox_anchor"]


def test_focused_render_evidence_expands_explicit_figure_target_through_matching_caption():
    class DocumentOnlyIndexer:
        documents = {
            "paper": {
                "document_id": "paper",
                "pages": [
                    {
                        "number": 3,
                        "width": 600,
                        "height": 800,
                        "elements": [
                            {
                                "element_id": "figure-1-caption",
                                "type": "caption",
                                "content": "Hình 1. Kiến trúc tổng quan",
                                "bbox": {"x0": 160, "y0": 150, "x1": 440, "y1": 170},
                            },
                            {
                                "element_id": "architecture-anchor",
                                "type": "text",
                                "content": "Neo4j trả kết quả về Backend API trước khi hiển thị.",
                                "bbox": {"x0": 40, "y0": 250, "x1": 560, "y1": 300},
                            },
                            {
                                "element_id": "figure-2-caption",
                                "type": "caption",
                                "content": "Hình 2. Kiến trúc và luồng xử lý của hệ thống tra cứu",
                                "bbox": {"x0": 120, "y0": 510, "x1": 480, "y1": 530},
                            },
                        ],
                    }
                ],
            }
        }

    retriever = HybridRetrievalService(DocumentOnlyIndexer())
    evidence = [
        {
            "evidence_id": "architecture-anchor",
            "document_id": "paper",
            "page": 3,
            "type": "text",
            "content": "Neo4j trả kết quả về Backend API trước khi hiển thị.",
            "bbox": {"x0": 40, "y0": 250, "x1": 560, "y1": 300},
        }
    ]

    crops = retriever.focused_render_evidence(
        "paper",
        evidence,
        {3},
        query=(
            "Trong Hình 2, sau khi Neo4j trả kết quả truy vấn, hệ thống chuyển "
            "kết quả đến đâu trước khi hiển thị cho người dùng?"
        ),
    )

    assert len(crops) == 1
    crop = crops[0]
    assert crop["bbox"] == {"x0": 10.0, "y0": 218.0, "x1": 590.0, "y1": 562.0}
    assert crop["caption"] == "Hình 2. Kiến trúc và luồng xử lý của hệ thống tra cứu"
    assert crop["provenance"] == [
        "visual:evidence_crop",
        "bbox_anchor",
        "explicit_figure_caption",
    ]


def test_focused_render_evidence_tightens_formula_crop_around_matching_label():
    class DocumentOnlyIndexer:
        documents = {
            "paper": {
                "document_id": "paper",
                "pages": [
                    {
                        "number": 7,
                        "width": 600,
                        "height": 800,
                        "elements": [
                            {
                                "element_id": "precision-label",
                                "type": "text",
                                "content": "• Precision:",
                                "bbox": {"x0": 100, "y0": 180, "x1": 180, "y1": 200},
                            },
                            {
                                "element_id": "recall-label",
                                "type": "text",
                                "content": "• Recall:",
                                "bbox": {"x0": 100, "y0": 240, "x1": 165, "y1": 260},
                            },
                            {
                                "element_id": "f1-label",
                                "type": "text",
                                "content": "• F1-score:",
                                "bbox": {"x0": 100, "y0": 300, "x1": 180, "y1": 320},
                            },
                            {
                                "element_id": "f1-number",
                                "type": "text",
                                "content": "(4)",
                                "bbox": {"x0": 300, "y0": 340, "x1": 520, "y1": 360},
                            },
                        ],
                    }
                ],
            }
        }

    retriever = HybridRetrievalService(DocumentOnlyIndexer())
    evidence = [
        {
            "evidence_id": "evaluation-section",
            "document_id": "paper",
            "page": 7,
            "type": "text",
            "content": "Precision, Recall và F1-score là các chỉ số đánh giá.",
            "bbox": {"x0": 90, "y0": 160, "x1": 530, "y1": 370},
        }
    ]

    crops = retriever.focused_render_evidence(
        "paper",
        evidence,
        {7},
        query="Công thức F1 được viết thế nào theo Precision P và Recall R?",
    )

    assert len(crops) == 1
    crop = crops[0]
    assert crop["bbox"] == {"x0": 216.0, "y0": 295.2, "x1": 538.0, "y1": 361.2}
    assert crop["content"] == "• F1-score:"
    assert crop["provenance"] == [
        "visual:evidence_crop",
        "bbox_anchor",
        "formula_label_anchor",
    ]


def test_formula_label_crop_uses_higher_render_scale_than_normal_evidence():
    formula = {"provenance": ["visual:evidence_crop", "formula_label_anchor"]}
    vector_formula = {"type": "formula", "provenance": ["visual:vector_formula_region"]}
    diagram = {"provenance": ["visual:evidence_crop", "explicit_figure_caption"]}
    normal = {"provenance": ["visual:evidence_crop", "bbox_anchor"]}

    assert api_main._evidence_render_scale(formula) == 3.0
    assert api_main._evidence_render_scale(vector_formula) == 3.0
    assert api_main._evidence_render_scale(diagram) == 1.0
    assert api_main._evidence_render_scale(normal) == 1.5


def test_knowledge_graph_query_keeps_text_retrieval_intent():
    indexer = HierarchicalIndexer(embedder=KeywordEmbedder())
    indexer.index(sample_document())
    result = HybridRetrievalService(indexer).search(
        "Dùng đồ thị để khắc phục tra cứu từ khóa có được kết quả thực nghiệm hỗ trợ không?"
    )
    assert result.metadata["visual_intent"] is False


def test_compound_question_recovers_evidence_for_second_clause():
    introduction = {"evidence_id": "intro", "page": 2, "type": "text",
                    "content": "Đồ thị hỗ trợ tra cứu từ khóa.", "score": 0.8}
    results = {"evidence_id": "results", "page": 7, "type": "text",
               "content": "Hiệu năng suy luận giảm từ 97% xuống 81% khi độ sâu tăng.", "score": 0.7}

    class ClauseRetriever:
        def search(self, query, top_k=5, document_id=None):
            hits = [results] if query.startswith("khi suy luận") else [introduction]
            return RetrievalResult(query=query, evidence=hits)

        def expand(self, evidence):
            return evidence

    answer = QueryPipeline(ClauseRetriever()).run(
        "Đồ thị hỗ trợ tra cứu từ khóa thế nào, và khi suy luận sâu hơn thì hiệu năng ra sao?"
    )
    assert 7 in answer["pages"]
    assert "results" in [item["evidence_id"] for item in answer["evidence"]]
    assert len(answer["metadata"]["retrieval"]["subqueries"]) == 2


@pytest.mark.parametrize(
    ("body", "context_path", "should_reject_early"),
    [
        ("BAO CAO MOI TRUONG - Quan ly chat thai va cac chi tieu nam 2024", [], True),
        ("", [], False),
        ("BAO CAO KET QUA HOAT DONG KINH DOANH HOP NHAT", [], False),
        ("So lieu tiep theo nam 2024 va cac chi tieu cua tap doan", [
            "Báo cáo kết quả hoạt động kinh doanh hợp nhất",
        ], False),
    ],
)
def test_named_financial_comparison_rejects_only_confirmed_wrong_page(
    tmp_path, body, context_path, should_reject_early,
):
    from types import SimpleNamespace
    import pymupdf

    path = tmp_path / "report.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        if body:
            page.insert_text((48, 72), body)
        pdf.save(path)

    class SearchReached(Exception):
        pass

    class Retriever:
        indexer = SimpleNamespace(
            documents={"report": {"document_id": "report", "source_path": str(path)}},
            elements={"table": {"document_id": "report", "evidence_id": "table", "page": 1,
                                "type": "table", "context_path": context_path}},
        )

        def search(self, *args, **kwargs):
            raise SearchReached

    pipeline = QueryPipeline(Retriever())
    question = "Doanh thu thuần năm 2024 so với năm 2023, theo báo cáo kết quả kinh doanh hợp nhất ở trang 1?"
    if not should_reject_early:
        with pytest.raises(SearchReached):
            pipeline.run(question, document_id="report")
        return
    answer = pipeline.run(question, document_id="report")
    assert answer["grounding_status"] == "unsupported"
    assert answer["pages"] == []
    assert "Trang 1 không chứa báo cáo kết quả kinh doanh hợp nhất" in answer["answer"]


@pytest.mark.parametrize("question", [
    "Doanh thu thuần năm 2024 so với năm 2023, theo báo cáo kết quả kinh doanh hợp nhất ở trang 999?",
    "Tài liệu nói gì về doanh thu ở trang 999?",
])
def test_out_of_range_page_is_rejected_before_retrieval(question):
    from types import SimpleNamespace

    class Retriever:
        indexer = SimpleNamespace(documents={"report": {"page_count": 173}}, elements={})

        def search(self, *args, **kwargs):
            pytest.fail("Out-of-range pages should not trigger retrieval")

    answer = QueryPipeline(Retriever()).run(question, document_id="report")
    assert answer["grounding_status"] == "unsupported"
    assert answer["pages"] == []
    assert "Trang 999 nằm ngoài tài liệu" in answer["answer"]
    assert "173 trang" in answer["answer"]


def test_financial_comparison_can_use_a_valid_page_alongside_an_invalid_alternative():
    from types import SimpleNamespace

    class Retriever:
        indexer = SimpleNamespace(
            documents={"report": {"page_count": 173}},
            elements={"table": {
                "document_id": "report", "evidence_id": "table", "page": 125, "type": "table",
                "context_path": ["Báo cáo kết quả hoạt động kinh doanh hợp nhất"],
                "metadata": {"unit": "tỷ đồng", "rows": [
                    ["Chỉ tiêu", "2024", "2023"], ["Doanh thu thuần", "120", "100"],
                ]},
            }},
        )

        def search(self, *args, **kwargs):
            pytest.fail("The valid table should be resolved without retrieval")

    answer = QueryPipeline(Retriever()).run(
        "Doanh thu thuần năm 2024 so với năm 2023, theo báo cáo kết quả kinh doanh hợp nhất ở trang 999 hoặc trang 125?",
        document_id="report",
    )
    assert answer["grounding_status"] == "grounded"
    assert answer["pages"] == [125]
    assert "20%" in answer["answer"]


@pytest.mark.parametrize("question", [
    "Theo bảng ở trang 101, doanh thu thuần Vingroup năm 2024 là bao nhiêu và tăng bao nhiêu phần trăm so với 2023?",
    "Doanh thu thuần Vingroup năm 2024 đạt bao nhiêu? Tăng bao nhiêu % so với năm 2023, ở trang 101?",
    "Doanh thu thuần Vingroup năm 2024 là bao nhiêu và tăng bao nhiêu % so với 2023 theo bảng ở trang 101?",
    "Doanh thu thuần Vingroup năm 2024 là bao nhiêu và tăng bao nhiêu % so với 2023, trong bảng ở trang 101?",
    "So với năm 2023, theo bảng ở trang 101, doanh thu thuần năm 2024 là bao nhiêu và tăng bao nhiêu phần trăm?",
])
def test_financial_lookup_and_growth_use_both_cells_before_retrieval(question):
    from types import SimpleNamespace

    prior_box = {"x0": 10, "y0": 20, "x1": 20, "y1": 30}
    current_box = {"x0": 30, "y0": 20, "x1": 40, "y1": 30}
    table = {"document_id": "report", "evidence_id": "revenue", "page": 101, "type": "table",
             "metadata": {"rows": [["Tiêu chí", "2023", "2024"],
                                   ["Doanh thu thuần (tỷ đồng) *", "151.938", "186.942"]],
                          "cell_bboxes": [[None, None, None], [None, prior_box, current_box]]}}

    class Retriever:
        indexer = SimpleNamespace(documents={"report": {"page_count": 173}}, elements={"revenue": table})

        def search(self, *args, **kwargs):
            pytest.fail("The indexed comparison should be answered before model retrieval")

    result = QueryPipeline(Retriever()).run(question, document_id="report")

    assert result["grounding_status"] == "grounded"
    assert result["pages"] == [101]
    assert all(part in result["answer"] for part in ("186.942 tỷ đồng", "151.938 tỷ đồng", "35.004 tỷ đồng", "23,04%"))
    refs = result["metadata"]["synthesis"]["claims"][0]["source_refs"]
    assert [ref["bbox"] for ref in refs] == [current_box, prior_box]


@pytest.mark.parametrize("question, expected", [
    ("Theo Bảng 3 trang 7, nhóm 2-hop đạt F1 bao nhiêu và mất trung bình bao nhiêu mili giây?", "155"),
    ("Trong Bảng 3 trang 7, F1 của nhóm 1-hop cao hơn nhóm 3-hop bao nhiêu điểm phần trăm?", "16 điểm phần trăm"),
    ("Theo Bảng 3, chênh lệch F1 giữa nhóm 3-hop và 2-hop là bao nhiêu điểm phần trăm?", "10 điểm phần trăm"),
    ("Theo Bảng 3 trang 7, thời gian phản hồi của 2-hop và 3-hop là bao nhiêu?", "155.*190"),
    ("Theo Bảng 3 trang 7, nhóm 4-hop đạt F1 và thời gian phản hồi trung bình bao nhiêu?", None),
    ("Theo Bảng 2 trang 7, nhóm 3-hop có F1 bao nhiêu?", None),
    ("Theo Bảng 3 trang 7, F1 của nhóm suy luận 3 bước thấp hơn nhóm suy luận 1 bước bao nhiêu điểm phần trăm?", "16 điểm phần trăm"),
    ("Theo Bảng 3 trang 7, F1 và số token trung bình của các nhóm 2-hop và 3-hop là bao nhiêu?", None),
    ("Theo Bảng 3 trang 7, phương pháp tìm kiếm từ khóa có F1 bao nhiêu?", None),
])
def test_numbered_hop_table_selects_only_the_requested_rows(question, expected):
    index = HierarchicalIndexer()
    rows = [["Loại câu hỏi", "Số câu", "F1-score (%)", "Thời gian TB (ms)"],
            ["1-hop (trực tiếp)", "20", "97", "120"],
            ["2-hop (suy luận 2 bước)", "20", "91", "155"],
            ["3-hop (suy luận 3 bước)", "10", "81", "190"]]
    index.index({"document_id": "paper", "elements": [
        {"element_id": "hops", "page": 7, "type": "table", "caption": "Bảng 3. Hiệu năng",
         "content": "\n".join(" | ".join(row) for row in rows), "metadata": {"rows": rows}},
    ]})
    result = QueryPipeline(HybridRetrievalService(index)).run(question, document_id="paper")
    if expected:
        assert result["grounding_status"] == "grounded"
        assert result["pages"] == [7]
        import re
        assert re.search(expected, result["answer"])
        if expected == "155.*190":
            assert "1-hop" not in result["answer"]
    else:
        assert result["grounding_status"] == "unsupported"
        assert result["pages"] == []


def test_financial_lookup_respects_company_and_empty_page_scope():
    index = HierarchicalIndexer()
    table = {"element_id": "report-table", "page": 11, "type": "table",
             "content": "Tổng doanh thu năm 2024: 62.849 tỷ VNĐ. Năm 2023: 52.618 tỷ VNĐ.",
             "metadata": {"rows": [["Chỉ tiêu", "2023", "2024"], ["Tổng doanh thu", "52.618", "62.849"]],
                          "unit": "tỷ VNĐ"}}
    index.index({"document_id": "report", "title": "FPT 2024", "page_count": 20, "elements": [table],
                 "pages": [{"number": 1, "raw_text": "Báo cáo thường niên năm 2024"}]})
    pipeline = QueryPipeline(HybridRetrievalService(index))
    verified = pipeline.run(
        "Theo bảng trang 11, tổng doanh thu FPT năm 2024 so với năm 2023 là bao nhiêu?",
        document_id="report",
    )
    assert verified["grounding_status"] == "grounded"
    for question in (
        "Theo bảng ở trang 11, tổng doanh thu Vinamilk năm 2024 là bao nhiêu và tăng bao nhiêu % so với 2023?",
        "Doanh thu của Vingroup năm 2024 là bao nhiêu?",
        "Theo số liệu ở trang 1, doanh thu năm 2024 là bao nhiêu?",
    ):
        result = pipeline.run(question, document_id="report")
        assert result["grounding_status"] == "unsupported"
        assert result["pages"] == []


@pytest.mark.parametrize("question", [
    "doanh thu của vinfast 2024 như thế nào, so sánh với 2023",
    "Doanh thu thuần riêng của VinFast năm 2024 là bao nhiêu và tăng bao nhiêu phần trăm so với năm 2023?",
    "Năm 2024, doanh thu thuần của VinFast là bao nhiêu, so với năm 2023?",
    "Theo bảng trang 101, doanh thu thuần riêng của VinFast năm 2024 tăng bao nhiêu % so với năm 2023?",
    "Doanh thu thuần của Vingroup năm 2024 và doanh thu thuần riêng của VinFast năm 2023 là bao nhiêu?",
])
def test_named_financial_issuer_is_checked_before_search_regardless_of_wording(question):
    from types import SimpleNamespace

    class Retriever:
        indexer = SimpleNamespace(documents={"report": {"title": "Vingroup_Annual_Report_2024_VI", "page_count": 173}})

        def search(self, *args, **kwargs):
            pytest.fail("The selected issuer and the requested issuer must be checked before lookup")

    result = QueryPipeline(Retriever()).run(question, document_id="report")
    assert result["grounding_status"] == "unsupported"
    assert result["pages"] == []
    assert not result["evidence"]
    assert "vinfast" in result["answer"].casefold()


def test_consolidated_question_without_a_page_uses_the_indexed_statement_before_search():
    from types import SimpleNamespace

    class Retriever:
        indexer = SimpleNamespace(
            documents={"report": {"title": "Vingroup_Annual_Report_2024_VI", "page_count": 173}},
            elements={"statement": {
                "document_id": "report", "evidence_id": "statement", "type": "table", "page": 125,
                "context_path": ["Báo cáo kết quả hoạt động kinh doanh hợp nhất"],
                "metadata": {"rows": [["Chỉ tiêu", "2024", "2023"],
                                      ["Doanh thu thuần về bán hàng và cung cấp dịch vụ",
                                       "189.068.040", "161.427.568"]], "unit": "triệu VND"},
            }},
        )

        def search(self, question, *args, **kwargs):
            if "trang 101" in question:
                return RetrievalResult(evidence=[{
                    "document_id": "report", "evidence_id": "esg", "type": "table", "page": 101,
                    "context_path": ["Hệ sinh thái Vingroup"],
                    "metadata": {"rows": [["Chỉ tiêu", "2024", "2023"],
                                          ["Doanh thu thuần", "186.942", "151.938"]], "unit": "tỷ VND"},
                }])
            pytest.fail("The exact indexed statement already supplies both operands")

        def expand(self, evidence):
            return evidence

    pipeline = QueryPipeline(Retriever())
    result = pipeline.run(
        "Doanh thu thuần hợp nhất của Tập đoàn Vingroup 2024 như thế nào, so sánh với 2023?",
        document_id="report",
    )
    assert result["grounding_status"] == "grounded"
    assert result["pages"] == [125]
    assert "17,12%" in result["answer"]
    wrong_page = pipeline.run(
        "Theo bảng trang 101, doanh thu thuần hợp nhất Vingroup năm 2024 tăng bao nhiêu % so với năm 2023?",
        document_id="report",
    )
    assert wrong_page["grounding_status"] == "unsupported"
    assert wrong_page["pages"] == []


@pytest.mark.parametrize("missing_left_value", [False, True])
def test_generic_pdf_title_recovers_only_native_financial_cells_from_the_correct_panel(tmp_path, missing_left_value):
    import pymupdf
    from app.ingestion.pipeline import DocumentIngestionPipeline

    source = tmp_path / "bao-cao-2024.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1100, height=500)
        for x, y, text in [
            (25, 30, "Annual report Alpha 2024"),
            (25, 80, "Bao cao tai chinh hop nhat"),
            (300, 125, "31/12/2024"), (430, 125, "31/12/2023"),
            (300, 143, "million VND"), (430, 143, "million VND"),
            (25, 205, "Doanh thu"), (300, 205, "52.576.991"), (430, 205, "51.465.324"),
            (560, 125, "31/12/2024"), (690, 125, "31/12/2023"),
            (560, 143, "million VND"), (690, 143, "million VND"),
            (545, 205, "Chi phi"), (560, 205, "40.000.000"), (690, 205, "39.000.000"),
            (25, 260, "Other companies include Beta."),
        ]:
            if not (missing_left_value and text == "51.465.324"):
                page.insert_text((x, y), text)
        pdf.save(source)
    report = DocumentIngestionPipeline().ingest(source)
    index = HierarchicalIndexer()
    index.index(report)
    pipeline = QueryPipeline(HybridRetrievalService(index))
    query = "Theo bảng trang 1, doanh thu Alpha năm 2024 là bao nhiêu và tăng bao nhiêu phần trăm so với 2023?"
    result = pipeline.run(query, document_id=report["document_id"])
    if missing_left_value:
        assert result["grounding_status"] == "unsupported"
        assert result["pages"] == []
        return
    assert result["grounding_status"] == "grounded"
    assert result["pages"] == [1]
    assert all(term in result["answer"] for term in ("52.576.991", "51.465.324", "2,16%"))
    refs = result["metadata"]["synthesis"]["claims"][0]["source_refs"]
    assert [ref["header"] for ref in refs] == ["2024", "2023"]
    assert refs[0]["bbox"]["x0"] < refs[1]["bbox"]["x0"] < 545
    wrong_company = pipeline.run(query.replace("Alpha", "Beta"), document_id=report["document_id"])
    assert wrong_company["grounding_status"] == "unsupported"
    assert wrong_company["pages"] == []


@pytest.mark.parametrize("missing_plan", [False, True])
def test_independent_delivery_and_production_facts_keep_separate_sources(missing_plan):
    def text(eid, page, y, content, x=60):
        return {"element_id": eid, "type": "text", "page": page, "content": content,
                "bbox": {"x0": x, "y0": y, "x1": x + 200, "y1": y + 11}}

    delivery = [
        text("market", 4, 80, "Tại Việt Nam,"),
        text("deliveries", 4, 93, "Alpha ghi nhận gần 88 nghìn xe ô tô"),
        text("period", 4, 106, "được bàn giao trong năm 2024."),
        text("wrong-columns", 4, 93, "Alpha dự kiến giao 100 nghìn ô tô tại Việt Nam năm 2024.", 330),
    ]
    plans = [
        text("factory", 8, 140, "Các nhà máy lắp ráp tại Indonesia và Ấn Độ"),
        text("plan-year", 8, 153, "sẽ bắt đầu đi vào sản xuất từ năm 2025."),
    ]
    unrelated = [
        text("wrong-year", 9, 80, "Các nhà máy lắp ráp tại Pháp và Đức bắt đầu sản xuất năm 2024."),
        text("cancelled-plan", 9, 110, "Các nhà máy lắp ráp tại Nhật Bản và Hàn Quốc sẽ không bắt đầu sản xuất năm 2025."),
    ]
    index = HierarchicalIndexer()
    index.index({"document_id": "report", "elements": delivery + ([] if missing_plan else plans) + unrelated})
    answer = QueryPipeline(HybridRetrievalService(index)).run(
        "Năm 2024 Alpha giao gần bao nhiêu ô tô tại Việt Nam, và theo kế hoạch 2025 "
        "hai quốc gia nào dự kiến bắt đầu sản xuất tại nhà máy lắp ráp?",
        document_id="report", top_k=1,
    )
    assert answer["grounding_status"] == "grounded"
    assert "gần 88.000" in answer["answer"] and "100 nghìn" not in answer["answer"]
    proof = answer["metadata"]["synthesis"]
    assert proof["status"] == ("partial" if missing_plan else "supported")
    assert answer["pages"] == ([4] if missing_plan else [4, 8])
    assert [claim["status"] for claim in proof["claims"]] == ["supported", "unsupported" if missing_plan else "supported"]
    assert proof["claims"][0]["source_refs"][0]["bbox"] == {"x0": 60, "y0": 80, "x1": 260, "y1": 117}
    if missing_plan:
        assert "chưa đủ bằng chứng" in answer["answer"]
    else:
        assert "Indonesia và Ấn Độ" in answer["answer"]
        assert proof["claims"][1]["source_refs"][0]["page"] == 8
    assert "Pháp" not in answer["answer"] and "Đức" not in answer["answer"]


def test_chart_and_emissions_question_keeps_verified_text_when_chart_label_is_missing():
    index = HierarchicalIndexer()
    index.index({"document_id": "report", "elements": [
        {"element_id": "emissions", "type": "text", "page": 9,
         "content": "Với số xe bàn giao năm 2024, lượng CO2 giảm trong quá trình sử dụng "
                    "có thể đạt đến 5,9 triệu tấn."},
        {"element_id": "different-year", "type": "text", "page": 10,
         "content": "Năm 2023, lượng CO2 giảm trong quá trình sử dụng có thể đạt đến 9 triệu tấn."},
    ]})
    result = QueryPipeline(HybridRetrievalService(index)).run(
        "Năm 2024 Alpha bán bao nhiêu ô tô điện, và báo cáo ước tính lượng CO₂ tránh phát thải "
        "trong quá trình sử dụng là bao nhiêu?",
        document_id="report",
    )
    assert result["pages"] == [9]
    assert result["metadata"]["synthesis"]["status"] == "partial"
    assert result["metadata"]["answer_evidence_ids"] == ["emissions"]
    assert "5,9 triệu tấn" in result["answer"] and "vế 1" in result["answer"]


def test_compound_year_lookup_retrieves_and_cites_each_requested_cell():
    def table(eid, page, metric, year, value):
        return {"evidence_id": eid, "document_id": "report", "page": page,
                "type": "table", "content": f"{metric} {year}: {value}", "score": .8,
                "metadata": {"rows": [["Chỉ tiêu", year], [metric, value]], "unit": "tỷ VNĐ"}}

    revenue = table("revenue", 11, "Doanh thu", "2023", "100")
    profit = table("profit", 35, "Lợi nhuận", "2024", "25")

    class ClauseRetriever:
        def search(self, query, top_k=5, document_id=None):
            return RetrievalResult(query=query, evidence=[profit] if query.casefold().startswith("lợi nhuận") else [revenue])

        def expand(self, evidence):
            return evidence

    answer = QueryPipeline(ClauseRetriever()).run(
        "Doanh thu năm 2023 là bao nhiêu và lợi nhuận năm 2024 là bao nhiêu?",
        document_id="report",
    )
    assert answer["grounding_status"] == "grounded"
    assert answer["pages"] == [11, 35]
    assert "100" in answer["answer"] and "25" in answer["answer"]
    assert answer["metadata"]["answer_evidence_ids"] == ["revenue", "profit"]


def test_hybrid_retrieval_keeps_deep_table_candidate_eligible_for_reranking():
    class DeepTableIndexer:
        def __init__(self):
            self.lexical_hits = [
                {
                    "id": f"distractor-{index}",
                    "evidence_id": f"distractor-{index}",
                    "document_id": "annual-report",
                    "page": 30 + index,
                    "type": "text",
                    "content": "Doanh thu tổng quan.",
                    "score": 1.0 - index * 0.01,
                }
                for index in range(23)
            ]
            self.lexical_hits.append(
                {
                    "id": "revenue-table",
                    "evidence_id": "revenue-table",
                    "document_id": "annual-report",
                    "page": 11,
                    "type": "table",
                    "content": "Doanh thu 2023 100; doanh thu 2024 130.",
                    "metadata": {
                        "rows": [
                            ["Chỉ tiêu", "2023", "2024"],
                            ["Doanh thu", "100", "130"],
                        ]
                    },
                    "score": 0.70,
                }
            )

        def search_text(self, query, top_k, document_id=None):
            return self.lexical_hits[:top_k]

        def search_vector(self, query, top_k, document_id=None):
            return []

    result = HybridRetrievalService(DeepTableIndexer()).search(
        "Dựa vào bảng, doanh thu năm 2024 tăng bao nhiêu so với 2023?",
        top_k=5,
        document_id="annual-report",
    )

    assert any(item["evidence_id"] == "revenue-table" for item in result.evidence)


def test_explicit_page_anchor_prioritizes_evidence_from_requested_page():
    document = {
        "document_id": "slides",
        "pages": [
            {
                "number": 11,
                "elements": [
                    {
                        "element_id": "generic-pairing",
                        "type": "text",
                        "page": 11,
                        "content": "Pair programming pair programming with An and Binh.",
                    }
                ],
            },
            {
                "number": 18,
                "elements": [
                    {
                        "element_id": "page-18-dialogue",
                        "type": "table",
                        "page": 18,
                        "content": "An says he does not want pair programming with Binh.",
                    }
                ],
            },
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)

    result = HybridRetrievalService(indexer).search(
        "Ở trang 18, An có đồng ý pair programming với Bình không?",
        top_k=1,
        document_id="slides",
    )

    assert result.evidence[0]["evidence_id"] == "page-18-dialogue"
    assert result.evidence[0]["component_scores"]["page_anchor"] == 1.0
    assert result.metadata["requested_pages"] == [18]


def test_query_pipeline_keeps_requested_page_context_for_multimodal_reasoning():
    document = {
        "document_id": "slides",
        "pages": [
            {
                "number": 11,
                "elements": [
                    {
                        "element_id": "other-page",
                        "type": "table",
                        "page": 11,
                        "content": "Another pairing discussion.",
                    }
                ],
            },
            {
                "number": 18,
                "elements": [
                    {
                        "element_id": "target-page",
                        "type": "table",
                        "page": 18,
                        "content": "An refuses pair programming with Binh.",
                    }
                ],
            },
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)

    class TrackingReasoner:
        enabled = True

        def __init__(self):
            self.pages = []
            self.types = []

        def generate(self, question, evidence):
            self.pages = [item["page"] for item in evidence]
            self.types = [item["type"] for item in evidence]
            return {
                "answer": "No",
                "grounding_status": "grounded",
                "reasoning_type": "multimodal",
                "pages": sorted(set(self.pages)),
                "evidence": evidence,
                "metadata": {"generator": "test-vlm"},
            }

    reasoner = TrackingReasoner()
    result = QueryPipeline(
        HybridRetrievalService(indexer), multimodal_reasoner=reasoner
    ).run(
        "Ở trang 18, An có đồng ý pair programming với Bình không?",
        document_id="slides",
        top_k=3,
    )

    assert result["answer"] == "No"
    assert set(reasoner.pages) == {18}
    assert reasoner.types[0] == "page_image"


def test_query_pipeline_skips_vlm_when_text_strongly_supports_nonvisual_question():
    document = {
        "document_id": "slides",
        "pages": [
            {
                "number": 22,
                "width": 800,
                "height": 600,
                "elements": [
                    {
                        "element_id": "answer-text",
                        "type": "text",
                        "page": 22,
                        "content": "Sáng nay 5 sự việc xảy ra cùng lúc.",
                    },
                    {
                        "element_id": "decorative-figure",
                        "type": "figure",
                        "page": 22,
                        "bbox": {"x0": 0, "y0": 0, "x1": 100, "y1": 100},
                        "content": "",
                    },
                ],
            }
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)

    class ExplodingReasoner:
        enabled = True

        def generate(self, question, evidence):
            raise AssertionError("VLM should not be used for strongly supported text answer")

    result = QueryPipeline(
        HybridRetrievalService(indexer), multimodal_reasoner=ExplodingReasoner()
    ).run(
        "Ở tình huống trang 22, có bao nhiêu sự việc xảy ra cùng lúc?",
        document_id="slides",
        top_k=4,
    )

    assert result["metadata"]["generator"] == "offline-template"
    assert "5 sự việc xảy ra cùng lúc" in result["answer"]
    assert result["metadata"]["multimodal_text_support"] >= 0.65


def test_query_pipeline_skips_vlm_when_structured_table_can_select_requested_year_cells():
    document = {
        "document_id": "annual-report-table",
        "pages": [
            {
                "number": 56,
                "width": 1000,
                "height": 1400,
                "elements": [
                    {
                        "element_id": "revenue-table",
                        "type": "table",
                        "page": 56,
                        "caption": "Bảng kết quả kinh doanh",
                        "content": "Tổng doanh thu | 2023 | 2024\nTổng doanh thu | 52.618 | 62.849",
                        "metadata": {
                            "unit": "tỷ VNĐ",
                            "rows": [
                                ["Chỉ tiêu", "2023", "2024"],
                                ["Tổng doanh thu", "52.618", "62.849"],
                            ],
                        },
                    }
                ],
            }
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)

    class ExplodingReasoner:
        enabled = True

        def __init__(self):
            self.called = False

        def generate(self, question, evidence):
            self.called = True
            raise AssertionError("VLM should not replace deterministic structured-table selection")

    reasoner = ExplodingReasoner()
    result = QueryPipeline(
        HybridRetrievalService(indexer), multimodal_reasoner=reasoner
    ).run(
        "Trong bảng, tổng doanh thu năm 2023 và 2024 là bao nhiêu?",
        document_id="annual-report-table",
        top_k=4,
    )

    assert result["metadata"]["generator"] == "offline-template"
    assert "2023: 52.618 tỷ VNĐ" in result["answer"]
    assert "2024: 62.849 tỷ VNĐ" in result["answer"]
    assert len(result["metadata"]["selected_cells"]) == 2
    assert reasoner.called is False


def test_query_pipeline_recalls_matrix_by_detached_headers_and_field():
    box = {'x0': 100, 'y0': 120, 'x1': 150, 'y1': 132}
    document = {
        'document_id': 'matrix-document',
        'pages': [
            {'number': 1, 'width': 600, 'height': 800, 'elements': [
                {'element_id': 'distractor', 'type': 'text', 'page': 1,
                 'content': 'Delivery date of Device 1 and Device 2 is discussed separately.'},
            ]},
            {'number': 2, 'width': 600, 'height': 800, 'elements': [
                {'element_id': 'matrix', 'type': 'table', 'page': 2,
                 'content': 'Delivery date | January 2024 | February 2025\nDrive | FWD | AWD',
                 'metadata': {'column_headers': ['', 'Device 1', 'Device 2'],
                              'matrix_column_headers': True,
                              'rows': [['Delivery date', 'January 2024', 'February 2025'],
                                       ['Drive', 'FWD', 'AWD']],
                              'cell_bboxes': [[None, box, box], [None, box, box]]}},
            ]},
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)
    retriever = HybridRetrievalService(indexer)
    query = 'What is the delivery date of Device 1 and Device 2?'
    retrieval = retriever.search(query, top_k=1, document_id='matrix-document')
    assert retrieval.evidence[0]['type'] == 'table'
    assert 'matrix_cell' in retrieval.metadata['sources']
    result = QueryPipeline(retriever).run(query, document_id='matrix-document', top_k=1)
    assert result['grounding_status'] == 'grounded'
    assert 'January 2024' in result['answer'] and 'February 2025' in result['answer']
    assert [(cell['row_index'], cell['column_index'])
            for cell in result['metadata']['selected_cells']] == [(0, 1), (0, 2)]


@pytest.mark.parametrize(('question', 'second_value', 'expected'), [
    ('Thiết bị B có phạm vi di chuyển tối đa lớn hơn Thiết bị A bao nhiêu km?', '602', '387 km'),
    ('Thiết bị A có phạm vi di chuyển tối đa nhỏ hơn Thiết bị B bao nhiêu km?', '602', '387 km'),
    ('Thiết bị B có phạm vi di chuyển tối đa lớn hơn Thiết bị A bao nhiêu km?', '590 – 602', None),
    ('Thiết bị B có phạm vi di chuyển tối đa lớn hơn Thiết bị A bao nhiêu kg?', '602', None),
    ('Thiết bị B có phạm vi di chuyển tối đa lớn hơn Thiết bị C bao nhiêu km?', '602', None),
    ('Thiết bị B đi xa hơn Thiết bị A bao nhiêu km trong một lần sạc?', '602', '387 km'),
    ('Phạm vi di chuyển tối đa của Thiết bị B cao hơn Thiết bị A bao nhiêu phần trăm?', '602', '180%'),
    ('Phạm vi di chuyển tối đa của Thiết bị A bằng bao nhiêu phần trăm phạm vi của Thiết bị B?', '602', '35,71%'),
    ('Tính khoảng chênh lệch quãng đường mỗi lần sạc giữa Thiết bị B và Thiết bị A, lấy giá trị nhỏ nhất và lớn nhất.',
     '590 – 602', '375–387 km'),
    ('Thiết bị B đi xa hơn Thiết bị A bao nhiêu km và chênh nhau bao nhiêu tiền?', '602', 'thiếu dữ liệu giá'),
])
def test_query_pipeline_matrix_difference_uses_exact_cited_operands(question, second_value, expected):
    left = {'x0': 100, 'y0': 120, 'x1': 150, 'y1': 132}
    right = {**left, 'x0': 150, 'x1': 200}
    table = {
        'element_id': 'matrix', 'type': 'table', 'page': 2,
        'content': f'Khả năng di chuyển tối đa / lần sạc (km) | 215 | {second_value}',
        'metadata': {
            'column_headers': ['', 'Thiết bị A', 'Thiết bị B'],
            'matrix_column_headers': True,
            'rows': [['Khả năng di chuyển tối đa / lần sạc (km)', '215', second_value],
                     ['Hệ dẫn động', 'RWD', 'AWD']],
            'cell_bboxes': [[None, left, right], [None, left, right]],
        },
    }
    indexer = HierarchicalIndexer()
    indexer.index({'document_id': 'matrix-doc', 'pages': [
        {'number': 2, 'width': 600, 'height': 800, 'elements': [table]},
    ]})
    class ExactMatrixRetriever(HybridRetrievalService):
        def search(self, *args, **kwargs):
            pytest.fail("A known matrix comparison must be decided before model retrieval")

    result = QueryPipeline(ExactMatrixRetriever(indexer)).run(question, document_id='matrix-doc')
    if expected is None:
        assert result['grounding_status'] == 'unsupported'
        assert result['metadata']['answer_evidence_ids'] == []
        return
    assert result['grounding_status'] == 'grounded'
    assert expected in result['answer'] and '602' in result['answer'] and '215' in result['answer']
    assert result['pages'] == [2]
    assert result['metadata']['answer_evidence_ids'] == ['matrix']
    cells = result['metadata']['selected_cells']
    assert [(cell['row_index'], cell['column_index'], cell['value'], cell['bbox'])
            for cell in cells] == [(0, 1, '215', left), (0, 2, second_value, right)]


def test_matrix_lookup_preserves_known_vehicle_and_names_the_missing_model():
    box = {"x0": 10, "y0": 20, "x1": 30, "y1": 40}
    indexer = HierarchicalIndexer()
    indexer.index({"document_id": "report", "elements": [
        {"element_id": "spec", "type": "table", "page": 54, "metadata": {
            "column_headers": ["", "VF 5", "VF 9"], "matrix_column_headers": True,
            "rows": [["Khả năng di chuyển tối đa / lần sạc (km)", "326,4", "602"],
                     ["Hệ dẫn động", "FWD", "AWD"]],
            "cell_bboxes": [[None, box, box], [None, box, box]],
        }},
    ]})
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Theo bảng trang 54, khả năng di chuyển tối đa mỗi lần sạc của VF 5 và VF10 là bao nhiêu? "
        "Ghi rõ nếu mẫu nào thiếu dữ liệu.", document_id="report",
    )
    assert result["grounding_status"] == "grounded"
    assert "326,4 km" in result["answer"] and "VF 10" in result["answer"] and "thiếu" in result["answer"]
    assert result["metadata"]["synthesis"]["status"] == "partial"
    assert [cell["entity"] for cell in result["metadata"]["selected_cells"]] == ["VF 5"]


def test_matrix_comparison_preserves_explicit_page_scope_and_refuses_conflicting_grids():
    indexer = HierarchicalIndexer()
    box = {"x0": 10, "y0": 20, "x1": 30, "y1": 40}
    tables = [
        {"element_id": f"specs-{page}", "page": page, "type": "table",
         "metadata": {"column_headers": ["", "VF 3", "VF 9"], "matrix_column_headers": True,
                      "rows": [["Khả năng di chuyển tối đa / lần sạc (km)", "215", value],
                               ["Hệ dẫn động", "RWD", "AWD"]],
                      "cell_bboxes": [[None, box, box], [None, box, box]]}}
        for page, value in [(54, "602"), (55, "410")]
    ]
    indexer.index({"document_id": "report", "page_count": 55, "elements": tables})
    pipe = QueryPipeline(HybridRetrievalService(indexer))
    question = "VF 9 có phạm vi di chuyển tối đa lớn hơn VF 3 bao nhiêu km"
    assert pipe.run(question + "?", document_id="report")["grounding_status"] == "unsupported"
    scoped = pipe.run(question + " ở trang 54?", document_id="report")
    assert scoped["grounding_status"] == "grounded"
    assert scoped["pages"] == [54]
    assert "387 km" in scoped["answer"]
    compact = pipe.run(
        "VF9 có phạm vi di chuyển tối đa lớn hơn VF3 bao nhiêu mét theo bảng trang 54?",
        document_id="report",
    )
    assert compact["pages"] == [54]
    assert "387.000 m" in compact["answer"]
    wrong_page = pipe.run(question + " ở trang 1?", document_id="report")
    assert wrong_page["grounding_status"] == "unsupported"
    assert wrong_page["pages"] == []


@pytest.mark.parametrize('has_matching_note', [True, False])
def test_query_pipeline_answers_only_the_footnote_linked_to_the_requested_table_field(has_matching_note):
    table_box = {'x0': 30, 'y0': 80, 'x1': 290, 'y1': 155}
    note_box = {'x0': 30, 'y0': 165, 'x1': 235, 'y1': 200}
    note = '** Chuẩn thử nghiệm là NEDC hoặc WLTP.\nQuãng đường thực tế phụ thuộc tốc độ, nhiệt độ và địa hình.'
    blocks = [
        {'element_id': 'table', 'type': 'table', 'page': 2, 'bbox': table_box,
         'content': 'Khả năng di chuyển tối đa / lần sạc (km)** | 215 | 602',
         'metadata': {'rows': [['Khả năng di chuyển tối đa / lần sạc (km)**', '215', '602']]}},
        {'element_id': 'note', 'type': 'text', 'page': 2, 'bbox': note_box,
         'content': '* Danh sách các mẫu xe.\n' + (note if has_matching_note else '*** Một quy ước khác.')},
        {'element_id': 'parallel-note', 'type': 'text', 'page': 2,
         'bbox': {**note_box, 'x0': 320, 'x1': 500}, 'content': '** Chuẩn khác cho một bảng bên cạnh.'},
        {'element_id': 'above-table-note', 'type': 'text', 'page': 2,
         'bbox': {**note_box, 'y0': 30, 'y1': 50}, 'content': '** Chú thích của bảng trước.'},
    ]
    indexer = HierarchicalIndexer()
    indexer.index({'document_id': 'report', 'pages': [
        {'number': 2, 'width': 600, 'height': 800, 'elements': blocks},
        {'number': 3, 'width': 600, 'height': 800, 'elements': [
            {'element_id': 'different-page', 'type': 'text', 'page': 3, 'bbox': note_box, 'content': note},
        ]},
    ]})
    question = ('Chú thích bảng phạm vi di chuyển tối đa sử dụng chuẩn thử nghiệm nào '
                'và vì sao phạm vi thực tế có thể thấp hơn?')
    result = QueryPipeline(HybridRetrievalService(indexer)).run(question, document_id='report', top_k=1)
    if not has_matching_note:
        assert result['grounding_status'] == 'unsupported'
        assert result['metadata']['answer_evidence_ids'] == []
        return
    assert result['grounding_status'] == 'grounded'
    assert 'NEDC hoặc WLTP' in result['answer'] and 'nhiệt độ và địa hình' in result['answer']
    assert 'Danh sách các mẫu xe' not in result['answer']
    assert result['pages'] == [2]
    assert result['metadata']['answer_evidence_ids'] == ['note']
    assert next(item for item in result['evidence'] if item['evidence_id'] == 'note')['bbox'] == note_box


def test_query_pipeline_skips_vlm_when_structured_table_can_select_metric_row():
    document = {
        "document_id": "paper-table",
        "pages": [
            {
                "number": 7,
                "width": 1000,
                "height": 1400,
                "elements": [
                    {
                        "element_id": "depth-table",
                        "type": "table",
                        "page": 7,
                        "caption": "Bảng 3. Thực nghiệm theo độ sâu suy luận",
                        "content": "1-hop | 93 | 110\n2-hop | 87 | 150\n3-hop | 81 | 190",
                        "metadata": {
                            "rows": [
                                ["Loại câu hỏi", "F1-score (%)", "Thời gian TB (ms)"],
                                ["1-hop", "93", "110"],
                                ["2-hop", "87", "150"],
                                ["3-hop", "81", "190"],
                            ],
                        },
                    }
                ],
            }
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)

    class ExplodingReasoner:
        enabled = True

        def __init__(self):
            self.called = False

        def generate(self, question, evidence):
            self.called = True
            raise AssertionError("VLM should not replace deterministic structured-table selection")

    reasoner = ExplodingReasoner()
    result = QueryPipeline(
        HybridRetrievalService(indexer), multimodal_reasoner=reasoner
    ).run(
        "Ở Bảng 3, câu hỏi 3-hop có F1-score và thời gian là bao nhiêu?",
        document_id="paper-table",
        top_k=4,
    )

    assert result["metadata"]["generator"] == "offline-template"
    assert "F1-score (%): 81" in result["answer"]
    assert "Thời gian TB (ms): 190" in result["answer"]
    assert len(result["metadata"]["selected_cells"]) == 2
    assert reasoner.called is False


def test_query_pipeline_calculates_percentage_point_difference_from_structured_table():
    document = {
        "document_id": "kg-paper",
        "pages": [
            {
                "number": 7,
                "width": 1000,
                "height": 1400,
                "elements": [
                    {
                        "element_id": "table-2",
                        "type": "table",
                        "page": 7,
                        "caption": "Bảng 2. Kết quả so sánh giữa hai phương pháp",
                        "content": (
                            "Phương pháp | Precision (%) | Recall (%) | F1-score (%) | Thời gian phản hồi TB (ms)\n"
                            "Tìm kiếm từ khóa (baseline) | 64 | 51 | 57 | Không ổn định (phụ thuộc người dùng)\n"
                            "Truy xuất dựa trên KG | 94 | 90 | 92 | 150"
                        ),
                        "metadata": {
                            "rows": [
                                ["Phương pháp", "Precision (%)", "Recall (%)", "F1-score (%)", "Thời gian phản hồi TB (ms)"],
                                ["Tìm kiếm từ khóa (baseline)", "64", "51", "57", "Không ổn định (phụ thuộc người dùng)"],
                                ["Truy xuất dựa trên KG", "94", "90", "92", "150"],
                            ],
                        },
                    },
                    {
                        "element_id": "unrelated",
                        "type": "text",
                        "page": 7,
                        "content": "Một phép đo khác trong bài báo đạt độ chính xác khoảng 88%.",
                    },
                ],
            }
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)

    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Bảng 2 cho thấy F1 của truy xuất dựa trên KG cao hơn tìm kiếm từ khóa bao nhiêu điểm phần trăm?",
        document_id="kg-paper",
        top_k=4,
    )

    assert result["answer"] == "92% so với 57%, cao hơn 35 điểm phần trăm."
    assert result["metadata"]["answer_evidence_ids"] == ["table-2"]
    assert [(cell["label"], cell["value"]) for cell in result["metadata"]["selected_cells"]] == [
        ("Truy xuất dựa trên KG", "92"),
        ("Tìm kiếm từ khóa (baseline)", "57"),
    ]
    assert result["metadata"]["calculation"]["result"] == "35"
    assert "88%" not in result["answer"]


def test_sufficiency_accepts_year_column_operands_for_relative_growth():
    assessment = assess_evidence_sufficiency(
        (
            "Dựa vào bảng tài chính giai đoạn 2020–2024, doanh thu FPT năm 2024 "
            "tăng bao nhiêu tỷ VNĐ và bao nhiêu phần trăm so với 2023?"
        ),
        [
            {
                "evidence_id": "financial-table",
                "type": "table",
                "content": "Chỉ tiêu | 2023 | 2024\nTổng doanh thu | 52.618 | 62.849",
                "metadata": {
                    "unit": "tỷ VNĐ",
                    "rows": [
                        ["Chỉ tiêu", "2023", "2024"],
                        ["Tổng doanh thu", "52.618", "62.849"],
                    ],
                },
            }
        ],
    )

    assert assessment["requested_years"] == ["2024", "2023"]
    assert assessment["comparison_required"] is True
    assert assessment["sufficient"] is True


def test_sufficiency_infers_previous_year_operand_for_growth_percentage():
    question = (
        "Đối chiếu bảng doanh thu giai đoạn 2020–2024 với phân tích kết quả theo khối: "
        "doanh thu 2024 tăng bao nhiêu phần trăm và khối nào được xác định là động lực dẫn dắt?"
    )
    evidence = [
        {
            "evidence_id": "financial-table",
            "type": "table",
            "content": "Chỉ tiêu | 2023 | 2024\nTổng doanh thu | 52.618 | 62.849",
            "metadata": {
                "unit": "tỷ VNĐ",
                "rows": [
                    ["Chỉ tiêu", "2023", "2024"],
                    ["Tổng doanh thu", "52.618", "62.849"],
                ],
            },
        },
        {
            "evidence_id": "segment-analysis",
            "type": "text",
            "content": "Khối Công nghệ là động lực dẫn dắt, với tăng trưởng doanh thu 24,4%.",
        },
    ]

    assessment = assess_evidence_sufficiency(question, evidence)

    assert assessment["requested_years"] == ["2024"]
    assert len(assessment["compound_clauses"]) == 2
    assert assessment["comparison_required"] is True
    assert assessment["sufficient"] is True

    missing_baseline = assess_evidence_sufficiency(
        question,
        [
            {
                "evidence_id": "target-only",
                "type": "table",
                "content": "Chỉ tiêu | 2024\nTổng doanh thu | 62.849",
                "metadata": {
                    "unit": "tỷ VNĐ",
                    "rows": [
                        ["Chỉ tiêu", "2024"],
                        ["Tổng doanh thu", "62.849"],
                    ],
                },
            },
            evidence[1],
        ],
    )
    assert missing_baseline["sufficient"] is False
    assert "hai toán hạng so sánh định lượng" in missing_baseline["missing"]


def test_query_pipeline_calculates_table_growth_without_vlm():
    document = {
        "document_id": "fpt-financials",
        "pages": [
            {
                "number": 11,
                "width": 1000,
                "height": 1400,
                "elements": [
                    {
                        "element_id": "financial-table",
                        "type": "table",
                        "page": 11,
                        "caption": "Kết quả kinh doanh giai đoạn 2020–2024",
                        "content": (
                            "Chỉ tiêu | 2023 | 2024\n"
                            "Tổng doanh thu | 52.618 | 62.849\n"
                            "Lợi nhuận trước thuế | 9.203 | 11.071"
                        ),
                        "metadata": {
                            "unit": "tỷ VNĐ",
                            "rows": [
                                ["Chỉ tiêu", "2023", "2024"],
                                ["Tổng doanh thu", "52.618", "62.849"],
                                ["Lợi nhuận trước thuế", "9.203", "11.071"],
                            ],
                        },
                    }
                ],
            }
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)

    class ExplodingReasoner:
        enabled = True

        def __init__(self):
            self.called = False

        def generate(self, question, evidence):
            self.called = True
            raise AssertionError("VLM should not replace deterministic structured-table arithmetic")

    reasoner = ExplodingReasoner()
    result = QueryPipeline(
        HybridRetrievalService(indexer), multimodal_reasoner=reasoner
    ).run(
        (
            "Dựa vào bảng tài chính giai đoạn 2020–2024, doanh thu FPT năm 2024 "
            "tăng bao nhiêu tỷ VNĐ và bao nhiêu phần trăm so với 2023?"
        ),
        document_id="fpt-financials",
        top_k=4,
    )

    assert result["answer"] == "Tăng 10.231 tỷ VNĐ, tương ứng khoảng 19,4%."
    assert result["grounding_status"] == "grounded"
    assert result["pages"] == [11]
    assert result["metadata"]["answer_evidence_ids"] == ["financial-table"]
    assert len(result["metadata"]["selected_cells"]) == 2
    assert [calc["operation"] for calc in result["metadata"]["calculation"]] == [
        "subtract",
        "relative_growth",
    ]
    assert reasoner.called is False


def test_query_pipeline_synthesizes_inferred_growth_with_driver_prose_without_vlm():
    question = (
        "Đối chiếu bảng doanh thu giai đoạn 2020–2024 với phân tích kết quả theo khối: "
        "doanh thu 2024 tăng bao nhiêu phần trăm và khối nào được xác định là động lực dẫn dắt?"
    )
    table = {
        "evidence_id": "financial-table",
        "document_id": "fpt-report",
        "page": 11,
        "type": "table",
        "caption": "Kết quả kinh doanh giai đoạn 2020–2024",
        "content": "Chỉ tiêu | 2023 | 2024\nTổng doanh thu | 52.618 | 62.849",
        "metadata": {
            "unit": "tỷ VNĐ",
            "rows": [
                ["Chỉ tiêu", "2023", "2024"],
                ["Tổng doanh thu", "52.618", "62.849"],
            ],
        },
        "score": 0.9,
    }
    driver = {
        "evidence_id": "segment-analysis",
        "document_id": "fpt-report",
        "page": 51,
        "type": "text",
        "content": "Khối Công nghệ là động lực dẫn dắt, với tăng trưởng doanh thu 24,4%.",
        "score": 0.8,
    }

    class FixedRetriever:
        def search(self, query, top_k=5, document_id=None):
            return RetrievalResult(
                query=query,
                evidence=[table, driver],
                metadata={"visual_intent": False},
            )

        def expand(self, evidence):
            return list(evidence)

    class ExplodingReasoner:
        enabled = True

        def __init__(self):
            self.called = False

        def generate(self, question, evidence):
            self.called = True
            raise AssertionError("VLM should not be needed when table and prose are sufficient")

    reasoner = ExplodingReasoner()
    result = QueryPipeline(
        FixedRetriever(), multimodal_reasoner=reasoner
    ).run(question, document_id="fpt-report", top_k=4)

    assert result["grounding_status"] == "grounded"
    assert "19,4%" in result["answer"]
    assert "Khối Công nghệ" in result["answer"]
    assert "24,4%" in result["answer"]
    assert result["metadata"]["answer_evidence_ids"] == ["financial-table", "segment-analysis"]
    assert set(result["pages"]) == {11, 51}
    assert reasoner.called is False


def test_query_pipeline_structured_synthesis_recovers_cross_page_growth_false_negative_without_vlm():
    question = (
        "Doanh thu năm 2024 tăng bao nhiêu tỷ VNĐ và bao nhiêu phần trăm "
        "so với năm 2023?"
    )
    revenue_2023 = {
        "evidence_id": "revenue-2023",
        "document_id": "annual-report",
        "page": 11,
        "type": "table",
        "caption": "Kết quả kinh doanh năm 2023",
        "content": "Chỉ tiêu | 2023\nTổng doanh thu | 52.618",
        "metadata": {
            "unit": "tỷ VNĐ",
            "rows": [
                ["Chỉ tiêu", "2023"],
                ["Tổng doanh thu", "52.618"],
            ],
        },
        "score": 0.9,
    }
    revenue_2024 = {
        "evidence_id": "revenue-2024",
        "document_id": "annual-report",
        "page": 35,
        "type": "table",
        "caption": "Kết quả kinh doanh năm 2024",
        "content": "Chỉ tiêu | 2024\nTổng doanh thu | 62.849",
        "metadata": {
            "unit": "tỷ VNĐ",
            "rows": [
                ["Chỉ tiêu", "2024"],
                ["Tổng doanh thu", "62.849"],
            ],
        },
        "score": 0.95,
    }

    assert assess_evidence_sufficiency(
        question, [revenue_2023, revenue_2024]
    )["sufficient"] is False

    class FixedRetriever:
        def search(self, query, top_k=5, document_id=None):
            return RetrievalResult(
                query=query,
                evidence=[revenue_2024, revenue_2023],
                metadata={"visual_intent": False},
            )

        def expand(self, evidence):
            return list(evidence)

    class ExplodingReasoner:
        enabled = True

        def __init__(self):
            self.called = False

        def generate(self, question, evidence):
            self.called = True
            raise AssertionError("VLM should not run when structured proof is complete")

    reasoner = ExplodingReasoner()
    result = QueryPipeline(
        FixedRetriever(), multimodal_reasoner=reasoner
    ).run(question, document_id="annual-report", top_k=2)

    assert result["grounding_status"] == "grounded"
    assert result["answer"] == "Tăng 10.231 tỷ VNĐ, tương ứng khoảng 19,4%."
    assert result["pages"] == [11, 35]
    assert result["metadata"]["answer_evidence_ids"] == ["revenue-2024", "revenue-2023"]
    assert len(result["metadata"]["selected_cells"]) == 2
    assert [calc["operation"] for calc in result["metadata"]["calculation"]] == [
        "subtract",
        "relative_growth",
    ]
    assert result["metadata"]["synthesis"]["status"] == "supported"
    assert {
        ref["page"]
        for ref in result["metadata"]["synthesis"]["claims"][0]["source_refs"]
    } == {11, 35}
    assert reasoner.called is False


def test_query_pipeline_visual_numeric_query_keeps_legacy_fallback_when_structured_proof_is_incomplete():
    question = (
        "Biểu đồ doanh thu Dịch vụ chuyển đổi số giai đoạn 2020–2024 "
        "cho thấy doanh thu năm 2020 và 2024 là bao nhiêu, tăng khoảng bao nhiêu lần?"
    )
    chart_evidence = {
        "evidence_id": "chart-series",
        "document_id": "annual-report",
        "page": 53,
        "type": "table",
        "content": (
            "Biểu đồ doanh thu Dịch vụ chuyển đổi số giai đoạn 2020–2024. "
            "Doanh thu năm 2020 = 100; doanh thu năm 2024 = 250."
        ),
        "metadata": {},
        "score": 0.95,
    }

    assert assess_evidence_sufficiency(question, [chart_evidence])["sufficient"] is True

    class FixedRetriever:
        def search(self, query, top_k=5, document_id=None):
            return RetrievalResult(
                query=query,
                evidence=[chart_evidence],
                metadata={"visual_intent": True},
            )

        def expand(self, evidence):
            return list(evidence)

    class LegacyGenerator:
        def __init__(self):
            self.called = False

        def generate(self, query, evidence):
            self.called = True
            return {
                "answer": "Biểu đồ nằm ở trang 53.",
                "grounding_status": "grounded",
                "pages": [53],
                "evidence": list(evidence),
                "metadata": {
                    "generator": "legacy-visual-fallback",
                    "answer_evidence_ids": ["chart-series"],
                    "selected_cells": [],
                },
            }

    pipeline = QueryPipeline(FixedRetriever())
    generator = LegacyGenerator()
    pipeline.generator = generator

    result = pipeline.run(question, document_id="annual-report", top_k=1)

    assert generator.called is True
    assert result["grounding_status"] == "grounded"
    assert result["pages"] == [53]
    assert result["metadata"]["generator"] == "legacy-visual-fallback"


def test_query_pipeline_visual_numeric_query_can_reach_vlm_after_incomplete_structured_proof():
    question = (
        "Biểu đồ doanh thu Dịch vụ chuyển đổi số giai đoạn 2020–2024 "
        "cho thấy doanh thu năm 2020 và 2024 là bao nhiêu, tăng khoảng bao nhiêu lần?"
    )
    chart_title = {
        "evidence_id": "chart-title",
        "document_id": "annual-report",
        "page": 53,
        "type": "table",
        "content": "Biểu đồ doanh thu Dịch vụ chuyển đổi số giai đoạn 2020–2024.",
        "metadata": {},
        "score": 0.95,
    }

    assert assess_evidence_sufficiency(question, [chart_title])["sufficient"] is False

    class FixedRetriever:
        def search(self, query, top_k=5, document_id=None):
            return RetrievalResult(
                query=query,
                evidence=[chart_title],
                metadata={"visual_intent": True},
            )

        def expand(self, evidence):
            return list(evidence)

        @staticmethod
        def requested_pages(query):
            return set()

    class FakeMultimodalReasoner:
        enabled = True

        def __init__(self):
            self.called = False

        def generate(self, query, evidence):
            self.called = True
            return {
                "answer": "Trang 53 cho thấy chuỗi doanh thu được hỏi.",
                    "grounding_status": "grounded",
                    "reasoning_type": "multimodal",
                    "pages": [53],
                    "evidence": list(evidence),
                    "metadata": {
                        "generator": "fake-vlm",
                        "answer_evidence_ids": ["chart-title"],
                        "selected_cells": [],
                    },
                }

    reasoner = FakeMultimodalReasoner()
    result = QueryPipeline(FixedRetriever(), multimodal_reasoner=reasoner).run(
        question, document_id="annual-report", top_k=1
    )

    assert reasoner.called is True
    assert result["grounding_status"] == "grounded"
    assert result["pages"] == [53]


def test_query_pipeline_structured_synthesis_does_not_override_negative_prose():
    question = (
        "Doanh thu 2024 tăng bao nhiêu phần trăm và khối nào được xác định "
        "là động lực dẫn dắt?"
    )
    table = {
        "evidence_id": "financial-table",
        "document_id": "annual-report",
        "page": 11,
        "type": "table",
        "content": "Chỉ tiêu | 2023 | 2024\nTổng doanh thu | 52.618 | 62.849",
        "metadata": {
            "unit": "tỷ VNĐ",
            "rows": [
                ["Chỉ tiêu", "2023", "2024"],
                ["Tổng doanh thu", "52.618", "62.849"],
            ],
        },
        "score": 0.9,
    }
    negative_driver = {
        "evidence_id": "negative-driver",
        "document_id": "annual-report",
        "page": 51,
        "type": "text",
        "content": "Khối Công nghệ không phải là động lực dẫn dắt trong kỳ.",
        "score": 0.8,
    }

    class FixedRetriever:
        def search(self, query, top_k=5, document_id=None):
            return RetrievalResult(
                query=query,
                evidence=[table, negative_driver],
                metadata={"visual_intent": False},
            )

        def expand(self, evidence):
            return list(evidence)

    result = QueryPipeline(FixedRetriever()).run(
        question, document_id="annual-report", top_k=2
    )

    assert result["grounding_status"] == "unsupported"


def test_query_pipeline_structured_synthesis_respects_caller_supplied_claim_verification():
    question = (
        "Doanh thu năm 2024 tăng bao nhiêu tỷ VNĐ và bao nhiêu phần trăm "
        "so với năm 2023?"
    )
    table = {
        "evidence_id": "financial-table",
        "document_id": "annual-report",
        "page": 11,
        "type": "table",
        "content": "Chỉ tiêu | 2023 | 2024\nTổng doanh thu | 52.618 | 62.849",
        "metadata": {
            "unit": "tỷ VNĐ",
            "rows": [
                ["Chỉ tiêu", "2023", "2024"],
                ["Tổng doanh thu", "52.618", "62.849"],
            ],
        },
        "score": 0.9,
    }

    class FixedRetriever:
        def search(self, query, top_k=5, document_id=None):
            return RetrievalResult(
                query=query,
                evidence=[table],
                metadata={"visual_intent": False},
            )

        def expand(self, evidence):
            return list(evidence)

    result = QueryPipeline(FixedRetriever()).run(
        question,
        document_id="annual-report",
        claims=[
            {
                "claim_id": "external-claim",
                "text": "Doanh thu năm 2024 là 99.999 tỷ VNĐ.",
                "evidence_ids": ["financial-table"],
            }
        ],
    )

    assert result["grounding_status"] == "unsupported"
    assert result["claims"][0]["status"] == "unsupported"
    assert "claim external-claim" in result["metadata"]["evidence_sufficiency"]["missing"]


def test_query_pipeline_expands_adjacent_ocr_dialogue_before_yes_no_synthesis():
    document = {
        "document_id": "ocr-dialogue",
        "pages": [
            {
                "number": 18,
                "elements": [
                    {
                        "element_id": "linh-question",
                        "type": "paragraph",
                        "page": 18,
                        "provenance": ["ocr:tesseract"],
                        "content": "LINH An, bạn có thể pair programming với Bình thay vì làm thay không?",
                    },
                    {
                        "element_id": "an-label",
                        "type": "paragraph",
                        "page": 18,
                        "provenance": ["ocr:tesseract"],
                        "content": "AN",
                    },
                    {
                        "element_id": "an-answer",
                        "type": "paragraph",
                        "page": 18,
                        "provenance": ["ocr:tesseract"],
                        "content": "Làm thay thì nhanh hơn, đảm bảo chất lượng hơn. SM không nên can thiệp quá sâu.",
                    },
                ],
            }
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)
    retriever = HybridRetrievalService(indexer)
    retrieval = retriever.search(
        "Ở tình huống 3B trang 18, An có đồng ý pair programming với Bình hay không?",
        document_id="ocr-dialogue",
        top_k=1,
    )
    expanded = retriever.expand(retrieval.evidence)

    assert retrieval.evidence[0]["evidence_id"] == "linh-question"
    assert {item["evidence_id"] for item in expanded} >= {
        "linh-question",
        "an-label",
        "an-answer",
    }

    result = QueryPipeline(retriever).run(
        "Ở tình huống 3B trang 18, An có đồng ý pair programming với Bình hay không?",
        document_id="ocr-dialogue",
        top_k=1,
    )

    assert result["answer"].lower().startswith("không")
    assert "làm thay" in result["answer"].lower()
    assert {item["evidence_id"] for item in result["evidence"]} >= {
        "linh-question",
        "an-label",
        "an-answer",
    }


def test_query_pipeline_recovers_adjacent_native_text_for_compound_clause():
    question = (
        "Đối chiếu bảng doanh thu giai đoạn 2025–2029 với phân tích kết quả theo khối: "
        "doanh thu 2029 tăng bao nhiêu phần trăm và khối nào được xác định là động lực dẫn dắt?"
    )
    document = {
        "document_id": "generic-report",
        "pages": [
            {
                "number": 42,
                "elements": [
                    {
                        "element_id": "segment-intro",
                        "type": "text",
                        "page": 42,
                        "provenance": ["pdf_native:block", "layout:font_heuristic"],
                        "content": "Kết quả kinh doanh được phân tích theo từng khối và mức đóng góp.",
                    },
                    {
                        "element_id": "segment-context",
                        "type": "text",
                        "page": 42,
                        "provenance": ["pdf_native:block", "layout:font_heuristic"],
                        "content": "Các khối cốt lõi đều duy trì đà tăng trưởng tích cực.",
                    },
                    {
                        "element_id": "segment-driver",
                        "type": "text",
                        "page": 42,
                        "provenance": ["pdf_native:block", "layout:font_heuristic"],
                        "content": (
                            "Khối Nền tảng ghi nhận tăng trưởng doanh thu 31%, tiếp tục đóng vai trò "
                            "động lực dẫn dắt."
                        ),
                    },
                ],
            }
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)
    table = {
        "evidence_id": "revenue-table",
        "document_id": "generic-report",
        "page": 7,
        "type": "table",
        "caption": "Bảng doanh thu",
        "content": "Chỉ tiêu | 2028 | 2029\nDoanh thu | 100 | 120\nMức tăng doanh thu: 20%",
        "metadata": {
            "unit": "tỷ đồng",
            "rows": [
                ["Chỉ tiêu", "2028", "2029"],
                ["Doanh thu", "100", "120"],
            ],
        },
        "score": 0.95,
    }
    seed = {
        "evidence_id": "segment-intro",
        "document_id": "generic-report",
        "page": 42,
        "type": "text",
        "provenance": ["pdf_native:block", "layout:font_heuristic"],
        "content": "Kết quả kinh doanh được phân tích theo từng khối và mức đóng góp.",
        "score": 0.8,
    }
    distractor = {
        "evidence_id": "strategy-risk",
        "document_id": "generic-report",
        "page": 88,
        "type": "text",
        "content": "Rủi ro chiến lược có thể dẫn tới việc xác định sai động lực phát triển.",
        "score": 0.9,
    }

    class SeedOnlyRetriever(HybridRetrievalService):
        def search(self, query, top_k=5, document_id=None):
            return RetrievalResult(
                query=query,
                evidence=[table, seed, distractor],
                metadata={"visual_intent": False},
            )

    result = QueryPipeline(SeedOnlyRetriever(indexer)).run(
        question,
        document_id="generic-report",
        top_k=5,
    )

    assert result["grounding_status"] == "grounded"
    assert "Khối Nền tảng" in result["answer"]
    assert "31%" in result["answer"]
    assert "segment-driver" in result["metadata"]["answer_evidence_ids"]


def test_query_pipeline_returns_answer_with_graph_expanded_evidence():
    indexer = HierarchicalIndexer(embedder=KeywordEmbedder())
    indexer.index(sample_document())
    pipeline = QueryPipeline(HybridRetrievalService(indexer))

    result = pipeline.run("Why did revenue increase?", top_k=1)

    assert result["grounding_status"] == "grounded"
    assert {item["evidence_id"] for item in result["evidence"]} == {
        "revenue-table",
        "management-comment",
    }
    assert result["pages"] == [11]


def test_query_pipeline_reports_unsupported_when_nothing_matches():
    indexer = HierarchicalIndexer()
    indexer.index(sample_document())

    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "quantum entanglement", top_k=2
    )

    assert result["grounding_status"] == "unsupported"
    assert result["evidence"] == []


def test_query_pipeline_refuses_when_claim_remains_unsupported_after_supplemental_retrieval():
    evidence = {
        "evidence_id": "growth-analysis",
        "document_id": "generic-report",
        "page": 8,
        "type": "text",
        "content": (
            "Nhóm Hạ tầng được xác định trong phân tích tăng trưởng nhưng không phải "
            "tác nhân dẫn đầu."
        ),
        "score": 0.9,
    }

    class ContradictingRetriever:
        def search(self, query, top_k=5, document_id=None):
            return RetrievalResult(
                query=query,
                evidence=[evidence],
                metadata={"visual_intent": False},
            )

        def expand(self, items):
            return list(items)

    result = QueryPipeline(ContradictingRetriever()).run(
        "Nhóm Hạ tầng có phải là tác nhân dẫn đầu của tăng trưởng không?",
        document_id="generic-report",
        claims=[
            {
                "claim_id": "growth-driver",
                "text": "Nhóm Hạ tầng là tác nhân dẫn đầu của tăng trưởng.",
                "evidence_ids": ["growth-analysis"],
            }
        ],
    )

    assert result["grounding_status"] == "unsupported"
    assert result["claims"][0]["status"] == "unsupported"
    assert result["metadata"]["evidence_sufficiency"]["supplemental_retrieval"] is True
    assert "claim growth-driver" in result["metadata"]["evidence_sufficiency"]["missing"]


def test_query_pipeline_recovers_claim_grounding_with_supplemental_evidence():
    distractor = {
        "evidence_id": "growth-analysis",
        "document_id": "generic-report",
        "page": 8,
        "type": "text",
        "content": (
            "Nhóm Hạ tầng được xem xét trong phân tích tăng trưởng nhưng không phải "
            "tác nhân dẫn đầu."
        ),
        "score": 0.9,
    }
    support = {
        "evidence_id": "management-conclusion",
        "document_id": "generic-report",
        "page": 9,
        "type": "text",
        "content": "Nhóm Hạ tầng là tác nhân dẫn đầu của tăng trưởng.",
        "score": 0.8,
    }

    class ProgressiveClaimRetriever:
        def search(self, query, top_k=5, document_id=None):
            evidence = [distractor]
            if top_k > 5:
                evidence.append(support)
            return RetrievalResult(
                query=query,
                evidence=evidence,
                metadata={"visual_intent": False},
            )

        def expand(self, items):
            return list(items)

    result = QueryPipeline(ProgressiveClaimRetriever()).run(
        "Nhóm Hạ tầng có phải là tác nhân dẫn đầu của tăng trưởng không?",
        document_id="generic-report",
        claims=[
            {
                "claim_id": "growth-driver",
                "text": "Nhóm Hạ tầng là tác nhân dẫn đầu của tăng trưởng.",
                "evidence_ids": ["growth-analysis", "management-conclusion"],
            }
        ],
    )

    assert result["grounding_status"] == "grounded"
    assert result["claims"][0]["status"] == "supported"
    assert result["claims"][0]["evidence_ids"] == ["management-conclusion"]
    assert result["metadata"]["evidence_sufficiency"]["supplemental_retrieval"] is True
    assert "Nhóm Hạ tầng là tác nhân dẫn đầu" in result["answer"]


def test_query_pipeline_refuses_metric_when_requested_year_is_missing():
    document = {
        "document_id": "annual-report",
        "pages": [
            {
                "number": 11,
                "elements": [
                    {
                        "element_id": "audited-revenue",
                        "type": "text",
                        "page": 11,
                        "content": (
                            "Báo cáo tài chính hợp nhất đã được kiểm toán. "
                            "Doanh thu FPT năm 2024 đạt 62.849 tỷ VNĐ."
                        ),
                    }
                ],
            }
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)

    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Báo cáo thường niên 2024 công bố doanh thu thực hiện, "
        "đã kiểm toán của FPT năm 2027 là bao nhiêu?",
        document_id="annual-report",
    )

    assert result["grounding_status"] == "unsupported"
    assert "2027" in result["answer"]
    assert result["metadata"]["evidence_sufficiency"]["missing"]


def test_sufficiency_does_not_treat_page_numbers_or_another_year_as_the_requested_value():
    assessment = assess_evidence_sufficiency(
        (
            "Báo cáo thường niên 2024 công bố doanh thu thực hiện, đã kiểm toán "
            "của FPT năm 2027 là bao nhiêu?"
        ),
        [
            {
                "type": "text",
                "content": (
                    "02 37 BÁO CÁO THƯỜNG NIÊN 2024. "
                    "Ban Kiểm soát nhiệm kỳ 2022-2027."
                ),
            }
        ],
    )

    assert assessment["sufficient"] is False
    assert "năm 2027" in assessment["missing"]


def test_sufficiency_requires_support_for_each_explicit_compound_clause():
    assessment = assess_evidence_sufficiency(
        (
            "Đóng góp dùng đồ thị để khắc phục hạn chế của tra cứu từ khóa có được kết quả "
            "thực nghiệm hỗ trợ không, và khi suy luận sâu hơn thì hiệu năng thay đổi ra sao?"
        ),
        [
            {
                "type": "text",
                "content": (
                    "Đánh giá thực nghiệm cho thấy KG đạt F1-score 92%, trong khi phương pháp "
                    "tra cứu từ khóa chỉ đạt 57%."
                ),
            }
        ],
    )

    assert assessment["sufficient"] is False
    assert "vế 2" in assessment["missing"]


def test_sufficiency_requires_entity_anchor_for_interrogative_entity_clause():
    question = (
        "Kết quả kiểm thử đã được ghi nhận ra sao, và nhóm nào được xác định là tác nhân dẫn đầu?"
    )
    distractor = [
        {
            "type": "text",
            "content": "Kết quả kiểm thử đã được ghi nhận đầy đủ.",
        },
        {
            "type": "text",
            "content": (
                "Rủi ro vận hành có thể dẫn tới việc xác định sai tác nhân ưu tiên."
            ),
        },
    ]

    assessment = assess_evidence_sufficiency(question, distractor)

    assert assessment["sufficient"] is False
    assert "vế 2" in assessment["missing"]

    supported = assess_evidence_sufficiency(
        question,
        [
            distractor[0],
            {
                "type": "text",
                "content": (
                    "Nhóm Hạ tầng được xác định là tác nhân dẫn đầu trong giai đoạn đánh giá."
                ),
            },
        ],
    )

    assert supported["sufficient"] is True


def test_sufficiency_does_not_accept_depth_topic_without_performance_evidence():
    assessment = assess_evidence_sufficiency(
        (
            "Đóng góp dùng đồ thị để khắc phục hạn chế của tra cứu từ khóa có được kết quả "
            "thực nghiệm hỗ trợ không, và khi suy luận sâu hơn thì hiệu năng thay đổi ra sao?"
        ),
        [
            {
                "type": "text",
                "content": (
                    "Đánh giá thực nghiệm cho thấy KG đạt F1-score 92%, trong khi phương pháp "
                    "tra cứu từ khóa chỉ đạt 57%."
                ),
            },
            {
                "type": "text",
                "content": (
                    "Nhóm nghiên cứu xây dựng tập 50 câu hỏi được phân loại theo độ sâu suy luận."
                ),
            },
        ],
    )

    assert assessment["sufficient"] is False
    assert "vế 2" in assessment["missing"]


def test_sufficiency_requires_two_operands_for_percentage_point_difference_in_structured_table():
    assessment = assess_evidence_sufficiency(
        "F1 của phương pháp KG cao hơn baseline bao nhiêu điểm phần trăm?",
        [
            {
                "evidence_id": "comparison-table",
                "type": "table",
                "content": "Phương pháp | F1-score (%)\nKG | 92",
                "metadata": {
                    "rows": [
                        ["Phương pháp", "F1-score (%)"],
                        ["KG", "92"],
                    ]
                },
            }
        ],
    )

    assert assessment["sufficient"] is False


def test_sufficiency_requires_two_operands_for_percentage_point_difference_in_prose():
    assessment = assess_evidence_sufficiency(
        "F1 của phương pháp KG cao hơn baseline bao nhiêu điểm phần trăm?",
        [
            {
                "type": "text",
                "content": "Phương pháp KG đạt F1-score 92%.",
            }
        ],
    )

    assert assessment["sufficient"] is False


def test_sufficiency_accepts_two_relevant_operands_for_percentage_point_difference_in_prose():
    assessment = assess_evidence_sufficiency(
        "F1 của phương pháp KG cao hơn baseline bao nhiêu điểm phần trăm?",
        [
            {
                "type": "text",
                "content": "Phương pháp KG đạt F1-score 92%.",
            },
            {
                "type": "text",
                "content": "Baseline đạt F1-score 57%.",
            },
        ],
    )

    assert assessment["sufficient"] is True


def test_sufficiency_accepts_comparison_operands_split_across_two_evidence_items():
    assessment = assess_evidence_sufficiency(
        "F1 của mô hình A cao hơn mô hình B bao nhiêu điểm phần trăm?",
        [
            {
                "type": "text",
                "content": "Mô hình A đạt F1-score 81%.",
            },
            {
                "type": "text",
                "content": "Mô hình B đạt F1-score 73%.",
            },
        ],
    )

    assert assessment["sufficient"] is True


def test_sufficiency_does_not_count_year_or_page_number_as_second_comparison_operand():
    for noise in ("năm 2025", "page 7"):
        assessment = assess_evidence_sufficiency(
            "F1 của mô hình A cao hơn mô hình B bao nhiêu điểm phần trăm?",
            [
                {
                    "type": "text",
                    "content": "Mô hình A đạt F1-score 81%.",
                },
                {
                    "type": "text",
                    "content": (
                        f"F1 của mô hình B được thảo luận ở {noise}, "
                        "nhưng không công bố giá trị."
                    ),
                },
            ],
        )

        assert assessment["sufficient"] is False, noise


def test_sufficiency_does_not_mix_different_metrics_as_comparison_operands():
    assessment = assess_evidence_sufficiency(
        "F1 của mô hình A cao hơn mô hình B bao nhiêu điểm phần trăm?",
        [
            {
                "type": "text",
                "content": (
                    "Mô hình A đạt F1-score 81%. "
                    "Mô hình B đạt Precision 73%."
                ),
            }
        ],
    )

    assert assessment["sufficient"] is False


def test_sufficiency_requires_two_operands_for_non_percent_quantitative_difference():
    assessment = assess_evidence_sufficiency(
        "Doanh thu mảng A cao hơn mảng B bao nhiêu tỷ đồng?",
        [
            {
                "type": "text",
                "content": "Doanh thu mảng A đạt 130 tỷ đồng.",
            }
        ],
    )

    assert assessment["sufficient"] is False


def test_sufficiency_keeps_single_value_questions_supported_by_one_operand():
    assessment = assess_evidence_sufficiency(
        "F1 của phương pháp KG là bao nhiêu?",
        [
            {
                "type": "text",
                "content": "Phương pháp KG đạt F1-score 92%.",
            }
        ],
    )

    assert assessment["sufficient"] is True


def test_sufficiency_keeps_direct_percentage_point_value_query_supported():
    assessment = assess_evidence_sufficiency(
        "F1 của phương pháp KG là bao nhiêu điểm phần trăm?",
        [
            {
                "type": "text",
                "content": "Phương pháp KG đạt F1-score 92%.",
            }
        ],
    )

    assert assessment["sufficient"] is True


def test_sufficiency_does_not_require_numeric_operands_for_qualitative_difference():
    assessment = assess_evidence_sufficiency(
        "What is the difference between model A and model B?",
        [
            {
                "type": "text",
                "content": "Model A prioritizes recall, while model B prioritizes precision.",
            }
        ],
    )

    assert assessment["sufficient"] is True


def test_sufficiency_does_not_bind_unknown_metric_to_different_metric_value():
    assessment = assess_evidence_sufficiency(
        "BLEU của model A cao hơn model B bao nhiêu?",
        [
            {
                "type": "text",
                "content": "Model A đạt BLEU 31.2.",
            },
            {
                "type": "text",
                "content": "Model B đạt ROUGE 27.5.",
            },
        ],
    )

    assert assessment["sufficient"] is False


def test_query_pipeline_refuses_percentage_point_difference_when_supplemental_retrieval_still_has_one_operand():
    evidence = {
        "evidence_id": "kg-only",
        "document_id": "paper",
        "page": 7,
        "type": "text",
        "content": "Phương pháp KG đạt F1-score 92%.",
        "score": 0.9,
    }

    class SingleOperandRetriever:
        def search(self, query, top_k=5, document_id=None):
            return RetrievalResult(
                query=query,
                evidence=[evidence],
                metadata={"visual_intent": False},
            )

        def expand(self, evidence):
            return list(evidence)

    result = QueryPipeline(SingleOperandRetriever()).run(
        "F1 của phương pháp KG cao hơn baseline bao nhiêu điểm phần trăm?",
        document_id="paper",
        top_k=5,
    )

    assert result["grounding_status"] == "unsupported"
    assert result["metadata"]["evidence_sufficiency"]["supplemental_retrieval"] is True


def test_query_pipeline_refuses_quantitative_unit_when_measurement_is_missing():
    document = {
        "document_id": "paper",
        "pages": [
            {
                "number": 6,
                "elements": [
                    {
                        "element_id": "training-note",
                        "type": "text",
                        "page": 6,
                        "content": (
                            "Mô hình được huấn luyện trên GPU trong 20 epoch "
                            "và được đánh giá trên tập dữ liệu 8 GB tiếng Việt. "
                            "Tài liệu không nêu mức bộ nhớ khi huấn luyện."
                        ),
                    }
                ],
            }
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)

    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Nghiên cứu công bố mức VRAM GPU cao nhất khi huấn luyện mô hình "
        "là bao nhiêu GB?",
        document_id="paper",
    )

    assert result["grounding_status"] == "unsupported"
    assert "GB" in result["answer"] or "VRAM" in result["answer"]


def test_query_pipeline_retries_with_more_evidence_before_refusing():
    class ProgressiveRetriever:
        def search(self, query, top_k=5, document_id=None):
            evidence = [
                {
                    "evidence_id": "generic-revenue",
                    "document_id": "annual-report",
                    "page": 40,
                    "type": "text",
                    "content": "Doanh thu là chỉ tiêu tài chính quan trọng.",
                    "score": 0.9,
                }
            ]
            if top_k > 5:
                evidence.append(
                    {
                        "evidence_id": "revenue-table",
                        "document_id": "annual-report",
                        "page": 11,
                        "type": "table",
                        "content": "Doanh thu 2023 100; doanh thu 2024 130.",
                        "metadata": {
                            "unit": "tỷ VNĐ",
                            "rows": [
                                ["Chỉ tiêu", "2023", "2024"],
                                ["Doanh thu", "100", "130"],
                            ]
                        },
                        "score": 0.8,
                    }
                )
            return RetrievalResult(
                query=query,
                evidence=evidence[:top_k],
                metadata={"visual_intent": False},
            )

        def expand(self, evidence):
            return list(evidence)

    result = QueryPipeline(ProgressiveRetriever()).run(
        "Doanh thu năm 2024 là bao nhiêu so với 2023?",
        document_id="annual-report",
        top_k=5,
    )

    assert result["grounding_status"] == "grounded"
    assert "năm 2024 đạt 130" in result["answer"] and "30%" in result["answer"]
    assert result["metadata"]["evidence_sufficiency"]["supplemental_retrieval"] is True


def test_query_pipeline_retries_missing_compound_clause_with_larger_clause_search():
    question = (
        "Đóng góp dùng đồ thị để khắc phục hạn chế của tra cứu từ khóa có được kết quả "
        "thực nghiệm hỗ trợ không, và khi suy luận sâu hơn thì hiệu năng thay đổi ra sao?"
    )

    comparison = {
        "evidence_id": "comparison",
        "document_id": "paper",
        "page": 2,
        "type": "text",
        "content": (
            "Đánh giá thực nghiệm cho thấy KG đạt F1-score 92%, trong khi phương pháp "
            "tra cứu từ khóa chỉ đạt 57%."
        ),
        "score": 0.8,
    }
    depth = {
        "evidence_id": "depth",
        "document_id": "paper",
        "page": 7,
        "type": "text",
        "content": (
            "Phân tích theo độ sâu suy luận cho thấy F1 lần lượt đạt 97% ở 1-hop, "
            "91% ở 2-hop và 81% ở 3-hop."
        ),
        "score": 0.7,
    }

    class ClauseProgressiveRetriever:
        def search(self, query, top_k=5, document_id=None):
            evidence = [comparison]
            if query.casefold().startswith("khi suy luận") and top_k > 3:
                evidence = [depth]
            return RetrievalResult(
                query=query,
                evidence=evidence,
                metadata={"visual_intent": False},
            )

        def expand(self, evidence):
            return list(evidence)

    result = QueryPipeline(ClauseProgressiveRetriever()).run(
        question,
        document_id="paper",
        top_k=5,
    )

    assert result["grounding_status"] == "grounded"
    assert all(value in result["answer"] for value in ("92%", "57%", "97%", "91%", "81%"))
    assert result["pages"] == [2, 7]
    assert set(result["metadata"]["answer_evidence_ids"]) == {"comparison", "depth"}
    assert result["metadata"]["evidence_sufficiency"]["supplemental_retrieval"] is True


def test_compound_causal_question_cites_method_and_error_instead_of_hop_metrics():
    question = (
        "Phương pháp Bi-MM nhận diện thực thể dựa vào gì, và phần thảo luận "
        "xác định nguyên nhân chính của lỗi nhận diện thực thể như thế nào?"
    )
    evidence = [
        {
            "evidence_id": "method", "page": 5, "type": "text", "score": 0.6,
            "content": (
                "Lưu ý: Bi-MM phụ thuộc vào conceptDictionary; hệ thống sẽ chuyển sang "
                "chế độ keyword fallback nếu đầu vào chứa từ không có trong từ điển."
            ),
        },
        {
            "evidence_id": "hop-metrics", "page": 7, "type": "text", "score": 0.8,
            "content": (
                "Phân tích theo độ sâu suy luận cho thấy F1 đạt 97% ở 1-hop, "
                "91% ở 2-hop và 81% ở 3-hop do Bi-MM khó nhận diện đủ thực thể."
            ),
        },
        {
            "evidence_id": "error", "page": 8, "type": "text", "score": 0.7,
            "content": (
                "Lỗi nhận diện thực thể (~50% lỗi): Do thuật toán Bi-MM phụ thuộc "
                "vào từ điển, các câu hỏi có biểu đạt tự nhiên phức tạp khiến "
                "hệ thống không nhận diện đủ thực thể và phải chuyển sang "
                "chế độ keyword fallback."
            ),
        },
    ]
    result = GroundedAnswerGenerator().generate(question, evidence)
    assert result["grounding_status"] == "grounded"
    assert "conceptDictionary" in result["answer"]
    assert "biểu đạt tự nhiên phức tạp" in result["answer"]
    assert "97%" not in result["answer"]
    assert result["pages"] == [5, 8]
    assert set(result["metadata"]["answer_evidence_ids"]) == {"method", "error"}


def test_compound_causal_question_prefers_native_method_note_over_abstract_metrics():
    """A native PDF splits the method heading and dictionary note into blocks."""
    question = (
        "Phương pháp Bi-MM nhận diện thực thể dựa vào gì, và phần thảo luận "
        "xác định nguyên nhân chính của lỗi nhận diện thực thể như thế nào?"
    )
    evidence = [
        {
            "evidence_id": "abstract", "page": 1, "type": "text", "score": 0.9,
            "content": (
                "Đánh giá thực nghiệm trên một tập hợp 50 câu hỏi chuẩn cho thấy "
                "hệ thống đạt điểm F1-score là 92% (tăng 35% so với các phương "
                "pháp tra cứu dựa trên từ khóa), thời gian phản hồi trung bình 150 ms."
            ),
        },
        {
            "evidence_id": "method-heading", "page": 5, "type": "text", "score": 0.35,
            "content": (
                "Giai đoạn 2: Tách thực thể bằng thuật toán so khớp tối đa hai chiều "
                "(Bi-MM). Để nhận diện chính xác các khái niệm trong câu hỏi tiếng Việt, "
                "hệ thống thực hiện so khớp xuôi và so khớp ngược."
            ),
        },
        {
            "evidence_id": "method-note", "page": 5, "type": "text", "score": 0.35,
            "content": (
                "Lưu ý: Bi-MM phụ thuộc vào conceptDictionary; hệ thống sẽ chuyển sang "
                "chế độ keyword fallback nếu đầu vào chứa từ không có trong từ điển."
            ),
        },
        {
            "evidence_id": "discussion", "page": 8, "type": "text", "score": 0.8,
            "content": (
                "Lỗi nhận diện thực thể (~50% lỗi): Do thuật toán Bi-MM phụ thuộc "
                "vào từ điển, các câu hỏi có biểu đạt tự nhiên phức tạp khiến "
                "hệ thống không nhận diện đủ thực thể và phải chuyển sang "
                "chế độ keyword fallback."
            ),
        },
    ]
    result = GroundedAnswerGenerator().generate(question, evidence)
    assert "conceptDictionary" in result["answer"]
    assert "biểu đạt tự nhiên phức tạp" in result["answer"]
    assert "92%" not in result["answer"]
    assert result["pages"] == [5, 8]
    assert set(result["metadata"]["answer_evidence_ids"]) == {"method-note", "discussion"}

    # Native extraction combines the method heading and the next explanatory
    # line into one block without a sentence boundary after the method name.
    # The direct dictionary dependency remains a separate, lower-ranked block.
    evidence[1]["content"] = (
        "Giai đoạn 2: Tách thực thể bằng thuật toán so khớp tối đa hai chiều "
        "(Bi-MM) \nĐể nhận diện chính xác các khái niệm trong câu hỏi tiếng Việt "
        "(vốn có cấu trúc phức tạp), hệ thống thực hiện:"
    )
    evidence[2]["content"] = (
        "Lưu ý: Bi-MM phụ thuộc vào conceptDictionary; hệ thống sẽ chuyển sang "
        "chế độ keyword fallback nếu đầu vào chứa từ không có trong từ điển "
        "(ví dụ: từ lóng hoặc lỗi chính tả ngoài tập đã chuẩn hóa)."
    )
    result = GroundedAnswerGenerator().generate(question, evidence)
    assert "conceptDictionary" in result["answer"]
    assert set(result["metadata"]["answer_evidence_ids"]) == {"method-note", "discussion"}


def test_index_and_query_api_run_end_to_end():
    reset_index(embedder=KeywordEmbedder())
    client = TestClient(app)

    indexed = client.post("/index", json=sample_document())
    response = client.post(
        "/query",
        json={"question": "revenue 2025", "document_id": "annual-report", "top_k": 2},
    )

    assert indexed.status_code == 200
    assert response.status_code == 200
    payload = response.json()
    assert payload["grounding_status"] == "grounded"
    assert payload["evidence"][0]["document_id"] == "annual-report"
    assert payload["evidence"][0]["page"] == 11


def test_query_api_uses_configured_reranker(monkeypatch):
    class TrackingReranker:
        mode = "tracking"

        def __init__(self):
            self.called = False

        def rerank(self, query, candidates, top_k):
            self.called = True
            return CandidateReranker().rerank(query, candidates, top_k)

    reset_index(embedder=KeywordEmbedder())
    tracking = TrackingReranker()
    monkeypatch.setattr(api_main, "configured_reranker", tracking, raising=False)
    client = TestClient(app)
    assert client.post("/index", json=sample_document()).status_code == 200

    response = client.post(
        "/query",
        json={"question": "revenue 2025", "document_id": "annual-report", "top_k": 2},
    )

    assert response.status_code == 200
    assert tracking.called is True


def test_query_api_uses_configured_multimodal_reasoner(monkeypatch):
    class TrackingMultimodalReasoner:
        enabled = True

        def __init__(self):
            self.called = False

        def generate(self, question, evidence):
            self.called = True
            return {
                "answer": "VLM read the revenue table.",
                "grounding_status": "grounded",
                "reasoning_type": "multimodal",
                "pages": [11],
                "evidence": evidence,
                "metadata": {"generator": "tracking-vlm"},
            }

    reset_index(embedder=KeywordEmbedder())
    tracking = TrackingMultimodalReasoner()
    monkeypatch.setattr(api_main, "configured_multimodal_reasoner", tracking, raising=False)
    client = TestClient(app)
    assert client.post("/index", json=sample_document()).status_code == 200

    response = client.post(
        "/query",
        json={
            "question": "What does the revenue table show for 2025?",
            "document_id": "annual-report",
            "top_k": 2,
        },
    )

    assert response.status_code == 200
    assert tracking.called is True
    assert response.json()["metadata"]["generator"] == "tracking-vlm"


def test_hierarchical_retrieval_prefers_numbered_item_under_matching_label():
    document = {
        "document_id": "oop",
        "sections": [
            {"section_id": "chapter", "title": "CHƯƠNG 2", "start_page": 1, "end_page": 2}
        ],
        "pages": [
            {
                "number": 1,
                "elements": [
                    {
                        "element_id": "theory-label",
                        "type": "text",
                        "section_id": "chapter",
                        "bbox": {"x0": 0, "y0": 10, "x1": 100, "y1": 20},
                        "content": "CÂU HỎI LÝ THUYẾT",
                    },
                    {
                        "element_id": "theory",
                        "type": "text",
                        "section_id": "chapter",
                        "bbox": {"x0": 0, "y0": 30, "x1": 500, "y1": 200},
                        "content": (
                            "13. Tại sao cần nhiều constructor? "
                            "14. Biến static là gì? Ứng dụng của static trong Line? "
                            "15. Tại sao dùng khởi tạo không tham số?"
                        ),
                    },
                    {
                        "element_id": "programming-label",
                        "type": "text",
                        "section_id": "chapter",
                        "bbox": {"x0": 0, "y0": 220, "x1": 100, "y1": 230},
                        "content": "B. BÀI TẬP LẬP TRÌNH",
                    },
                ],
            },
            {
                "number": 2,
                "elements": [
                    {
                        "element_id": "programming",
                        "type": "text",
                        "section_id": "chapter",
                        "bbox": {"x0": 0, "y0": 10, "x1": 500, "y1": 200},
                        "content": (
                            "13. Thử truyền Point vào phương thức. "
                            "14. Tạo danh sách ArrayList và tìm điểm lớn nhất. "
                            "15. Tạo mảng Line."
                        ),
                    }
                ],
            },
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)

    result = HybridRetrievalService(indexer).search(
        "câu hỏi lý thuyết số 14", top_k=3, document_id="oop"
    )

    assert result.evidence[0]["content"].startswith("14. Biến static")
    assert result.evidence[0]["context_path"][-1] == "CÂU HỎI LÝ THUYẾT"


def test_api_index_survives_indexer_reload(tmp_path):
    persistence_path = tmp_path / "hierarchical-index.json"
    reset_index(embedder=KeywordEmbedder(), persistence_path=persistence_path)
    client = TestClient(app)
    assert client.post("/index", json=sample_document()).status_code == 200
    assert persistence_path.exists()

    reset_index(
        embedder=KeywordEmbedder(),
        persistence_path=persistence_path,
        load_existing=True,
    )
    response = client.post(
        "/query",
        json={"question": "revenue 2025", "document_id": "annual-report"},
    )

    assert response.status_code == 200
    assert response.json()["grounding_status"] == "grounded"


def test_real_pdf_can_be_ingested_indexed_and_queried(sample_native_pdf):
    reset_index()
    client = TestClient(app)

    ingested = client.post("/ingest-and-index", json={"path": str(sample_native_pdf)})
    assert ingested.status_code == 200
    document_id = ingested.json()["document_id"]

    response = client.post(
        "/query",
        json={"question": "Revenue 120 million", "document_id": document_id},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["grounding_status"] == "grounded"
    assert payload["pages"] == [1]
    assert payload["evidence"][0]["bbox"] is not None
    assert "Revenue was 120 million VND" in payload["answer"]


def test_answer_endpoint_returns_generated_answer():
    response = TestClient(app).post(
        "/answer",
        json={
            "query": "What is the revenue?",
            "evidence": [
                {
                    "evidence_id": "e1",
                    "document_id": "d1",
                    "page": 1,
                    "type": "text",
                    "content": "Revenue was 120 million VND.",
                }
            ],
            "seed_ids": ["e1"],
        },
    )

    assert response.status_code == 200
    assert response.json()["grounding_status"] == "grounded"


def test_pdf_upload_is_ingested_and_indexed(sample_native_pdf, tmp_path, monkeypatch):
    reset_index()
    monkeypatch.setattr(api_main, "upload_dir", tmp_path / "uploads")
    client = TestClient(app)

    with sample_native_pdf.open("rb") as stream:
        uploaded = client.post(
            "/documents",
            files={"file": ("native.pdf", stream, "application/pdf")},
        )

    assert uploaded.status_code == 200
    upload_payload = uploaded.json()
    assert upload_payload["status"] == "ready"
    assert upload_payload["page_count"] == 1

    response = client.post(
        "/query",
        json={
            "question": "Revenue 120 million",
            "document_id": upload_payload["document_id"],
        },
    )
    assert response.status_code == 200
    assert response.json()["grounding_status"] == "grounded"


class StaticRetriever:
    def __init__(self, evidence):
        self._evidence = evidence

    def search(self, query, top_k=5, document_id=None):
        return RetrievalResult(
            query=query,
            evidence=list(self._evidence),
            metadata={"visual_intent": True},
        )

    def expand(self, evidence):
        return list(evidence)


def test_hybrid_retrieval_marks_formula_question_as_visual_intent():
    class EmptyIndexer:
        def search_text(self, query, top_k, document_id=None):
            return []

        def search_vector(self, query, top_k, document_id=None):
            return []

        def search_visual(self, query, top_k, document_id=None):
            return []

    result = HybridRetrievalService(EmptyIndexer()).search(
        "Công thức F1 được viết thế nào theo Precision P và Recall R?",
        top_k=3,
        document_id="paper",
    )

    assert result.metadata["visual_intent"] is True


def test_query_pipeline_renders_retrieved_page_for_visual_question_without_explicit_page():
    class PageRenderingRetriever:
        def __init__(self):
            self.rendered_pages = []

        def search(self, query, top_k=5, document_id=None):
            return RetrievalResult(
                query=query,
                evidence=[
                    {
                        "evidence_id": "chart-title",
                        "document_id": "annual-report",
                        "page": 53,
                        "type": "text",
                        "content": "Biểu đồ hiệu năng và độ trễ của hệ thống.",
                        "score": 0.95,
                        "provenance": ["lexical"],
                    }
                ],
                metadata={"visual_intent": True},
            )

        def expand(self, evidence):
            return list(evidence)

        @staticmethod
        def requested_pages(query):
            return set()

        def page_render_evidence(self, document_id, pages):
            self.rendered_pages.append(set(pages))
            return [
                {
                    "evidence_id": "annual-report:page:53:visual",
                    "document_id": document_id,
                    "page": 53,
                    "type": "page_image",
                    "content": "Biểu đồ hiệu năng và độ trễ của hệ thống.",
                    "caption": "Trang 53",
                    "bbox": {"x0": 0, "y0": 0, "x1": 1000, "y1": 1400},
                    "provenance": ["visual:page_render"],
                }
            ]

    class FakeMultimodalReasoner:
        enabled = True

        def __init__(self):
            self.calls = []

        def generate(self, question, evidence):
            self.calls.append((question, evidence))
            return {
                "answer": "Độ trễ là 42 ms.",
                "grounding_status": "grounded",
                "reasoning_type": "multimodal",
                "pages": [53],
                "evidence": evidence,
                "metadata": {"generator": "fake-vlm"},
            }

    retriever = PageRenderingRetriever()
    reasoner = FakeMultimodalReasoner()
    question = "Trong biểu đồ hiệu năng, độ trễ là bao nhiêu ms?"
    assert assess_evidence_sufficiency(
        question,
        retriever.search(question).evidence,
    )["sufficient"] is False
    result = QueryPipeline(retriever, multimodal_reasoner=reasoner).run(
        question,
        document_id="annual-report",
    )

    assert result["answer"] == "Độ trễ là 42 ms."
    assert retriever.rendered_pages == [{53}]
    assert reasoner.calls
    assert reasoner.calls[0][1][0]["type"] == "page_image"


def test_query_pipeline_places_focused_crop_before_full_page_render():
    class FocusedRenderingRetriever:
        def search(self, query, top_k=5, document_id=None):
            return RetrievalResult(
                query=query,
                evidence=[
                    {
                        "evidence_id": "f1-anchor",
                        "document_id": "paper",
                        "page": 7,
                        "type": "text",
                        "content": "F1-score kết hợp Precision và Recall.",
                        "bbox": {"x0": 100, "y0": 260, "x1": 420, "y1": 290},
                        "score": 0.95,
                        "provenance": ["lexical"],
                    }
                ],
                metadata={"visual_intent": True},
            )

        def expand(self, evidence):
            return list(evidence)

        @staticmethod
        def requested_pages(query):
            return set()

        @staticmethod
        def focused_render_evidence(document_id, evidence, pages, query=""):
            assert pages == {7}
            assert query == "Công thức F1 theo Precision P và Recall R được viết thế nào?"
            return [
                {
                    "evidence_id": "f1-anchor:visual_crop",
                    "document_id": document_id,
                    "page": 7,
                    "type": "image",
                    "content": "F1-score kết hợp Precision và Recall.",
                    "bbox": {"x0": 50, "y0": 100, "x1": 470, "y1": 500},
                    "provenance": ["visual:evidence_crop", "bbox_anchor"],
                }
            ]

        @staticmethod
        def page_render_evidence(document_id, pages):
            assert pages == {7}
            return [
                {
                    "evidence_id": "paper:page:7:visual",
                    "document_id": document_id,
                    "page": 7,
                    "type": "page_image",
                    "content": "Trang 7",
                    "bbox": {"x0": 0, "y0": 0, "x1": 600, "y1": 800},
                    "provenance": ["visual:page_render"],
                }
            ]

    class TrackingReasoner:
        enabled = True

        def __init__(self):
            self.evidence = []

        def generate(self, question, evidence):
            self.evidence = list(evidence)
            return {
                "answer": "F1 = 2 * P * R / (P + R).",
                "grounding_status": "grounded",
                "reasoning_type": "multimodal",
                "pages": [7],
                "evidence": evidence,
                "metadata": {"generator": "fake-vlm"},
            }

    reasoner = TrackingReasoner()
    result = QueryPipeline(
        FocusedRenderingRetriever(), multimodal_reasoner=reasoner
    ).run(
        "Công thức F1 theo Precision P và Recall R được viết thế nào?",
        document_id="paper",
    )

    assert result["answer"] == "F1 = 2 * P * R / (P + R)."
    assert [item["type"] for item in reasoner.evidence[:2]] == ["image", "page_image"]
    assert reasoner.evidence[0]["evidence_id"] == "f1-anchor:visual_crop"


def test_query_pipeline_renders_explicit_figure_target_even_with_other_visual_evidence():
    class FigureTargetRetriever:
        def __init__(self):
            self.focused_calls = []

        def search(self, query, top_k=5, document_id=None):
            return RetrievalResult(
                query=query,
                evidence=[
                    {
                        "evidence_id": "architecture-anchor",
                        "document_id": "paper",
                        "page": 3,
                        "type": "text",
                        "content": "Neo4j trả kết quả về Backend API trước khi hiển thị.",
                        "bbox": {"x0": 40, "y0": 250, "x1": 560, "y1": 300},
                        "score": 0.95,
                        "provenance": ["lexical"],
                    },
                    {
                        "evidence_id": "figure-1",
                        "document_id": "paper",
                        "page": 3,
                        "type": "figure",
                        "caption": "Hình 1. Kiến trúc tổng quan",
                        "bbox": {"x0": 80, "y0": 80, "x1": 520, "y1": 220},
                        "score": 0.8,
                        "provenance": ["visual"],
                    },
                ],
                metadata={"visual_intent": True},
            )

        def expand(self, evidence):
            return list(evidence)

        @staticmethod
        def requested_pages(query):
            return set()

        def focused_render_evidence(self, document_id, evidence, pages, query=""):
            self.focused_calls.append((document_id, set(pages), query))
            return [
                {
                    "evidence_id": "architecture-anchor:visual_crop",
                    "document_id": document_id,
                    "page": 3,
                    "type": "image",
                    "content": "Neo4j trả kết quả về Backend API trước khi hiển thị.",
                    "caption": "Hình 2. Kiến trúc và luồng xử lý của hệ thống tra cứu",
                    "bbox": {"x0": 10, "y0": 218, "x1": 590, "y1": 562},
                    "provenance": [
                        "visual:evidence_crop",
                        "bbox_anchor",
                        "explicit_figure_caption",
                    ],
                }
            ]

        @staticmethod
        def page_render_evidence(document_id, pages):
            return []

    class TrackingReasoner:
        enabled = True

        def __init__(self):
            self.evidence = []

        def generate(self, question, evidence):
            self.evidence = list(evidence)
            return {
                "answer": "Backend API",
                "grounding_status": "grounded",
                "reasoning_type": "multimodal",
                "pages": [3],
                "evidence": evidence,
                "metadata": {"generator": "fake-vlm"},
            }

    question = (
        "Trong Hình 2, sau khi Neo4j trả kết quả truy vấn, hệ thống chuyển kết quả "
        "đến đâu trước khi hiển thị cho người dùng?"
    )
    retriever = FigureTargetRetriever()
    reasoner = TrackingReasoner()
    result = QueryPipeline(retriever, multimodal_reasoner=reasoner).run(
        question,
        document_id="paper",
    )

    assert result["answer"] == "Backend API"
    assert retriever.focused_calls == [("paper", {3}, question)]
    assert reasoner.evidence[0]["evidence_id"] == "architecture-anchor:visual_crop"


def _visual_evidence():
    return {
        "evidence_id": "chart-1",
        "document_id": "annual-report",
        "page": 11,
        "type": "chart",
        "content": "",
        "caption": "Biểu đồ doanh thu 2024-2025",
        "bbox": {"x0": 10, "y0": 20, "x1": 500, "y1": 300},
        "score": 0.9,
        "provenance": ["visual"],
    }


def test_query_pipeline_uses_multimodal_reasoner_for_visual_evidence():
    class FakeMultimodalReasoner:
        enabled = True

        def __init__(self):
            self.calls = []

        def generate(self, question, evidence):
            self.calls.append((question, evidence))
            return {
                "answer": "Doanh thu tăng từ 100 lên 130.",
                "grounding_status": "grounded",
                "pages": [11],
                "evidence": evidence,
                "metadata": {"generator": "fake-vlm"},
            }

    reasoner = FakeMultimodalReasoner()
    pipeline = QueryPipeline(StaticRetriever([_visual_evidence()]), multimodal_reasoner=reasoner)

    result = pipeline.run("Biểu đồ cho thấy doanh thu thay đổi thế nào?")

    assert result["answer"] == "Doanh thu tăng từ 100 lên 130."
    assert result["metadata"]["generator"] == "fake-vlm"
    assert result["evidence"][0]["evidence_id"] == "chart-1"
    assert reasoner.calls[0][0].startswith("Biểu đồ")


def test_query_pipeline_uses_deterministic_chart_resolution_before_vlm():
    class ChartResolvingRetriever(StaticRetriever):
        @staticmethod
        def resolve_chart_percentage(document_id, query, evidence):
            return {
                "answer": "22%",
                "page": 11,
                "evidence": {
                    "evidence_id": "annual-report:page:11:chart-value:410:145",
                    "document_id": document_id,
                    "page": 11,
                    "type": "text",
                    "content": "22%",
                    "caption": "Beta",
                    "bbox": {"x0": 410.0, "y0": 130.0, "x1": 438.0, "y1": 150.0},
                    "provenance": ["native_pdf_text", "legend_color_match"],
                },
                "proof": {
                    "target_text": "Beta",
                    "value_text": "22%",
                    "color_match_score": 0.98,
                },
            }

    class TrackingReasoner:
        enabled = True

        def __init__(self):
            self.called = False

        def generate(self, question, evidence):
            self.called = True
            raise AssertionError("VLM must not run when chart proof is sufficient")

    reasoner = TrackingReasoner()
    result = QueryPipeline(
        ChartResolvingRetriever([_visual_evidence()]),
        multimodal_reasoner=reasoner,
    ).run(
        "Trong biểu đồ, Beta chiếm bao nhiêu phần trăm?",
        document_id="annual-report",
    )

    assert result["answer"] == "22%"
    assert result["grounding_status"] == "grounded"
    assert result["metadata"]["generator"] == "chart-legend-resolver"
    assert result["metadata"]["chart_resolution"]["color_match_score"] == 0.98
    assert result["evidence"][0]["provenance"] == [
        "native_pdf_text",
        "legend_color_match",
    ]
    assert reasoner.called is False


def test_query_pipeline_falls_back_to_vlm_when_chart_resolution_is_ambiguous():
    class AmbiguousChartRetriever(StaticRetriever):
        @staticmethod
        def resolve_chart_percentage(document_id, query, evidence):
            return None

    class TrackingReasoner:
        enabled = True

        def __init__(self):
            self.called = False

        def generate(self, question, evidence):
            self.called = True
            return {
                "answer": "Beta chiếm 22%.",
                "grounding_status": "grounded",
                "pages": [11],
                "evidence": evidence,
                "metadata": {"generator": "fake-vlm"},
            }

    reasoner = TrackingReasoner()
    result = QueryPipeline(
        AmbiguousChartRetriever([_visual_evidence()]),
        multimodal_reasoner=reasoner,
    ).run(
        "Trong biểu đồ, Beta chiếm bao nhiêu phần trăm?",
        document_id="annual-report",
    )

    assert result["answer"] == "Beta chiếm 22%."
    assert result["metadata"]["generator"] == "fake-vlm"
    assert reasoner.called is True


def test_query_pipeline_does_not_refuse_before_enabled_vlm_can_read_visual_measurement():
    class FakeMultimodalReasoner:
        enabled = True

        def generate(self, question, evidence):
            return {
                "answer": "VRAM cao nhất là 24 GB.",
                "grounding_status": "grounded",
                "reasoning_type": "multimodal",
                "pages": [11],
                "evidence": evidence,
                "metadata": {"generator": "fake-vlm"},
            }

    visual = {
        **_visual_evidence(),
        "caption": "Biểu đồ mức VRAM GPU khi huấn luyện",
    }
    result = QueryPipeline(
        StaticRetriever([visual]),
        multimodal_reasoner=FakeMultimodalReasoner(),
    ).run("Biểu đồ cho biết mức VRAM GPU cao nhất là bao nhiêu GB?")

    assert result["grounding_status"] == "grounded"
    assert result["answer"] == "VRAM cao nhất là 24 GB."
    assert result["metadata"]["generator"] == "fake-vlm"


def test_query_pipeline_rejects_vlm_prompt_echo_for_visual_measurement():
    question = "Biểu đồ cho biết mức VRAM GPU cao nhất là bao nhiêu GB?"

    class EchoingMultimodalReasoner:
        enabled = True

        def generate(self, question, evidence):
            return {
                "answer": question,
                "grounding_status": "grounded",
                "reasoning_type": "multimodal",
                "pages": [11],
                "evidence": evidence,
                "metadata": {"generator": "echo-vlm"},
            }

    visual = {
        **_visual_evidence(),
        "caption": "Biểu đồ mức VRAM GPU khi huấn luyện",
    }
    result = QueryPipeline(
        StaticRetriever([visual]),
        multimodal_reasoner=EchoingMultimodalReasoner(),
    ).run(question)

    assert result["grounding_status"] == "unsupported"
    assert result["metadata"]["multimodal_validation_rejection"] == "prompt_echo"


def test_multimodal_validation_rejects_real_instruction_context_and_truncated_question_echoes():
    question = (
        "Trong Hình 2, sau khi Neo4j trả kết quả truy vấn, hệ thống chuyển kết quả "
        "đến đâu trước khi hiển thị cho người dùng?"
    )
    evidence = [
        {
            **_visual_evidence(),
            "content": "Neo4j trả kết quả truy vấn cho module xử lý kết quả.",
        }
    ]
    echoed_answers = [
        "Trả lời trực tiếp bằng một câu ngắn.",
        "Hãy đọc ảnh tài liệu và bằng chứng vài định dạng câu hỏi.\n\n[Trang 1 - text] Hãy",
        "[Trang 56 - text] Năm 2024, nhờ những nỗ lực không ngừng của đội ngũ nghiên cứu và",
        "Trong Hình 2, sau khi Neo4j trả kết quả truy vấn, hệ thống chuyển kết quả",
    ]

    for answer in echoed_answers:
        reason = QueryPipeline._multimodal_rejection_reason(
            question,
            {"answer": answer},
            evidence,
        )
        assert reason == "prompt_echo", answer


def test_multimodal_validation_rejects_repeated_answer_template_spam():
    reason = QueryPipeline._multimodal_rejection_reason(
        "Công thức F1 theo Precision P và Recall R được viết thế nào?",
        {"answer": "[Trả lời]\n[Trả lời]\n[Trả lời]"},
        [{**_visual_evidence(), "type": "page_image"}],
    )

    assert reason == "prompt_echo"


def test_multimodal_validation_rejects_chart_header_without_requested_units():
    evidence = [{**_visual_evidence(), "type": "page_image"}]

    percentage_reason = QueryPipeline._multimodal_rejection_reason(
        "Ngành Logistic chiếm bao nhiêu phần trăm trong biểu đồ?",
        {"answer": "Báo cáo của Ban Điều hành về kết quả kinh doanh 2024"},
        evidence,
    )
    mixed_reason = QueryPipeline._multimodal_rejection_reason(
        "Khối Viễn thông đóng góp bao nhiêu tỷ VNĐ và bao nhiêu phần trăm doanh thu 2024?",
        {"answer": "Báo cáo Tài chính hợp nhất 2024"},
        evidence,
    )

    assert percentage_reason == "unsupported_output"
    assert mixed_reason == "unsupported_output"


def test_multimodal_validation_rejects_formula_answer_without_expression():
    reason = QueryPipeline._multimodal_rejection_reason(
        "Công thức F1 theo Precision P và Recall R được viết thế nào?",
        {"answer": "Phần chỉ số đánh giá gồm Precision, Recall và F1-score."},
        [{**_visual_evidence(), "type": "page_image"}],
    )

    assert reason == "unsupported_output"


def test_multimodal_validation_accepts_formula_expression_with_requested_variables():
    reason = QueryPipeline._multimodal_rejection_reason(
        "Công thức F1 theo Precision P và Recall R được viết thế nào?",
        {"answer": "F1 = 2 * P * R / (P + R)"},
        [{**_visual_evidence(), "type": "page_image"}],
    )

    assert reason is None


def test_visual_only_formula_cannot_verify_plausible_vlm_math():
    """A VLM expression is not independent proof of an image-only equation."""
    question = "Công thức F1 theo Precision P và Recall R được viết thế nào?"
    evidence = [{
        **_visual_evidence(),
        "evidence_id": "formula-4",
        "type": "formula",
        "content": "F1-score: (4)",
        "metadata": {"transcription_status": "visual_only", "equation_number": "4"},
    }]
    for answer in (
        "P.R + P.R + P.R = 2.5",
        "F1 = 2 * P * R / (P + R)",
    ):
        assert QueryPipeline._multimodal_rejection_reason(
            question, {"answer": answer}, evidence,
        ) == "unverified_formula"


def test_unverified_visual_formula_has_no_grounded_answer_or_citations():
    class GuessingVLM:
        enabled = True

        def generate(self, question, evidence):
            return {
                "answer": "P.R + P.R + P.R = 2.5",
                "grounding_status": "grounded",
                "evidence": evidence,
                "pages": [7],
                "metadata": {"generator": "fake-vlm"},
            }

    formula = {
        **_visual_evidence(),
        "page": 7,
        "type": "formula",
        "content": "F1-score: (4)",
        "metadata": {"transcription_status": "visual_only"},
    }
    result = QueryPipeline(
        StaticRetriever([formula]), multimodal_reasoner=GuessingVLM(),
    ).run("Công thức F1 theo Precision P và Recall R được viết thế nào?")
    assert result["grounding_status"] == "unsupported"
    assert result["pages"] == []
    assert result["evidence"] == []
    assert result["metadata"]["multimodal_validation_rejection"] == "unverified_formula"


def test_multimodal_validation_rejects_pathological_long_digit_spam():
    reason = QueryPipeline._multimodal_rejection_reason(
        "Kết quả thực nghiệm KG và baseline được mô tả thế nào?",
        {"answer": "Kết quả thực nghiệm KG baseline là 20190000000000000000000000000000000000000000"},
        [
            {
                **_visual_evidence(),
                "type": "page_image",
                "content": "Kết quả thực nghiệm KG baseline",
            }
        ],
    )

    assert reason == "unsupported_output"


def test_query_pipeline_rejects_obviously_unrelated_vlm_output():
    class UnsupportedMultimodalReasoner:
        enabled = True

        def generate(self, question, evidence):
            return {
                "answer": "Thời tiết hôm nay có mưa lớn.",
                "grounding_status": "grounded",
                "reasoning_type": "multimodal",
                "pages": [11],
                "evidence": evidence,
                "metadata": {"generator": "unsupported-vlm"},
            }

    visual = {
        **_visual_evidence(),
        "caption": "Biểu đồ mức VRAM GPU khi huấn luyện",
    }
    result = QueryPipeline(
        StaticRetriever([visual]),
        multimodal_reasoner=UnsupportedMultimodalReasoner(),
    ).run("Biểu đồ cho biết mức VRAM GPU cao nhất là bao nhiêu GB?")

    assert result["grounding_status"] == "unsupported"
    assert result["metadata"]["multimodal_validation_rejection"] == "unsupported_output"


def test_multimodal_validation_recognizes_explicit_evidence_refusals():
    evidence = [_visual_evidence()]
    refusals = (
        "Chưa đủ bằng chứng.",
        "  KHÔNG ĐỦ BẰNG CHỨNG!  ",
        "Không có đủ bằng chứng để trả lời.",
        "Tài liệu không cung cấp đủ thông tin.",
        "I don't have enough evidence.",
        "Insufficient evidence!",
    )
    for answer in refusals:
        assert QueryPipeline._multimodal_rejection_reason(
            "Biểu đồ cho thấy gì?", {"answer": answer}, evidence
        ) == "insufficient_evidence", answer


def test_multimodal_validation_keeps_valid_answer_mentioning_missing_evidence():
    answer = (
        "Biểu đồ ghi nhận nhóm A không đủ bằng chứng để kết luận, "
        "trong khi nhóm B tăng 25%."
    )
    evidence = [{
        **_visual_evidence(),
        "caption": answer,
    }]
    assert QueryPipeline._multimodal_rejection_reason(
        "Biểu đồ ghi nhận nhóm A và nhóm B thế nào?",
        {"answer": answer},
        evidence,
    ) is None


def test_query_pipeline_rejects_vlm_insufficient_evidence_without_false_citations():
    class RefusingMultimodalReasoner:
        enabled = True

        def generate(self, question, evidence):
            return {
                "answer": "Chưa đủ bằng chứng.",
                "grounding_status": "grounded",
                "pages": [11],
                "evidence": evidence,
                "metadata": {"generator": "fake-vlm"},
            }

    result = QueryPipeline(
        StaticRetriever([_visual_evidence()]),
        multimodal_reasoner=RefusingMultimodalReasoner(),
    ).run("Số điện thoại người chịu trách nhiệm bàn giao là gì?")

    assert result["grounding_status"] == "unsupported"
    assert result["pages"] == []
    assert result["evidence"] == []
    assert result["metadata"]["multimodal_validation_rejection"] == "insufficient_evidence"
    assert result["metadata"]["answer_evidence_ids"] == []


def test_multiple_visual_targets_do_not_accept_single_chart_resolution():
    from app.reasoning.multimodal_reasoner import LocalMultimodalReasoner

    class Retriever(StaticRetriever):
        def resolve_chart_percentage(self, *args):
            raise AssertionError("Single-chart resolver cannot answer the comparison")

    class Backend:
        def generate(self, **kwargs):
            raise AssertionError("Missing figure must be detected before inference")

    evidence = [{**_visual_evidence(), "caption": "Hình 2. Biểu đồ doanh thu"}]
    result = QueryPipeline(
        Retriever(evidence),
        multimodal_reasoner=LocalMultimodalReasoner(Backend(), image_loader=lambda item: b"image"),
    ).run("So sánh Hình 2 và Hình 3", document_id="annual-report")

    assert result["grounding_status"] == "unsupported"
    assert result["evidence"] == []
    assert result["metadata"]["multimodal_validation_rejection"] == "insufficient_evidence"


def test_matching_figure_caption_recognizes_each_requested_figure_on_its_page():
    def caption(number):
        return {"type": "caption", "content": f"Hình {number}. Kiến trúc", "bbox": {"x0": 1}}

    question = "So sánh Hình 2 và Hình 3"
    first, second = caption(2), caption(3)
    assert HybridRetrievalService._matching_figure_caption({"elements": [first]}, question) == first
    assert HybridRetrievalService._matching_figure_caption({"elements": [second]}, question) == second
    assert HybridRetrievalService._matching_figure_caption({"elements": [first, second]}, question) is None


def test_vlm_refusal_overrides_optimistic_text_sufficiency():
    class RefusingMultimodalReasoner:
        enabled = True

        def generate(self, question, evidence):
            return {
                "answer": "Insufficient evidence.",
                "grounding_status": "grounded",
                "pages": [11],
                "evidence": evidence,
            }

    question = "Biểu đồ cho thấy doanh thu thay đổi thế nào?"
    evidence = [_visual_evidence()]
    assert assess_evidence_sufficiency(question, evidence)["sufficient"] is True

    result = QueryPipeline(
        StaticRetriever(evidence),
        multimodal_reasoner=RefusingMultimodalReasoner(),
    ).run(question)

    assert result["grounding_status"] == "unsupported"
    assert result["pages"] == []
    assert result["evidence"] == []
    assert result["metadata"]["evidence_sufficiency"]["multimodal_refusal"] is True
    assert result["metadata"]["multimodal_validation_rejection"] == "insufficient_evidence"


def test_query_pipeline_skips_multimodal_reasoner_for_text_only_evidence():
    class ExplodingReasoner:
        enabled = True

        def generate(self, question, evidence):
            raise AssertionError("VLM must not run for text-only evidence")

    evidence = {
        "evidence_id": "text-1",
        "document_id": "annual-report",
        "page": 11,
        "type": "text",
        "content": "Revenue increased because export demand recovered.",
        "score": 0.9,
        "provenance": ["lexical"],
    }
    pipeline = QueryPipeline(StaticRetriever([evidence]), multimodal_reasoner=ExplodingReasoner())

    result = pipeline.run("Why did revenue increase?")

    assert "export demand recovered" in result["answer"]
    assert result["metadata"]["generator"] == "offline-template"


def test_coordinated_actions_answer_both_native_text_passages():
    class NarrativeRetriever(StaticRetriever):
        def search(self, query, top_k=5, document_id=None):
            result = super().search(query, top_k, document_id)
            result.metadata["visual_intent"] = False
            return result

    class RefusingReasoner:
        enabled = True
        calls = 0

        def generate(self, question, evidence):
            self.calls += 1
            return {"answer": "Insufficient evidence.", "evidence": evidence}

    question = "How do daily backups protect research data and help restore files?"
    for first, second in [
        ("Regular backups protect important research data from accidental loss.",
         "Automated daily backups allow a team to restore files after a hardware failure."),
        ("Frequent backups safeguard valuable research data against accidental deletion.",
         "Automatic daily backups help researchers recover their files when hardware fails."),
    ]:
        native = {
            "evidence_id": "native-1", "document_id": "research", "page": 1,
            "type": "text", "content": f"{first}\n{second}", "score": 0.9,
            "source_provenance": ["pdf_native:block"],
        }
        page_image = {**native, "evidence_id": "page-1", "type": "page_image",
                      "source_provenance": ["visual:page_render"]}
        reasoner = RefusingReasoner()
        result = QueryPipeline(NarrativeRetriever([native, page_image]),
                               multimodal_reasoner=reasoner).run(question)
        assert result["grounding_status"] == "grounded"
        assert first in result["answer"] and second in result["answer"]
        assert result["metadata"]["answer_evidence_ids"] == ["native-1"]
        assert result["pages"] == [1]
        assert reasoner.calls == 0
        missing = QueryPipeline(NarrativeRetriever([{**native, "content": first}])).run(question)
        assert missing["grounding_status"] == "unsupported"
        assert "vế 2" in missing["metadata"]["evidence_sufficiency"]["missing"]


def test_query_pipeline_falls_back_when_multimodal_reasoner_fails():
    class FailingReasoner:
        enabled = True

        def generate(self, question, evidence):
            raise RuntimeError("local VLM unavailable")

    evidence = _visual_evidence()
    evidence["caption"] = "Biểu đồ cho thấy doanh thu tăng 30%."
    pipeline = QueryPipeline(StaticRetriever([evidence]), multimodal_reasoner=FailingReasoner())

    result = pipeline.run("Biểu đồ cho thấy điều gì?")

    assert "doanh thu tăng 30%" in result["answer"]
    assert result["metadata"]["generator"] == "offline-template"
    assert result["metadata"]["multimodal_fallback"] == "local VLM unavailable"
