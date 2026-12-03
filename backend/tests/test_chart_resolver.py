import os
from pathlib import Path
import shutil

import pymupdf
import pytest

from app.retrieval import chart_resolver
from app.retrieval.chart_resolver import _ocr_words, resolve_percentage_from_legend
from app.retrieval.service import HybridRetrievalService


@pytest.mark.parametrize("label_present", [True, False])
def test_horizontal_chart_resolves_only_requested_series_and_year(label_present):
    electric, motorcycle = (0.0, 0.7, 0.45), (0.8, 0.2, 0.2)
    with pymupdf.open() as doc:
        page = doc.new_page(width=450, height=250)
        for index, (year, labels) in enumerate([("2023", ("77.000", "65.000")), ("2024", ("97.399", "70.977"))]):
            y = 90 + index * 36
            page.insert_text((25, y), year)
            for x, color, raw in zip((62, 210), (electric, motorcycle), labels):
                page.draw_rect(pymupdf.Rect(x, y - 12, x + 103, y + 4), color=None, fill=color)
                if label_present or year != "2024" or color != electric:
                    page.insert_text((x + 23, y), raw)
        for x, name, color in [(40, "Electric cars", electric), (190, "Electric motorcycles", motorcycle)]:
            page.draw_rect(pymupdf.Rect(x, 177, x + 6, 183), color=None, fill=color)
            page.insert_text((x + 12, 184), name)
        result = chart_resolver.resolve_labeled_horizontal_value(
            page, {"x0": 10, "y0": 50, "x1": 420, "y1": 220}, "2024", "Electric cars",
        )
        if not label_present:
            assert result is None
        else:
            assert result["value"] == "97.399"
            assert 80 < result["bbox"]["x0"] < 100


def test_resolve_percentage_from_legend_matches_marker_color_to_native_value_label(tmp_path):
    target = tmp_path / "chart.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=600, height=320)
        categories = [
            ("Alpha", (0.85, 0.15, 0.15), 70),
            ("Beta", (0.15, 0.65, 0.25), 105),
            ("Gamma", (0.15, 0.35, 0.85), 140),
        ]
        for label, color, y in categories:
            page.draw_rect(
                pymupdf.Rect(40, y - 14, 58, y + 4),
                color=color,
                fill=color,
            )
            page.insert_text((68, y), label, fontsize=12)

        page.insert_text((410, 85), "11%", fontsize=15, color=categories[0][1])
        page.insert_text((410, 145), "22%", fontsize=15, color=categories[1][1])
        page.insert_text((410, 205), "67%", fontsize=15, color=categories[2][1])
        document.save(target)

    label_elements = [
        {
            "element_id": "legend-alpha",
            "type": "paragraph",
            "content": "Alpha",
            "bbox": {"x0": 40, "y0": 54, "x1": 110, "y1": 76},
        },
        {
            "element_id": "legend-beta",
            "type": "paragraph",
            "content": "Beta",
            "bbox": {"x0": 40, "y0": 89, "x1": 105, "y1": 111},
        },
        {
            "element_id": "legend-gamma",
            "type": "paragraph",
            "content": "Gamma",
            "bbox": {"x0": 40, "y0": 124, "x1": 115, "y1": 146},
        },
    ]

    with pymupdf.open(target) as document:
        result = resolve_percentage_from_legend(
            document[0],
            "In the chart, what percentage does Beta represent?",
            label_elements,
            region_bbox={"x0": 20, "y0": 30, "x1": 560, "y1": 240},
        )

    assert result is not None
    assert result["target_text"] == "Beta"
    assert result["value_text"] == "22%"
    assert result["target_label_bbox"] == label_elements[1]["bbox"]
    assert result["value_bbox"]["x0"] >= 400
    assert result["color_match_score"] >= 0.75


def test_resolve_percentage_from_legend_tolerates_short_ocr_prefix_on_label(tmp_path):
    target = tmp_path / "chart-ocr.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=600, height=240)
        color = (0.15, 0.65, 0.25)
        page.draw_rect(
            pymupdf.Rect(40, 91, 58, 109),
            color=color,
            fill=color,
        )
        page.insert_text((68, 105), "GE Beta", fontsize=12)
        page.insert_text((410, 145), "22%", fontsize=15, color=color)
        document.save(target)

    with pymupdf.open(target) as document:
        result = resolve_percentage_from_legend(
            document[0],
            "In the chart, what percentage does Beta represent?",
            [
                {
                    "element_id": "legend-beta",
                    "type": "paragraph",
                    "content": "GE Beta",
                    "bbox": {"x0": 40, "y0": 89, "x1": 120, "y1": 111},
                }
            ],
            region_bbox={"x0": 20, "y0": 30, "x1": 560, "y1": 200},
        )

    assert result is not None
    assert result["target_text"] == "GE Beta"
    assert result["value_text"] == "22%"


def test_ocr_legend_fallback_runs_when_native_chart_title_matches_query(tmp_path, monkeypatch):
    """Matching page titles must not suppress a raster legend's OCR label."""
    target = tmp_path / "raster-legend.pdf"
    green = (0.15, 0.65, 0.25)
    blue = (0.15, 0.35, 0.85)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=280)
        page.insert_text((160, 38), "Revenue share by category", fontsize=16)
        page.draw_rect(pymupdf.Rect(40, 91, 58, 109), fill=green, color=green)
        page.draw_rect(pymupdf.Rect(40, 126, 58, 144), fill=blue, color=blue)
        page.insert_text((400, 145), "22%", fontsize=15, color=green)
        page.insert_text((400, 205), "78%", fontsize=15, color=blue)
        pdf.save(target)

    def raster_words(_page, _region):
        return [{"text": "Beta", "source": "raster_ocr", "bbox": {
            "x0": 68, "y0": 89, "x1": 103, "y1": 110,
        }}]

    monkeypatch.setattr(chart_resolver, "_ocr_words", raster_words)
    with pymupdf.open(target) as pdf:
        result = resolve_percentage_from_legend(
            pdf[0], "In the Revenue share by category chart, what percentage does Beta represent?",
            [{"type": "paragraph", "content": "Revenue share by category",
              "bbox": {"x0": 160, "y0": 19, "x1": 370, "y1": 42}}],
            {"x0": 20, "y0": 10, "x1": 560, "y1": 250},
        )

    assert result is not None
    assert result["target_text"] == "Beta"
    assert result["value_text"] == "22%"
    assert "raster_ocr_legend_label" in result["provenance"]


def test_resolve_percentage_from_legend_returns_none_when_color_match_is_ambiguous(tmp_path):
    target = tmp_path / "chart-ambiguous.pdf"
    marker_color = (0.15, 0.65, 0.25)
    close_colors = [(0.16, 0.64, 0.24), (0.17, 0.63, 0.23)]
    with pymupdf.open() as document:
        page = document.new_page(width=600, height=240)
        page.draw_rect(
            pymupdf.Rect(40, 91, 58, 109),
            color=marker_color,
            fill=marker_color,
        )
        page.insert_text((68, 105), "Beta", fontsize=12)
        page.insert_text((410, 95), "21%", fontsize=15, color=close_colors[0])
        page.insert_text((410, 145), "22%", fontsize=15, color=close_colors[1])
        document.save(target)

    with pymupdf.open(target) as document:
        result = resolve_percentage_from_legend(
            document[0],
            "In the chart, what percentage does Beta represent?",
            [
                {
                    "element_id": "legend-beta",
                    "type": "paragraph",
                    "content": "Beta",
                    "bbox": {"x0": 40, "y0": 89, "x1": 105, "y1": 111},
                }
            ],
            region_bbox={"x0": 20, "y0": 30, "x1": 560, "y1": 200},
        )

    assert result is None


def test_hybrid_retriever_resolves_chart_percentage_from_source_pdf(tmp_path):
    target = tmp_path / "chart-service.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=600, height=320)
        colors = [(0.85, 0.15, 0.15), (0.15, 0.65, 0.25)]
        for label, color, y in [("Alpha", colors[0], 70), ("Beta", colors[1], 105)]:
            page.draw_rect(
                pymupdf.Rect(40, y - 14, 58, y + 4),
                color=color,
                fill=color,
            )
            page.insert_text((68, y), label, fontsize=12)
        page.insert_text((410, 85), "11%", fontsize=15, color=colors[0])
        page.insert_text((410, 145), "22%", fontsize=15, color=colors[1])
        document.save(target)

    class DocumentIndexer:
        documents = {
            "chart-doc": {
                "document_id": "chart-doc",
                "source_path": str(target),
                "pages": [
                    {
                        "number": 1,
                        "width": 600,
                        "height": 320,
                        "elements": [
                            {
                                "element_id": "chart-title",
                                "type": "text",
                                "content": "Share by category",
                                "bbox": {"x0": 200, "y0": 30, "x1": 360, "y1": 50},
                            },
                            {
                                "element_id": "legend-alpha",
                                "type": "paragraph",
                                "content": "Alpha",
                                "bbox": {"x0": 40, "y0": 54, "x1": 110, "y1": 76},
                            },
                            {
                                "element_id": "legend-beta",
                                "type": "paragraph",
                                "content": "Beta",
                                "bbox": {"x0": 40, "y0": 89, "x1": 105, "y1": 111},
                            },
                            {
                                "element_id": "chart-1",
                                "type": "chart",
                                "content": "Share by category",
                                "bbox": {"x0": 20, "y0": 30, "x1": 560, "y1": 220},
                            },
                        ],
                    }
                ],
            }
        }

    result = HybridRetrievalService(DocumentIndexer()).resolve_chart_percentage(
        "chart-doc",
        "In the Share by category chart, what percentage does Beta represent?",
        [
            {
                "evidence_id": "chart-1",
                "document_id": "chart-doc",
                "page": 1,
                "type": "chart",
                "bbox": {"x0": 20, "y0": 30, "x1": 560, "y1": 220},
            }
        ],
    )

    assert result is not None
    assert result["answer"] == "22%"
    assert result["page"] == 1
    assert result["evidence"]["bbox"]["x0"] >= 400
    assert result["evidence"]["provenance"] == [
        "native_pdf_text",
        "raster_legend_marker",
        "legend_color_match",
    ]


def test_hybrid_retriever_uses_ocr_when_document_ir_has_no_text_labels(tmp_path, monkeypatch):
    """A scanned chart page must remain answerable without extracted IR labels."""
    target = tmp_path / "raster-only-legend.pdf"
    color = (.15, .65, .25)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=280)
        page.draw_rect(pymupdf.Rect(40, 91, 58, 109), fill=color, color=color)
        page.insert_text((400, 145), "22%", fontsize=15, color=color)
        pdf.save(target)

    monkeypatch.setattr(chart_resolver, "_ocr_words", lambda _page, _region: [
        {"text": "Beta", "source": "raster_ocr",
         "bbox": {"x0": 68, "y0": 89, "x1": 103, "y1": 110}},
    ])

    class Indexer:
        documents = {"doc": {
            "document_id": "doc", "source_path": str(target),
            "pages": [{"number": 1, "width": 600, "height": 280, "elements": []}],
        }}

    result = HybridRetrievalService(Indexer()).resolve_chart_percentage(
        "doc", "What percentage does Beta represent in the chart?",
        [{"page": 1, "type": "chart", "bbox": {
            "x0": 20, "y0": 20, "x1": 560, "y1": 250,
        }}],
    )

    assert result is not None
    assert result["answer"] == "22%"
    assert "raster_ocr_legend_label" in result["evidence"]["provenance"]


def test_chart_resolver_skips_table_only_question_without_ocr(tmp_path, monkeypatch):
    target = tmp_path / "table-only.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page(width=600, height=280)
        pdf.save(target)

    def should_not_ocr(_page, _region):
        raise AssertionError("A question about tables should not scan chart legends")

    monkeypatch.setattr(chart_resolver, "_ocr_words", should_not_ocr)

    class Indexer:
        documents = {"doc": {
            "document_id": "doc", "source_path": str(target),
            "pages": [{"number": 1, "width": 600, "height": 280, "elements": []}],
        }}

    assert HybridRetrievalService(Indexer()).resolve_chart_percentage(
        "doc", "Trong bảng doanh thu năm 2024, tổng doanh thu là bao nhiêu?",
        [{"page": 1, "type": "table", "bbox": {
            "x0": 20, "y0": 20, "x1": 560, "y1": 250,
        }}],
    ) is None


def test_resolve_year_series_pairs_values_with_axis_years_and_computes_ratio(tmp_path):
    target = tmp_path / "time-series.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=620, height=360)
        page.insert_text((70, 45), "Revenue from 2021-2024", fontsize=16)
        for year, value, x in [(2021, "2.500", 140), (2022, "3.750", 230), (2023, "5.000", 320), (2024, "7.500", 410)]:
            page.insert_text((x, 105), value, fontsize=12)
            page.insert_text((x, 282), str(year), fontsize=12)
            page.draw_rect(pymupdf.Rect(x, 128, x + 34, 258), fill=(.2, .4, .8))
        page.insert_text((12, 160), "7.500", fontsize=12)  # tick/text distractor
        document.save(target)

    with pymupdf.open(target) as document:
        result = resolve_percentage_from_legend(
            document[0], "Revenue chart 2021-2024: what were the values in 2021 and 2024 and how many times did it grow?",
            [{"type": "paragraph", "content": "Revenue from 2021-2024", "bbox": {"x0": 70, "y0": 25, "x1": 290, "y1": 50}}],
            {"x0": 50, "y0": 25, "x1": 510, "y1": 300},
        )
    assert result is not None
    assert "2.500" in result["value_text"]
    assert "7.500" in result["value_text"]
    assert "3,00" in result["value_text"] or "3.00" in result["value_text"]
    assert result["value_bbox"]["x0"] > 100
    with pymupdf.open(target) as document:
        reversed_years = resolve_percentage_from_legend(
            document[0], "Compare the 2024 and 2021 revenue chart values: how many times did it grow?",
            [], {"x0": 50, "y0": 25, "x1": 510, "y1": 300},
        )
    assert reversed_years is not None
    assert reversed_years["calculated_ratio"] == pytest.approx(3.0)
    with pymupdf.open(target) as document:
        for question, expected in (
            ("Theo biểu đồ doanh thu, năm 2021 bằng mấy lần năm 2024?", "0,33 lần"),
            ("Theo biểu đồ doanh thu, năm 2024 tăng bao nhiêu % so với 2021?", "200,00%"),
        ):
            result = resolve_percentage_from_legend(
                document[0], question, [], {"x0": 50, "y0": 25, "x1": 510, "y1": 300},
            )
            assert result is not None
            assert expected in result["value_text"]


@pytest.mark.parametrize("metric, expected", [
    ("Profit", {2021: "10", 2024: "20"}),
    ("Revenue", {2021: "100", 2024: "500"}),
    ("", None),
])
def test_year_series_requires_metric_when_stacked_charts_share_years(tmp_path, metric, expected):
    from app.retrieval.chart_resolver import _resolve_year_series

    target = tmp_path / "stacked-charts.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=620, height=720)
        for title, top, values in [("Revenue", 30, ("100", "500")),
                                   ("Profit", 370, ("10", "20"))]:
            page.insert_text((70, top + 15), title, fontsize=16)
            for x, year, value in zip((140, 350), (2021, 2024), values):
                page.insert_text((x, top + 100), value, fontsize=12)
                page.insert_text((x, top + 260), str(year), fontsize=12)
        pdf.save(target)
    with pymupdf.open(target) as pdf:
        result = _resolve_year_series(
            pdf[0], f"{metric} chart 2021-2024: how many times did it grow?",
            {"x0": 0, "y0": 0, "x1": 620, "y1": 720},
        )
    if expected is None:
        assert result is None
    else:
        assert result is not None
        assert result["value_pairs"] == expected
        assert result["value_bbox"]["y0"] > (400 if metric == "Profit" else 0)
        if metric == "Revenue":
            assert result["value_bbox"]["y1"] < 350


def test_resolve_combined_amount_and_percentage_uses_matched_legend_and_local_pair(tmp_path):
    target = tmp_path / "donut-amount.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=680, height=350)
        colors = {"Telecom": (.15, .35, .85), "Technology": (.95, .55, .05)}
        for name, y in [("Telecom", 90), ("Technology", 125)]:
            page.draw_rect(pymupdf.Rect(425, y - 15, 442, y + 3), color=colors[name], fill=colors[name])
            page.insert_text((452, y), name, fontsize=12)
        page.insert_text((145, 167), "2.750", fontsize=16, color=colors["Telecom"])
        page.insert_text((145, 188), "27,5%", fontsize=11, color=(.5, .5, .5))
        page.insert_text((275, 225), "7.250", fontsize=16, color=colors["Technology"])
        page.insert_text((275, 246), "72,5%", fontsize=11, color=(.5, .5, .5))
        document.save(target)

    with pymupdf.open(target) as document:
        result = resolve_percentage_from_legend(
            document[0], "In the revenue chart, how many USD and what percentage does Telecom contribute?",
            [
                {"type": "paragraph", "content": name, "bbox": {"x0": 425, "y0": y - 16, "x1": 540, "y1": y + 8}}
                for name, y in [("Telecom", 90), ("Technology", 125)]
            ],
            {"x0": 100, "y0": 45, "x1": 575, "y1": 270},
        )
    assert result is not None
    assert "2.750" in result["value_text"]
    assert "27,5%" in result["value_text"]
    assert "7.250" not in result["value_text"]
    assert result["value_bbox"]["x0"] < 220
    assert result["provenance"] == [
        "native_pdf_text", "legend_color_match", "spatial_label_pair",
    ]


@pytest.mark.parametrize("raster_field", ["amount", "percentage"])
def test_combined_chart_provenance_includes_both_value_sources(raster_field, monkeypatch):
    blue = (.15, .35, .85)
    region = {"x0": 100, "y0": 45, "x1": 575, "y1": 270}
    labels = [{"type": "paragraph", "content": "Telecom",
               "bbox": {"x0": 425, "y0": 74, "x1": 540, "y1": 98}}]
    ocr_words = []

    with pymupdf.open() as document:
        page = document.new_page(width=680, height=350)
        page.draw_rect(pymupdf.Rect(425, 75, 442, 93), color=blue, fill=blue)
        page.insert_text((452, 90), "Telecom", fontsize=12)
        for field, text, y, size, color in [
            ("amount", "2.750", 167, 16, blue),
            ("percentage", "27,5%", 188, 11, (.5, .5, .5)),
        ]:
            if field != raster_field:
                page.insert_text((145, y), text, fontsize=size, color=color)
                continue
            with pymupdf.open() as raster:
                source = raster.new_page(width=100, height=30)
                source.insert_text((5, 20), text, fontsize=size, color=color)
                box = source.search_for(text)[0]
                page.insert_image(
                    pymupdf.Rect(140, y - 20, 240, y + 10),
                    stream=source.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png"),
                )
                ocr_words.append({"text": text, "source": "raster_ocr", "bbox": {
                    "x0": box.x0 + 140, "y0": box.y0 + y - 20,
                    "x1": box.x1 + 140, "y1": box.y1 + y - 20,
                }})
        monkeypatch.setattr(chart_resolver, "_ocr_words", lambda _page, _region: ocr_words)
        result = resolve_percentage_from_legend(
            page, "How many USD and what percentage does Telecom represent?", labels, region,
        )

    assert result is not None
    assert result["amount_text"] == "2.750"
    assert result["percentage_text"] == "27,5%"
    expected_sources = ["raster_ocr", "native_pdf_text"] if raster_field == "amount" else [
        "native_pdf_text", "raster_ocr",
    ]
    assert result["provenance"] == expected_sources + ["legend_color_match", "spatial_label_pair"]
    evidence_field = "amount_bbox" if raster_field == "amount" else "percentage_bbox"
    assert result[evidence_field] == ocr_words[0]["bbox"]


@pytest.mark.skipif(not shutil.which("tesseract"), reason="requires Tesseract OCR")
def test_amount_ocr_recovers_raster_number_and_pairs_with_native_percent(tmp_path):
    blue, orange = (.12, .32, .82), (.92, .54, .12)
    with pymupdf.open() as raster:
        source = raster.new_page(width=170, height=42)
        source.insert_text((10, 29), "4.250", fontsize=26, color=blue)
        raster_number = source.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png")

    path = tmp_path / "raster-amount.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=680, height=360)
        page.draw_rect(pymupdf.Rect(425, 75, 442, 93), fill=blue, color=blue)
        page.insert_text((452, 90), "Telecom", fontsize=12)
        page.draw_rect(pymupdf.Rect(425, 110, 442, 128), fill=orange, color=orange)
        page.insert_text((452, 125), "Technology", fontsize=12)
        page.insert_image(pymupdf.Rect(130, 151, 300, 193), stream=raster_number)
        page.insert_text((140, 213), "42,5%", fontsize=13, color=(.5, .5, .5))
        page.insert_text((280, 253), "5.750", fontsize=16, color=orange)
        page.insert_text((280, 276), "57,5%", fontsize=12, color=(.5, .5, .5))
        pdf.save(path)

    with pymupdf.open(path) as pdf:
        result = resolve_percentage_from_legend(
            pdf[0], "How many USD and what percentage does Telecom represent?",
            [{"type": "paragraph", "content": "Telecom",
              "bbox": {"x0": 425, "y0": 73, "x1": 540, "y1": 97}}],
            {"x0": 100, "y0": 55, "x1": 565, "y1": 310},
        )
    assert result is not None
    assert result["amount_text"] == "4.250"
    assert result["percentage_text"] == "42,5%"
    assert "5.750" not in result["value_text"]
    assert result["provenance"][0] == "raster_ocr"


def test_real_pdf_chart_reasoning_preserves_all_three_fpt_cases():
    """Opt-in corpus regression: chart labels use native text and raster OCR."""
    fixture_path = os.environ.get("FPT_REPORT_PDF")
    if not fixture_path:
        pytest.skip("Set FPT_REPORT_PDF to opt in to the real-report regression")
    source = Path(fixture_path)
    if not source.is_file():
        pytest.fail("FPT_REPORT_PDF does not point to an installed report")

    full_page = {"x0": 0, "y0": 0, "x1": 1920, "y1": 1080}
    with pymupdf.open(source) as pdf:
        report = pdf[52]
        logistic = next(word for word in _ocr_words(report, full_page)
                        if word["text"].casefold() == "logistic")
        logistic_label = [{"type": "paragraph", "content": "Logistic", "bbox": logistic["bbox"]}]
        # Real Document IR does not contain this raster legend label.
        raster_only = resolve_percentage_from_legend(
            report, "Trong biểu đồ tỷ trọng doanh thu theo ngành, Logistic chiếm bao nhiêu phần trăm?",
            [{"type": "paragraph", "content": "Tỷ trọng doanh thu theo ngành",
              "bbox": {"x0": 1000, "y0": 110, "x1": 1320, "y1": 150}}],
            full_page,
        )
        assert raster_only is not None and raster_only["value_text"] == "15,7%"
        assert "raster_ocr_legend_label" in raster_only["provenance"]
        part = resolve_percentage_from_legend(
            report, "Trong biểu đồ tỷ trọng doanh thu theo ngành, Logistic chiếm bao nhiêu phần trăm?",
            logistic_label, full_page,
        )
        assert part is not None and part["value_text"] == "15,7%"
        assert part["value_bbox"]["x0"] > logistic["bbox"]["x0"]
        # The retrieval candidate only sees the legend; the PDF panel
        # boundary must recover the corresponding value farther to its right.
        clipped = resolve_percentage_from_legend(
            report, "Logistic chiếm bao nhiêu phần trăm?", logistic_label,
            {"x0": 1180, "y0": 100, "x1": 1330, "y1": 250},
        )
        assert clipped is not None and clipped["value_text"] == part["value_text"]

        growth = resolve_percentage_from_legend(
            report, "Biểu đồ doanh thu Dịch vụ chuyển đổi số giai đoạn 2020–2024 cho thấy doanh thu năm 2020 và 2024 là bao nhiêu, tăng khoảng bao nhiêu lần?",
            [], full_page,
        )
        assert growth is not None
        assert growth["value_pairs"] == {2020: "3.219", 2024: "14.340"}
        assert growth["calculated_ratio"] == pytest.approx(14340 / 3219)
        assert "4,45 lần" in growth["value_text"]
        assert "raster_ocr_year_axis" in growth["provenance"]
        assert growth["value_bboxes"][2020]["x0"] < growth["value_bboxes"][2024]["x0"]

        telecom_page = pdf[50]
        labels = telecom_page.search_for("Khối Viễn thông")
        legend_box = next(box for box in labels if 300 < box.y0 < 430 and box.x0 < 1150)
        telecom = resolve_percentage_from_legend(
            telecom_page,
            "Biểu đồ cơ cấu doanh thu theo khối cho biết Khối Viễn thông đóng góp bao nhiêu tỷ VNĐ và bao nhiêu phần trăm doanh thu năm 2024?",
            [{"type": "paragraph", "content": "Khối Viễn thông", "bbox": {
                "x0": legend_box.x0, "y0": legend_box.y0, "x1": legend_box.x1, "y1": legend_box.y1,
            }}], full_page,
        )
        assert telecom is not None
        assert telecom["amount_text"] == "17.610"
        assert telecom["percentage_text"] == "28,0%"
        assert telecom["provenance"][0] == "raster_ocr"
        assert telecom["amount_bbox"]["y1"] < telecom["percentage_bbox"]["y0"]
        cropped_telecom = resolve_percentage_from_legend(
            telecom_page,
            "Khối Viễn thông đóng góp bao nhiêu tỷ VNĐ và bao nhiêu phần trăm?",
            [{"type": "paragraph", "content": "Khối Viễn thông", "bbox": {
                "x0": legend_box.x0, "y0": legend_box.y0,
                "x1": legend_box.x1, "y1": legend_box.y1,
            }}], {"x0": 855, "y0": 315, "x1": 1050, "y1": 430},
        )
        assert cropped_telecom is not None
        assert cropped_telecom["value_text"] == telecom["value_text"]

        # The retrieval adapter must preserve a complete answer and the
        # numerical evidence box even when the incoming crop is a full page.
        class Indexer:
            documents = {"fpt": {
                "source_path": str(source),
                "pages": [
                    {"number": 51, "width": 1920, "height": 1080,
                     "elements": [{"type": "paragraph", "content": "Khối Viễn thông",
                                   "bbox": {"x0": legend_box.x0, "y0": legend_box.y0,
                                            "x1": legend_box.x1, "y1": legend_box.y1}}]},
                    {"number": 53, "width": 1920, "height": 1080,
                     "elements": logistic_label + [{"type": "paragraph",
                                                    "content": "Doanh thu Dịch vụ chuyển đổi số",
                                                    "bbox": full_page}]},
                ],
            }}

        service = HybridRetrievalService(Indexer())
        cases = [
            (51, "Khối Viễn thông đóng góp bao nhiêu tỷ VNĐ và bao nhiêu phần trăm doanh thu?", "17.610", "28,0%"),
            (53, "Trong biểu đồ tỷ trọng doanh thu, Logistic chiếm bao nhiêu phần trăm?", "15,7%", None),
            (53, "Biểu đồ Dịch vụ chuyển đổi số giai đoạn 2020–2024 tăng bao nhiêu lần?", "3.219", "14.340"),
        ]
        for page_number, question, first, second in cases:
            answer = service.resolve_chart_percentage(
                "fpt", question, [{"page": page_number, "type": "chart", "bbox": full_page}],
            )
            assert answer is not None
            assert answer["page"] == page_number
            assert first in answer["answer"]
            assert second is None or second in answer["answer"]
            assert answer["evidence"]["bbox"] == answer["proof"]["value_bbox"]
