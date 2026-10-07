import pymupdf

from app.retrieval.chart_resolver import resolve_percentage_from_legend
from app.retrieval.service import HybridRetrievalService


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
