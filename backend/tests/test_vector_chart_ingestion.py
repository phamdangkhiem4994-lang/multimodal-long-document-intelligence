import pymupdf

from app.ingestion.pipeline import DocumentIngestionPipeline
from app.ingestion.vector_charts import extract_vector_charts


def _horizontal_chart(page, x, y, title):
    page.insert_text((x, y), title, fontsize=15)
    page.insert_text((x, y + 18), "(millions)", fontsize=10)
    for index, (first, second) in enumerate(((45, 35), (70, 40), (90, 50))):
        top = y + 42 + 30 * index
        start = x + 32
        page.draw_rect((start, top, start + first, top + 13),
                       color=None, fill=(0.3, 0.5, 0.7))
        page.draw_rect((start + first, top, start + first + second, top + 13),
                       color=None, fill=(0.7, 0.8, 0.9))
        page.insert_text((x, top + 10), str(2022 + index), fontsize=10)
        page.insert_text((start + 4, top + 10), str(first), fontsize=10)
        page.insert_text((start + first + 4, top + 10), str(second), fontsize=10)
        page.insert_text((start + first + second + 5, top + 10), str(first + second), fontsize=10)
    page.insert_text((x + 32, y + 135), "Domestic", fontsize=10)
    page.insert_text((x + 95, y + 135), "International", fontsize=10)


def test_vector_charts_group_fragmented_labels_and_keep_panels_separate(tmp_path):
    target = tmp_path / "vector-panels.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=620, height=450)
        page.insert_text((30, 25), "Annual overview", fontsize=20)
        for x, y, title in ((30, 95, "Revenue"), (340, 95, "Assets"),
                            (30, 290, "Vehicle sales"), (340, 290, "Hotel stays")):
            _horizontal_chart(page, x, y, title)
        doc.save(target)

    ir = DocumentIngestionPipeline().ingest(target)
    charts = [e for e in ir["elements"] if e["type"] == "chart"]
    assert ir["metadata"]["processing_status"] == "ready"
    assert len(charts) == 4
    assert not any(e["type"] == "figure" for e in ir["elements"])
    titles = {"Revenue", "Assets", "Vehicle sales", "Hotel stays"}
    assert {e["content"].splitlines()[0] for e in charts} == titles
    for chart in charts:
        title = chart["content"].splitlines()[0]
        assert all(other not in chart["content"] for other in titles - {title})
        assert "2022 45 35 80" in chart["content"]
        assert "2024 90 50 140" in chart["content"]
        assert "Domestic International" in chart["content"]
        assert "Annual overview" not in chart["content"]
        assert chart["page"] == 1 and chart["element_id"]
        assert "visual:vector_bar_chart_region" in chart["provenance"]
        assert chart in ir["pages"][0]["elements"]
    boxes = [pymupdf.Rect(*(e["bbox"][k] for k in ("x0", "y0", "x1", "y1"))) for e in charts]
    assert all(not a.intersects(b) for i, a in enumerate(boxes) for b in boxes[i + 1:])


def test_vertical_vector_bars_have_native_text_and_visual_region():
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=350)
        page.insert_text((90, 75), "Production", fontsize=15)
        for index, height in enumerate((80, 105, 140)):
            x = 90 + index * 36
            page.draw_rect((x, 240 - height, x + 15, 240), color=None, fill=(0.2, 0.4, 0.6))
            page.insert_text((x, 235 - height), str(height), fontsize=10)
            page.insert_text((x, 255), str(2022 + index), fontsize=10)
        charts = extract_vector_charts(page)
        assert len(charts) == 1
        assert "Production" in charts[0]["content"]
        assert "2022 2023 2024" in charts[0]["content"]


def test_uniform_table_shading_and_unlabeled_bars_are_not_charts():
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=350)
        page.insert_text((30, 50), "Table heading")
        page.insert_text((330, 50), "Decorative panel")
        for index in range(4):
            top = 80 + index * 27
            page.draw_rect((30, top, 230, top + 15), color=None, fill=(0.8, 0.8, 0.8))
            page.insert_text((40, top + 11), str(index + 1), fontsize=10)
            page.draw_rect((330, top, 400 + index * 20, top + 15),
                           color=None, fill=(0.2, 0.4, 0.6))
        assert extract_vector_charts(page) == []
