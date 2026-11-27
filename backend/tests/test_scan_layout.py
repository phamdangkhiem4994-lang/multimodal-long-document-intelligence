from app.ingestion.scan_layout import analyze_scan_layout
from app.ingestion.pipeline import DocumentIngestionPipeline
import pymupdf


def element(content, x0, y0, x1, y1):
    return {"type": "paragraph", "content": content,
            "bbox": {"x0": x0, "y0": y0, "x1": x1, "y1": y1},
            "metadata": {"confidence": .91}, "provenance": ["ocr:test"]}


def test_scanned_heading_caption_and_provenance():
    original = [element("1. Kết quả kinh doanh", 30, 20, 210, 42),
                element("Doanh thu tăng trong năm.", 30, 60, 230, 82),
                element("Bảng 1. Doanh thu", 30, 100, 180, 120)]
    result = analyze_scan_layout(original, 600)
    assert [e["type"] for e in result] == ["heading", "paragraph", "caption"]
    assert [e["metadata"]["reading_order"] for e in result] == [0, 1, 2]
    assert all("ocr:test" in e["provenance"] for e in result)
    assert original[0]["type"] == "paragraph"


def test_two_column_reading_order():
    items = [element("L1", 30, 50, 230, 70),
             element("R1", 340, 55, 550, 75),
             element("L2", 30, 100, 230, 120),
             element("R2", 340, 105, 550, 125)]
    result = analyze_scan_layout(items, 600)
    assert [x["content"] for x in result] == ["L1", "L2", "R1", "R2"]


def test_scan_layout_integrated_in_pipeline(tmp_path):
    path = tmp_path / "scan.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(path)

    class FakeOCR:
        def extract(self, page, clip=None):
            return [element("1. Results", 40, 30, 160, 50),
                    element("Table 1. Revenue", 40, 60, 190, 80)]

    ir = DocumentIngestionPipeline(ocr=FakeOCR()).ingest(path)
    assert [x["type"] for x in ir["elements"]] == ["heading", "caption"]
    assert ir["sections"][0]["title"] == "1. Results"
    assert ir["elements"][1]["metadata"]["reading_order"] == 1
