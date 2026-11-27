"""Stage 3 conservative ruled-grid extraction tests."""
import pymupdf

from app.ingestion.table_reconstruction import reconstruct_ruled_tables
from app.ingestion.pipeline import DocumentIngestionPipeline


class FakeCellOCR:
    def extract(self, page, clip=None):
        if clip is None:
            return [{"type": "paragraph", "content": "Year Revenue 2024 100 2025 130",
                     "bbox": {"x0": 40, "y0": 40, "x1": 340, "y1": 200},
                     "provenance": ["ocr:fake"]}]
        x = (clip[0] + clip[2]) / 2
        y = (clip[1] + clip[3]) / 2
        col = 0 if x < 200 else 1
        row = 0 if y < 90 else 1 if y < 130 else 2
        values = [["Year", "Revenue"], ["2024", "100"], ["2025", "130"]]
        return [{"content": values[row][col]}]


def scanned_table(tmp_path):
    target = tmp_path / "scanned_grid.pdf"
    with pymupdf.open() as source:
        page = source.new_page(width=400, height=240)
        for x in (50, 200, 350):
            page.draw_line((x, 50), (x, 170), color=(0, 0, 0), width=1)
        for y in (50, 90, 130, 170):
            page.draw_line((50, y), (350, y), color=(0, 0, 0), width=1)
        pix = page.get_pixmap(dpi=180)
        with pymupdf.open() as scan:
            p = scan.new_page(width=400, height=240)
            p.insert_image(p.rect, stream=pix.tobytes("png"))
            scan.save(target)
    return target


def test_ruled_scan_table_rows_and_bbox(tmp_path):
    path = scanned_table(tmp_path)
    with pymupdf.open(path) as doc:
        tables = reconstruct_ruled_tables(doc[0], FakeCellOCR())
    assert len(tables) == 1
    assert tables[0]["metadata"]["rows"] == [["Year", "Revenue"], ["2024", "100"], ["2025", "130"]]
    assert abs(tables[0]["bbox"]["x0"] - 50) < 5
    assert "table:opencv_ruled_grid_v1" in tables[0]["provenance"]


def test_blank_page_has_no_table(tmp_path):
    path = tmp_path / "blank.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.save(path)
    with pymupdf.open(path) as doc:
        assert reconstruct_ruled_tables(doc[0], FakeCellOCR()) == []


def test_scanned_grid_is_table_element_in_pipeline(tmp_path):
    ir = DocumentIngestionPipeline(ocr=FakeCellOCR()).ingest(scanned_table(tmp_path))
    tables = [e for e in ir["elements"] if e["type"] == "table"]
    assert len(tables) == 1
    assert tables[0]["metadata"]["rows"][2] == ["2025", "130"]
    assert tables[0]["page"] == 1
    assert ir["pages"][0]["metadata"]["scan_tables"] == 1
