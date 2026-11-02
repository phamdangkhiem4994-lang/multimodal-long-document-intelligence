import pymupdf
import pytest
import shutil
from pathlib import Path
from app.ingestion.ocr import TesseractOCR

from app.ingestion.pipeline import DocumentIngestionPipeline
from app.indexing.indexer import HierarchicalIndexer
from app.query.pipeline import QueryPipeline
from app.retrieval.service import HybridRetrievalService


class RecordedOCR:
    def __init__(self, fail=False):
        self.pages = []
        self.fail = fail

    def extract(self, page, clip=None):
        self.pages.append(page.number)
        if self.fail:
            raise RuntimeError("OCR unavailable")
        return [{"content": "Doanh thu 2025 la 130", "type": "paragraph",
                 "bbox": {"x0": 10, "y0": 10, "x1": 200, "y1": 40},
                 "provenance": ["ocr:test"], "metadata": {"confidence": 0.9}}]


def hybrid_pdf(tmp_path):
    target = tmp_path / "hybrid.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "Management discussion")
        doc.new_page()
        doc.save(target)
    return target


def test_routes_only_missing_text_pages_to_ocr_and_queries_result(tmp_path):
    ocr = RecordedOCR()
    ir = DocumentIngestionPipeline(ocr=ocr).ingest(hybrid_pdf(tmp_path))
    assert ocr.pages == [1]
    assert ir["pages"][1]["metadata"]["ocr_applied"] is True
    indexer = HierarchicalIndexer()
    indexer.index(ir)
    answer = QueryPipeline(HybridRetrievalService(indexer)).run("Doanh thu 130")
    assert answer["pages"] == [2]
    assert answer["evidence"][0]["bbox"]["x0"] == 10


def test_ocr_failure_preserves_other_pages_and_reports_partial(tmp_path):
    ir = DocumentIngestionPipeline(ocr=RecordedOCR(fail=True)).ingest(hybrid_pdf(tmp_path))
    assert ir["metadata"]["processing_status"] == "partial"
    assert ir["pages"][1]["metadata"]["ocr_error"] == "OCR unavailable"
    assert "Management discussion" in ir["elements"][0]["content"]


def test_native_headings_captions_and_ruled_table_are_extracted(tmp_path):
    target = tmp_path / "layout.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 50), "1. Results", fontsize=20)
        page.insert_text((50, 80), "Results show increased revenue.", fontsize=11)
        page.insert_text((50, 105), "Table 1. Revenue", fontsize=10)
        for x in (50, 200, 350):
            page.draw_line((x, 120), (x, 210))
        for y in (120, 150, 180, 210):
            page.draw_line((50, y), (350, y))
        for x, y, text in [(60, 140, "Year"), (210, 140, "Revenue"),
                           (60, 170, "2024"), (210, 170, "100"),
                           (60, 200, "2025"), (210, 200, "130")]:
            page.insert_text((x, y), text, fontsize=11)
        doc.save(target)
    ir = DocumentIngestionPipeline().ingest(target)
    assert any(e["type"] == "heading" for e in ir["elements"])
    table = next(e for e in ir["elements"] if e["type"] == "table")
    assert table["metadata"]["rows"][2] == ["2025", "130"]
    assert "2025" in table["content"] and "130" in table["content"]
    assert any(e["type"] == "caption" for e in ir["elements"])


def test_vector_equations_with_numbered_labels_have_visual_formula_evidence(tmp_path):
    """A drawn equation may be visible even when the PDF text layer omits it."""
    target = tmp_path / "vector-formulas.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=600)
        page.insert_text((65, 90), "Evaluation metrics")
        for y, name, number in ((170, "Precision:", "(2)"), (275, "F1-score:", "(4)")):
            page.insert_text((70, y), name)
            page.insert_text((495, y), number)
            # Draw a fraction where the text layer contains no formula glyphs.
            page.draw_line((230, y - 5), (400, y - 5), color=(0, 0, 0))
            page.draw_rect(pymupdf.Rect(270, y - 27, 290, y - 14))
            page.draw_rect(pymupdf.Rect(270, y + 3, 290, y + 16))
        doc.save(target)

    ir = DocumentIngestionPipeline().ingest(target)
    formulas = [item for item in ir["elements"] if item["type"] == "formula"]
    assert len(formulas) == 2
    assert {item["content"] for item in formulas} == {"Precision: (2)", "F1-score: (4)"}
    assert all("visual:vector_formula_region" in item["provenance"] for item in formulas)
    assert all(item["element_id"] and item["page"] == 1 for item in formulas)
    assert formulas[0]["bbox"]["x0"] < 230 < formulas[0]["bbox"]["x1"]
    assert formulas[0]["bbox"]["y0"] < 150 < formulas[0]["bbox"]["y1"]
    assert formulas[0]["bbox"]["y1"] < formulas[1]["bbox"]["y0"]

    # The evidence must also survive indexing and remain retrievable by name.
    indexer = HierarchicalIndexer()
    indexer.index(ir)
    matches = HybridRetrievalService(indexer).search(
        "Công thức F1-score được viết thế nào?",
        top_k=5,
        document_id=ir["document_id"],
    ).evidence
    assert any(item["evidence_id"] == formulas[1]["element_id"]
               and item["bbox"] == formulas[1]["bbox"] for item in matches)


def test_numbered_prose_without_vector_math_is_not_detected_as_formula(tmp_path):
    target = tmp_path / "prose.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=400)
        page.insert_text((70, 100), "Note:")
        page.insert_text((500, 100), "(4)")
        page.insert_text((70, 150), "Section notes and numbered references")
        doc.save(target)

    ir = DocumentIngestionPipeline().ingest(target)
    assert all(element["type"] != "formula" for element in ir["elements"])


def test_numbered_formula_with_single_fraction_bar_and_offset_label(tmp_path):
    """A fraction bar is sometimes the only get_drawings() item in a PDF equation."""
    target = tmp_path / "native-fraction.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=400)
        page.insert_text((70, 170), "F1-score:")
        page.insert_text((495, 189), "(4)")
        page.draw_line((270, 184), (312, 184))
        doc.save(target)

    ir = DocumentIngestionPipeline().ingest(target)
    formulas = [item for item in ir["elements"] if item["type"] == "formula"]
    assert len(formulas) == 1
    assert formulas[0]["content"] == "F1-score: (4)"
    assert formulas[0]["bbox"]["x0"] <= 70
    assert formulas[0]["bbox"]["x1"] >= 495
    assert formulas[0]["bbox"]["y1"] >= 189


def test_close_numbered_formulas_exclude_previous_fraction_and_following_prose(tmp_path):
    """A formula crop must isolate neighboring equations in a dense paper."""
    target = tmp_path / "close-formulas.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=450)
        for y, label, number in (
            (206, "Precision:", "(2)"),
            (244, "Recall:", "(3)"),
            (282, "F1-score:", "(4)"),
        ):
            page.insert_text((106, y), label)
            page.insert_text((503, y + 19), number)
            page.draw_line((275, y + 14), (316, y + 14))
            page.draw_rect(pymupdf.Rect(281, y - 3, 297, y + 7))
            page.draw_rect(pymupdf.Rect(282, y + 17, 297, y + 22))
        page.insert_text((99, 318), "Following body text should be excluded.")
        doc.save(target)

    with pymupdf.open(target) as doc:
        from app.ingestion.layout import extract_vector_formulas

        items = extract_vector_formulas(doc[0])
    assert len(items) == 3
    f1 = next(item for item in items if item["content"] == "F1-score: (4)")
    assert f1["bbox"]["y0"] > 260  # Prior Recall fraction at y=258.
    assert f1["bbox"]["y1"] < 306  # Body text starts above y=307.


def test_full_width_rule_near_numbered_prose_is_not_fraction(tmp_path):
    target = tmp_path / "ruled-prose.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=400)
        page.insert_text((70, 170), "Note:")
        page.insert_text((495, 189), "(4)")
        page.draw_line((70, 184), (495, 184))
        doc.save(target)
    ir = DocumentIngestionPipeline().ingest(target)
    assert all(item["type"] != "formula" for item in ir["elements"])


def test_chart_caption_promotes_linked_image_region_to_chart(tmp_path):
    with pymupdf.open() as source:
        page = source.new_page(width=220, height=140)
        page.draw_line((20, 110), (80, 40))
        page.draw_line((80, 40), (150, 80))
        png = page.get_pixmap().tobytes("png")

    target = tmp_path / "chart.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=400)
        page.insert_text((50, 50), "Results")
        page.insert_image(pymupdf.Rect(50, 100, 350, 280), stream=png)
        page.insert_text((60, 310), "Chart 1. Revenue trend", fontsize=10)
        doc.save(target)

    ir = DocumentIngestionPipeline(ocr=RecordedOCR()).ingest(target)
    chart = next(e for e in ir["elements"] if e["type"] == "chart")

    assert chart["caption"] == "Chart 1. Revenue trend"
    assert any(
        relation["type"] == "caption_of" and relation["target_id"] == chart["element_id"]
        for relation in ir["relations"]
    )


def test_real_tesseract_scan_coordinates_and_query(tmp_path):
    executable = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if not executable.exists():
        found = shutil.which("tesseract")
        if not found:
            pytest.skip("Tesseract not installed")
        executable = Path(found)
    with pymupdf.open() as native:
        page = native.new_page()
        page.insert_text((72, 100), "Revenue 2025 is 130 million", fontsize=22)
        pix = page.get_pixmap(dpi=180)
        with pymupdf.open() as scan:
            scanned = scan.new_page(width=page.rect.width, height=page.rect.height)
            scanned.insert_image(scanned.rect, stream=pix.tobytes("png"))
            target = tmp_path / "scanned.pdf"
            scan.save(target)
    ir = DocumentIngestionPipeline(ocr=TesseractOCR("eng", executable)).ingest(target)
    assert ir["metadata"]["processing_status"] == "ready"
    text = next(e for e in ir["elements"] if "130" in e["content"])
    assert text["bbox"]["x0"] == pytest.approx(72, abs=5)
    assert 70 < text["bbox"]["y0"] < 105
    assert text["metadata"]["confidence"] > 0
    indexer = HierarchicalIndexer()
    indexer.index(ir)
    answer = QueryPipeline(HybridRetrievalService(indexer)).run("Revenue 130")
    assert "130" in answer["answer"]


def test_api_reports_incomplete_scan_instead_of_ready(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app.api import main
    main.reset_index()
    monkeypatch.setattr(main.settings, "ocr_provider", "noop")
    response = TestClient(main.app).post(
        "/ingest-and-index", json={"path": str(hybrid_pdf(tmp_path))}
    )
    assert response.status_code == 200
    assert response.json()["status"] == "partial"
    assert response.json()["warnings"][0]["page"] == 2


def test_native_page_image_region_is_ocr_queriable(tmp_path):
    with pymupdf.open() as source:
        page = source.new_page()
        page.insert_text((30, 60), "Chart revenue 130")
        png = page.get_pixmap().tobytes("png")
    target = tmp_path / "region.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 40), "Annual report")
        page.insert_image(pymupdf.Rect(50, 100, 400, 500), stream=png)
        doc.save(target)
    ir = DocumentIngestionPipeline(ocr=RecordedOCR()).ingest(target)
    assert ir["pages"][0]["metadata"]["route"] == "complex"
    assert ir["pages"][0]["metadata"]["ocr_applied"]
    assert any("130" in e["content"] for e in ir["elements"])


def test_real_vietnamese_ocr_and_cropped_pdf_coordinates(tmp_path):
    executable = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    tessdata = Path(__file__).resolve().parents[2] / "data" / "ocr" / "tessdata"
    font = Path(r"C:\Windows\Fonts\arial.ttf")
    if not executable.exists() or not (tessdata / "vie.traineddata").exists() or not font.exists():
        pytest.skip("Local Vietnamese OCR integration resources unavailable")
    copied = tmp_path / "model files"
    copied.mkdir()
    for name in ("vie.traineddata", "eng.traineddata"):
        shutil.copyfile(tessdata / name, copied / name)
    with pymupdf.open() as native:
        page = native.new_page()
        page.insert_font(fontname="vn", fontfile=str(font))
        page.insert_text((72, 110), "Doanh thu tăng trưởng đạt 130 tỷ đồng.",
                         fontsize=22, fontname="vn")
        png = page.get_pixmap(dpi=180).tobytes("png")
        with pymupdf.open() as scan:
            scanned = scan.new_page()
            scanned.insert_image(scanned.rect, stream=png)
            ocr = TesseractOCR("vie+eng", executable, tessdata_dir=copied)
            result = ocr.extract(scanned, clip=(50, 60, 560, 150))
            text = next(e for e in result if "130" in e["content"])
            assert "tăng trưởng" in text["content"]
            assert "đồng" in text["content"]
            assert text["bbox"]["x0"] == pytest.approx(72, abs=5)
            assert 85 < text["bbox"]["y0"] < 110
            target = tmp_path / "tieng-viet.pdf"
            scan.save(target)
    ir = DocumentIngestionPipeline(ocr=ocr).ingest(target)
    indexer = HierarchicalIndexer()
    indexer.index(ir)
    answer = QueryPipeline(HybridRetrievalService(indexer)).run("tăng trưởng 130")
    assert "tăng trưởng" in answer["answer"]
    assert answer["pages"] == [1]
