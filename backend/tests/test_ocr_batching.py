from app.ingestion.pipeline import DocumentIngestionPipeline
from app.ingestion.ocr import TesseractOCR
import app.ingestion.pipeline as ingestion
import pymupdf
import pytest
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from types import SimpleNamespace


def test_complex_page_batches_many_regions_into_one_full_page_ocr(sample_native_pdf, monkeypatch):
    monkeypatch.setattr(ingestion, 'extract_native', lambda page: [
        {'type': 'figure', 'content': '', 'bbox': {'x0': 0, 'y0': n * 10, 'x1': 50, 'y1': n * 10 + 8}}
        for n in range(9)
    ])
    calls = []

    class OCR:
        def extract(self, page, clip=None):
            calls.append(clip)
            return [{'type': 'paragraph', 'content': 'Readable content', 'provenance': ['ocr:test'],
                     'bbox': {'x0': 0, 'y0': 0, 'x1': 50, 'y1': 8}}]

    result = DocumentIngestionPipeline(OCR()).ingest(sample_native_pdf)
    assert calls == [None]
    assert len([e for e in result['elements'] if e['type'] == 'figure']) == 9


def test_complex_page_does_not_ocr_thin_decorative_image(sample_native_pdf, monkeypatch):
    monkeypatch.setattr(ingestion, 'extract_native', lambda page: [
        {'type': 'figure', 'content': '', 'bbox': {'x0': 0, 'y0': 20, 'x1': 300, 'y1': 20.5}}
    ])

    class OCR:
        def extract(self, page, clip=None):
            raise AssertionError('A half-point strip cannot contain readable text')

    result = DocumentIngestionPipeline(OCR()).ingest(sample_native_pdf)
    assert result['metadata']['processing_status'] == 'ready'
    assert result['pages'][0]['metadata']['ocr_required'] is False
    assert len(result['elements']) == 1


def test_complex_page_batches_regions_and_preserves_success_when_one_fails(sample_native_pdf, monkeypatch):
    boxes = [{'x0': 10, 'y0': y, 'x1': 100, 'y1': y + 50} for y in (100, 200, 300)]
    monkeypatch.setattr(ingestion, 'extract_native', lambda page: [
        {'type': 'figure', 'content': '', 'bbox': bbox} for bbox in boxes
    ])

    class BatchOCR:
        def extract(self, page, clip=None):
            raise AssertionError('Multiple regions should use the batch interface')

        def extract_many(self, page, clips):
            assert clips == [tuple(bbox[k] for k in ('x0', 'y0', 'x1', 'y1')) for bbox in boxes]
            return [
                [{'type': 'paragraph', 'content': 'First chart 130', 'bbox': boxes[0],
                  'provenance': ['ocr:test']}],
                RuntimeError('Middle chart OCR failure'),
                [{'type': 'paragraph', 'content': 'Last chart 250', 'bbox': boxes[2],
                  'provenance': ['ocr:test']}],
            ]

    result = DocumentIngestionPipeline(BatchOCR()).ingest(sample_native_pdf)
    assert result['metadata']['processing_status'] == 'partial'
    assert result['pages'][0]['metadata']['ocr_applied'] is True
    assert result['pages'][0]['metadata']['ocr_error'] == 'Middle chart OCR failure'
    paragraphs = [e for e in result['elements'] if e['type'] == 'paragraph']
    assert [e['content'] for e in paragraphs] == ['First chart 130', 'Last chart 250']
    assert [e['bbox'] for e in paragraphs] == [boxes[0], boxes[2]]


def test_real_parallel_regions_match_serial_ocr_and_coordinates(tmp_path):
    executable = shutil.which('tesseract') or r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    from pathlib import Path
    if not Path(executable).is_file():
        pytest.skip('Tesseract is not installed')

    pdf_path = tmp_path / 'two-embedded-charts.pdf'
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=600)
        page.insert_text((40, 40), 'Annual report')
        clips = [(40, 100, 390, 220), (40, 300, 390, 420)]
        for clip, content in zip(clips, ('Revenue 2025 is 130', 'Growth 2026 is 250')):
            with pymupdf.open() as source:
                chart = source.new_page(width=350, height=120)
                chart.insert_text((20, 55), content, fontsize=22)
                page.insert_image(pymupdf.Rect(clip), stream=chart.get_pixmap(dpi=180).tobytes('png'))
        doc.save(pdf_path)

    with pymupdf.open(pdf_path) as doc:
        ocr = TesseractOCR('eng', executable)
        page = doc[0]
        serial = [ocr.extract(page, clip=clip) for clip in clips]
        parallel = ocr.extract_many(page, clips)
    assert parallel == serial
    assert '130' in ' '.join(e['content'] for e in parallel[0])
    assert '250' in ' '.join(e['content'] for e in parallel[1])
    assert 40 <= parallel[0][0]['bbox']['x0'] < 390
    assert 300 <= parallel[1][0]['bbox']['y0'] < 420


def test_ocr_bounds_temporary_crops_and_concurrent_processes_across_uploads(monkeypatch):
    import app.ingestion.ocr as ocr_module

    guard = Lock()
    active = 0
    max_active = 0
    max_crops = 0

    class FakePixmap:
        x = 0
        y = 0

        def save(self, target):
            Path(target).write_bytes(b'fake-png')

    class FakePage:
        rect = pymupdf.Rect(0, 0, 300, 300)

        def get_pixmap(self, **kwargs):
            return FakePixmap()

    def fake_run(command, **kwargs):
        nonlocal active, max_active, max_crops
        image_path = Path(command[1])
        assert image_path.is_file()
        with guard:
            active += 1
            max_active = max(max_active, active)
            max_crops = max(max_crops, len(list(image_path.parent.glob('region-*.png'))))
        try:
            time.sleep(0.02)
            return SimpleNamespace(stdout='')
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(ocr_module.subprocess, 'run', fake_run)

    def run_upload():
        provider = TesseractOCR('eng')
        provider._languages_checked = True
        return provider.extract_many(FakePage(), [None] * 5)

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: run_upload(), range(3)))

    assert all(result == [[]] * 5 for result in results)
    assert max_active == 2
    assert max_crops <= 2
