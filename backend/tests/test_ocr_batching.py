from app.ingestion.pipeline import DocumentIngestionPipeline
import app.ingestion.pipeline as ingestion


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
