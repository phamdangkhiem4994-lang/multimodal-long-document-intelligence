import pymupdf
from fastapi.testclient import TestClient
from app.api import main
from app.models.document import DocumentIR


def test_ingestion_uses_shared_document_contract(sample_heading_pdf):
    response = TestClient(main.app).post('/ingest', json={'path': str(sample_heading_pdf)})
    assert response.status_code == 200
    ir = DocumentIR.model_validate(response.json())
    assert ir.page_count == 2
    assert ir.source_path == str(sample_heading_pdf.resolve())


def test_library_page_and_pdf_are_available_after_upload(sample_native_pdf, tmp_path, monkeypatch):
    main.reset_index()
    monkeypatch.setattr(main, 'upload_dir', tmp_path / 'uploads')
    client = TestClient(main.app)
    upload = client.post('/documents', files={'file': ('report.pdf', sample_native_pdf.read_bytes(), 'application/pdf')})
    identity = upload.json()['document_id']
    library = client.get('/documents').json()
    assert library[0]['document_id'] == identity
    assert client.get(f'/documents/{identity}/status').json()['status'] == 'ready'
    assert client.get(f'/documents/{identity}/pages/1').json()['width'] > 0
    assert client.get(f'/documents/{identity}/pages/1/image').headers['content-type'] == 'image/png'
    assert client.get(f'/documents/{identity}/file').content.startswith(b'%PDF')
    binary = client.get(f'/documents/{identity}/pdf-data')
    assert binary.headers['content-type'] == 'application/octet-stream'
    assert binary.content.startswith(b'%PDF')
    assert client.get(f'/documents/{identity}/outline').json() == {'source': None, 'entries': []}
    assert client.get(f'/documents/{identity}/pages/999').status_code == 404


def test_reader_outline_preserves_nested_pdf_bookmarks(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'upload_dir', tmp_path / 'uploads')
    client = TestClient(main.app)
    with pymupdf.open() as pdf:
        for _ in range(3):
            pdf.new_page().insert_text((64, 100), 'A report page')
        pdf.set_toc([[1, 'Introduction', 2], [2, 'Background', 3]])
        upload = client.post('/documents', files={'file': ('outline.pdf', pdf.tobytes(), 'application/pdf')})
    result = client.get(f"/documents/{upload.json()['document_id']}/outline")
    assert result.status_code == 200
    assert result.json() == {'source': 'bookmarks', 'entries': [
        {'title': 'Introduction', 'page': 2, 'level': 1},
        {'title': 'Background', 'page': 3, 'level': 2},
    ]}


def test_reader_outline_matches_printed_spread_numbers_to_pdf_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'upload_dir', tmp_path / 'uploads')
    client = TestClient(main.app)
    with pymupdf.open() as pdf:
        toc = pdf.new_page(width=1000, height=600)
        toc.insert_text((45, 70), 'Contents', fontsize=24)
        toc.insert_text((45, 121), 'CHAPTER 1', fontsize=10)
        toc.insert_text((45, 141), 'Financial summary', fontsize=14)
        for y, printed, title in [(141, '09', 'Current position'), (162, '11', 'Financial review')]:
            toc.insert_text((200, y), printed, fontsize=10)
            toc.insert_text((230, y), title, fontsize=10)
        for printed in (8, 10, 12):
            page = pdf.new_page(width=1000, height=600)
            page.insert_text((20, 25), str(printed), fontsize=8)
            page.insert_text((958, 25), str(printed + 1), fontsize=8)
            page.insert_text((65, 110), 'Body of the report')
        upload = client.post('/documents', files={'file': ('printed.pdf', pdf.tobytes(), 'application/pdf')})
    result = client.get(f"/documents/{upload.json()['document_id']}/outline")
    assert result.status_code == 200
    assert result.json() == {'source': 'printed', 'entries': [
        {'title': 'Chương 1. Financial summary', 'page': 2, 'level': 1},
        {'title': 'Current position', 'page': 2, 'level': 2},
        {'title': 'Financial review', 'page': 3, 'level': 2},
    ]}


def test_invalid_queries_and_files_return_readable_errors(tmp_path):
    main.reset_index()
    client = TestClient(main.app)
    assert client.post('/query', json={'question': '   '}).status_code == 422
    assert client.post('/query', json={'question': 'test', 'document_id': 'unknown'}).status_code == 404
    assert client.post('/ingest', json={'path': str(tmp_path / 'missing.pdf')}).status_code == 404
    assert client.post('/documents', files={'file': ('broken.pdf', b'not a PDF')}).status_code == 400
