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
    assert client.get(f'/documents/{identity}/pages/999').status_code == 404


def test_invalid_queries_and_files_return_readable_errors(tmp_path):
    main.reset_index()
    client = TestClient(main.app)
    assert client.post('/query', json={'question': '   '}).status_code == 422
    assert client.post('/query', json={'question': 'test', 'document_id': 'unknown'}).status_code == 404
    assert client.post('/ingest', json={'path': str(tmp_path / 'missing.pdf')}).status_code == 404
    assert client.post('/documents', files={'file': ('broken.pdf', b'not a PDF')}).status_code == 400
