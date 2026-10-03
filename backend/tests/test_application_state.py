from fastapi.testclient import TestClient
from app.api import main
from app.api.state import AppState


def setup_app(tmp_path, monkeypatch):
    main.reset_index()
    monkeypatch.setattr(main, 'application_state', AppState(tmp_path / 'app.sqlite'))
    monkeypatch.setattr(main, 'upload_dir', tmp_path / 'uploads')
    return TestClient(main.app)


def test_query_history_survives_reload_and_keeps_evidence(tmp_path, monkeypatch, sample_native_pdf):
    client = setup_app(tmp_path, monkeypatch)
    uploaded = client.post('/ingest-and-index', json={'path': str(sample_native_pdf)}).json()
    identity = uploaded['document_id']
    answered = client.post('/query', json={'question': 'Revenue 120', 'document_id': identity})
    assert answered.status_code == 200
    monkeypatch.setattr(main, 'application_state', AppState(tmp_path / 'app.sqlite'))
    history = client.get(f'/documents/{identity}/history').json()
    assert len(history) == 1
    assert history[0]['question'] == 'Revenue 120'
    assert history[0]['answer']['evidence'][0]['page'] == 1
    assert history[0]['query_id'] == answered.json()['query_id']


def test_archive_is_reversible_and_keeps_original_pdf(tmp_path, monkeypatch, sample_native_pdf):
    client = setup_app(tmp_path, monkeypatch)
    identity = client.post('/ingest-and-index', json={'path': str(sample_native_pdf)}).json()['document_id']
    assert client.post(f'/documents/{identity}/archive').status_code == 200
    assert client.get('/documents').json() == []
    assert client.post('/query', json={'question': 'Revenue', 'document_id': identity}).status_code == 409
    assert sample_native_pdf.exists()
    assert client.post(f'/documents/{identity}/restore').status_code == 200
    assert client.get('/documents').json()[0]['document_id'] == identity


def test_upload_job_reports_real_completed_or_failed_state(tmp_path, monkeypatch, sample_native_pdf):
    client = setup_app(tmp_path, monkeypatch)
    created = client.post('/document-jobs', files={'file': ('report.pdf', sample_native_pdf.read_bytes())})
    assert created.status_code == 202
    job = client.get('/document-jobs/' + created.json()['job_id']).json()
    assert job['stage'] == 'ready'
    assert job['result']['page_count'] == 1
    assert job['result']['document_id'] in main.indexer.documents
    broken = client.post('/document-jobs', files={'file': ('bad.pdf', b'not pdf')}).json()
    assert client.get('/document-jobs/' + broken['job_id']).json()['stage'] == 'failed'


def test_interrupted_upload_has_actionable_state_after_restart(tmp_path):
    state = AppState(tmp_path / 'app.sqlite')
    state.save_job({'job_id': 'j1', 'stage': 'parsing', 'filename': 'report.pdf'})
    restored = AppState(tmp_path / 'app.sqlite')
    restored.recover_interrupted_jobs()
    assert restored.job('j1')['stage'] == 'failed'
    assert 'tải lại' in restored.job('j1')['error']
