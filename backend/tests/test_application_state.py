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


def test_upload_job_progress_resets_when_phase_changes(tmp_path, monkeypatch):
    client = setup_app(tmp_path, monkeypatch)
    stages = []
    save_job = main.application_state.save_job

    def record(job):
        stages.append(dict(job))
        save_job(job)

    monkeypatch.setattr(main.application_state, 'save_job', record)

    def fake_pipeline(path, stage):
        stage('parsing')
        stage('parsing', phase='pages', completed=1, total=2)
        stage('indexing')
        stage('indexing', phase='text', completed=16, total=32)
        stage('indexing', phase='visual', completed=1, total=3)
        stage('saving')
        return {'document_id': 'd1', 'page_count': 2, 'status': 'ready'}

    monkeypatch.setattr(main, '_ingest_and_index', fake_pipeline)
    response = client.post('/document-jobs', files={'file': ('two.pdf', b'%PDF-demo')})
    assert response.status_code == 202
    final = client.get('/document-jobs/' + response.json()['job_id']).json()
    assert final['stage'] == 'ready'
    assert 'elapsed_seconds' in final
    assert any(item.get('phase') == 'pages' and item.get('completed') == 1 for item in stages)
    assert any(item.get('phase') == 'text' and item.get('total') == 32 for item in stages)
    assert any(item.get('phase') == 'visual' and item.get('total') == 3 for item in stages)
    assert any(item['stage'] == 'saving' and 'phase' not in item for item in stages)
