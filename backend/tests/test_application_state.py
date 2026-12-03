from fastapi import FastAPI
from fastapi.testclient import TestClient
import asyncio
import base64
import json
import pymupdf
from app.api import main
from app.api.state import AppState


def setup_app(tmp_path, monkeypatch):
    main.reset_index()
    monkeypatch.setattr(main, 'application_state', AppState(tmp_path / 'app.sqlite'))
    monkeypatch.setattr(main, 'upload_dir', tmp_path / 'uploads')
    return TestClient(main.app)


def test_hosted_demo_requires_auth_and_disables_local_management(tmp_path, monkeypatch):
    setup_app(tmp_path, monkeypatch)
    monkeypatch.setattr(main.settings, 'runtime_profile', 'hosted-demo')
    hosted = FastAPI()
    hosted.mount('/api', main.app)
    client = TestClient(hosted, base_url='https://demo.example')

    assert client.get('/api/health').status_code == 200
    assert client.get('/api/auth/status').json()['has_account'] is False
    assert client.get('/api/documents').status_code == 401
    assert client.post('/api/index', json={}).status_code == 404

    response = client.post('/api/auth/register', json={
        'email': 'demo@example.com', 'display_name': 'Demo', 'password': 'demo-password',
    })
    assert response.status_code == 201
    assert 'Secure' in response.headers['set-cookie']
    assert client.get('/api/documents').status_code == 200
    assert client.post('/api/model-profiles/quality/download').status_code == 404
    assert client.post('/api/document-jobs', headers={'content-length': str(33 * 1024 * 1024)}).status_code == 413


def test_guest_can_use_documents_and_workspace_in_a_private_session(tmp_path, monkeypatch, sample_native_pdf):
    setup_app(tmp_path, monkeypatch)
    monkeypatch.setattr(main.settings, 'runtime_profile', 'hosted-demo')
    monkeypatch.setattr(main, '_account_root', lambda: tmp_path / 'accounts')
    guest, other, account = (TestClient(main.app, base_url='https://demo.example') for _ in range(3))

    response = guest.post('/auth/guest')
    assert response.status_code == 201
    assert 'Secure' in response.headers['set-cookie']
    user = response.json()['user']
    assert user['is_guest'] is True
    assert guest.get('/auth/status').json() == {'has_account': False, 'authenticated': True, 'user': user}
    assert guest.post('/auth/guest').json()['user'] == user
    assert main.application_state.primary_account_id() is None

    upload = guest.post('/documents', files={'file': ('report.pdf', sample_native_pdf.read_bytes())})
    assert upload.status_code == 200
    document_id = upload.json()['document_id']
    answer = guest.post('/query', json={'question': 'Revenue', 'document_id': document_id})
    assert answer.status_code == 200
    assert guest.get('/history').json()
    workspace = guest.post('/workspaces', json={'name': 'Guest workspace'})
    assert workspace.status_code == 201
    assignment = guest.post(f"/workspaces/{workspace.json()['workspace_id']}/documents/{document_id}")
    assert assignment.status_code == 200
    assert guest.post('/knowledge', json={'title': 'Revenue', 'content': 'A note', 'document_id': document_id}).status_code == 201
    assert guest.put('/settings', json={'default_top_k': 7}).json()['default_top_k'] == 7

    assert other.post('/auth/guest').json()['user']['user_id'] != user['user_id']
    assert account.post('/auth/register', json={
        'email': 'account@example.com', 'display_name': 'Account', 'password': 'account-password',
    }).status_code == 201
    for client in (other, account):
        for path in ('/documents', '/workspaces', '/knowledge', '/history'):
            assert client.get(path).json() == []
    assert guest.get('/documents').json()[0]['document_id'] == document_id
    assert guest.post('/auth/logout').status_code == 200
    assert guest.get('/documents').status_code == 401
    assert guest.post('/auth/guest').json()['user']['user_id'] != user['user_id']
    assert guest.get('/documents').json() == []


def test_reindex_publishes_new_reader_version_and_keeps_history(tmp_path, monkeypatch, sample_native_pdf):
    client = setup_app(tmp_path, monkeypatch)
    uploaded = client.post('/ingest-and-index', json={'path': str(sample_native_pdf)}).json()
    identity = uploaded['document_id']
    main.indexer.documents[identity]['metadata'].pop('reader_version')
    assert client.get('/documents').json()[0]['needs_reindex']
    client.post('/query', json={'question': 'Revenue', 'document_id': identity})
    previous = client.get(f'/documents/{identity}/history').json()
    response = client.post(f'/documents/{identity}/reindex')
    assert response.status_code == 202
    job = client.get('/document-jobs/' + response.json()['job_id']).json()
    assert job['stage'] in {'ready', 'partial'}
    assert job['result']['document_id'] == identity
    assert client.get(f'/documents/{identity}/history').json() == previous
    assert not client.get('/documents').json()[0]['needs_reindex']
    queued = {'job_id': 'b' * 32, 'filename': 'report', 'stage': 'queued', 'reindex_document_id': identity}
    main.application_state.save_job(queued)
    assert client.post(f'/documents/{identity}/reindex').json() == queued


def test_reindex_keeps_live_and_saved_index_if_publish_fails(tmp_path, monkeypatch, sample_native_pdf):
    client = setup_app(tmp_path, monkeypatch)
    uploaded = client.post('/ingest-and-index', json={'path': str(sample_native_pdf)}).json()
    identity = uploaded['document_id']
    live = main.indexer
    live.documents[identity]['metadata'].pop('reader_version')
    path = tmp_path / 'index.json'
    live.save(path)
    before = path.read_bytes()
    monkeypatch.setattr(main, 'index_file', path)

    def fail_save(self, destination):
        raise OSError('disk failure')

    monkeypatch.setattr(type(live), 'save', fail_save)
    response = client.post(f'/documents/{identity}/reindex')
    job = client.get('/document-jobs/' + response.json()['job_id']).json()
    assert job['stage'] == 'failed'
    assert main.indexer is live
    assert path.read_bytes() == before
    assert client.get('/documents').json()[0]['needs_reindex']


def test_registration_isolates_existing_data_and_same_pdf_across_accounts(tmp_path, monkeypatch, sample_native_pdf):
    first = setup_app(tmp_path, monkeypatch)
    original = first.post('/ingest-and-index', json={'path': str(sample_native_pdf)}).json()['document_id']
    first_credentials = {'email': 'first@example.com', 'password': 'first-password', 'display_name': 'First'}
    second_credentials = {'email': 'second@example.com', 'password': 'second-password', 'display_name': 'Second'}
    assert first.post('/auth/register', json=first_credentials).status_code == 201
    assert first.get('/documents').json()[0]['document_id'] == original
    question = {'question': 'Revenue', 'document_id': original}
    assert first.post('/query', json=question).status_code == 200
    workspace = first.post('/workspaces', json={'name': 'First workspace'}).json()['workspace_id']
    assert first.post(f'/workspaces/{workspace}/documents/{original}').status_code == 200
    assert first.post('/knowledge', json={'title': 'First note', 'content': 'Private note', 'document_id': original}).status_code == 201

    second = TestClient(main.app)
    assert second.post('/auth/register', json=second_credentials).status_code == 201
    assert second.post('/auth/register', json={**second_credentials, 'email': 'SECOND@example.com'}).status_code == 409
    for endpoint in ('/documents', '/history', '/workspaces', '/knowledge'):
        assert second.get(endpoint).json() == []
    assert second.get('/dashboard').json()['metrics']['query_count'] == 0
    for suffix in ('', '/file', '/pdf-data', '/outline', '/history', '/pages/1', '/status'):
        assert second.get('/documents/' + original + suffix).status_code == 404
    assert second.post('/query', json=question).status_code == 404
    assert second.post('/documents/' + original + '/reindex').status_code == 404
    assert second.post('/query', json={'question': 'Revenue'}).json()['evidence'] == []
    assert second.get(f'/workspaces/{workspace}/query/history').status_code == 404
    assert second.post('/ingest', json={'path': str(sample_native_pdf)}).status_code == 403
    assert second.post('/ingest-and-index', json={'path': str(sample_native_pdf)}).status_code == 403
    assert second.post('/index', json={}).status_code == 403

    report = sample_native_pdf.read_bytes()
    job_id = 'a' * 32
    response = second.post(f'/document-jobs?request_id={job_id}', files={'file': ('same.pdf', report)})
    assert response.status_code == 202
    assert second.get(f'/document-jobs/{job_id}').json()['stage'] == 'ready'
    assert first.get(f'/document-jobs/{job_id}').status_code == 404
    assert second.get('/documents').json()[0]['document_id'] == original
    assert second.get('/documents/' + original + '/history').json() == []
    private_pdf = second.get('/documents/' + original).json()['source_path']
    assert first.post('/ingest', json={'path': private_pdf}).status_code == 403
    assert first.post('/index', json={'source_path': private_pdf}).status_code == 403

    second_workspace = second.post('/workspaces', json={'name': 'Second workspace'}).json()['workspace_id']
    assert second.post(f'/workspaces/{second_workspace}/documents/{original}').status_code == 200
    results = second.post(f'/workspaces/{second_workspace}/query/stream', json={
        'question': 'Revenue for second account', 'document_ids': [original],
    })
    assert json.loads(list(results.iter_lines())[-1])['type'] == 'complete'
    assert first.get(f'/workspaces/{second_workspace}/query/history').status_code == 404
    assert second.post('/documents/' + original + '/archive').status_code == 200
    monkeypatch.setattr(main, 'account_libraries', {})
    assert second.get('/documents').json() == []
    assert second.get('/documents?archived=true').json()[0]['document_id'] == original
    assert second.get(f'/workspaces/{second_workspace}/query/history').json()[0]['status'] == 'complete'
    assert first.get('/documents').json()[0]['document_id'] == original
    assert len(first.get('/history').json()) == 1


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


def test_upload_request_id_reuses_completed_job(tmp_path, monkeypatch, sample_native_pdf):
    client = setup_app(tmp_path, monkeypatch)
    request_id = 'a' * 32
    url = f'/document-jobs?request_id={request_id}'
    first = client.post(url, files={'file': ('report.pdf', sample_native_pdf.read_bytes())})
    assert first.status_code == 202
    repeated = client.post(url, files={'file': ('report.pdf', sample_native_pdf.read_bytes())})
    assert repeated.status_code == 202
    assert repeated.json()['job_id'] == first.json()['job_id'] == request_id
    assert repeated.json()['stage'] == 'ready'
    assert len(list((tmp_path / 'uploads').iterdir())) == 1


def test_workspace_query_scopes_document_sources(tmp_path, monkeypatch, sample_native_pdf):
    client = setup_app(tmp_path, monkeypatch)
    assert client.post('/auth/register', json={'email': 'demo@example.com', 'password': 'demo-password', 'display_name': 'Demo User'}).status_code == 201
    first = client.post('/ingest-and-index', json={'path': str(sample_native_pdf)}).json()['document_id']
    other_path = tmp_path / 'second.pdf'
    with pymupdf.open(sample_native_pdf) as pdf:
        pdf[0].insert_text((72, 240), 'Revenue 180 in 2025')
        pdf.save(other_path)
    second = client.post('/ingest-and-index', json={'path': str(other_path)}).json()['document_id']
    workspace = client.post('/workspaces', json={'name': 'Comparison'}).json()['workspace_id']
    path = f'/workspaces/{workspace}'
    assert client.post(f'{path}/documents/{first}').status_code == 200
    payload = {'question': 'Revenue', 'document_ids': [first, second]}
    assert client.post(f'{path}/query', json=payload).status_code == 422
    assert client.post(f'{path}/documents/{second}').status_code == 200
    response = client.post(f'{path}/query', json=payload)
    assert response.status_code == 200
    results = response.json()['results']
    assert [result['document_id'] for result in results] == [first, second]
    for result in results:
        assert result['answer']['query_id']
        assert result['answer']['evidence']
        assert all(item['document_id'] == result['document_id'] for item in result['answer']['evidence'])
    streamed = client.post(f'{path}/query/stream', json=payload)
    assert streamed.status_code == 200
    assert streamed.headers['content-type'].startswith('application/x-ndjson')
    events = [json.loads(line) for line in streamed.iter_lines()]
    assert [event['type'] for event in events] == ['progress', 'result', 'progress', 'result', 'progress', 'complete']
    assert [events[i]['result']['document_id'] for i in (1, 3)] == [first, second]
    assert events[4]['stage'] == 'synthesizing'
    assert events[-1]['synthesis'] == response.json()['synthesis']
    for event in (events[1], events[3]):
        result = event['result']
        assert all(item['document_id'] == result['document_id'] for item in result['answer']['evidence'])
    assert len(main.application_state.history(first)) == 2
    monkeypatch.setattr(main, 'application_state', AppState(main.application_state.path))
    history = client.get(f'{path}/query/history')
    assert history.status_code == 200
    rounds = history.json()
    assert len(rounds) == 2 and rounds[0]['round_id'] != rounds[1]['round_id']
    assert [entry['status'] for entry in rounds] == ['complete', 'complete']
    assert rounds[1]['question'] == payload['question']
    assert rounds[1]['synthesis'] == events[-1]['synthesis']
    assert [result['document_id'] for result in rounds[1]['results']] == [first, second]
    assert rounds[1]['results'][0]['answer']['query_id'] == events[1]['result']['answer']['query_id']
    assert client.get('/workspaces/unknown/query/history').status_code == 404
    owner = client.get('/auth/status').json()['user']['user_id']
    interrupted = main.application_state.start_workspace_round(owner, workspace, 'Interrupted comparison')
    main.application_state.save_workspace_round_result(interrupted, 0, results[0])
    main.application_state.recover_interrupted_workspace_rounds()
    restored = client.get(f'{path}/query/history').json()[-1]
    assert restored['round_id'] == interrupted and restored['status'] == 'interrupted'
    assert restored['results'] == [results[0]]
    assert client.post(f'/documents/{second}/archive').status_code == 200
    assert client.post(f'{path}/query', json=payload).status_code == 409
    assert client.post(f'{path}/query/stream', json=payload).status_code == 409
    assert client.delete(path).status_code == 200
    assert client.get(f'{path}/query/history').status_code == 404


def test_workspace_compares_native_pdf_table_values(tmp_path, monkeypatch):
    client = setup_app(tmp_path, monkeypatch)
    assert client.post('/auth/register', json={'email': 'demo@example.com', 'password': 'demo-password', 'display_name': 'Demo User'}).status_code == 201
    workspace = client.post('/workspaces', json={'name': 'Comparison'}).json()['workspace_id']
    ids = []
    for value in (120, 180):
        path = tmp_path / f'{value}.pdf'
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((60, 65), 'Annual financial report 2025')
            page.insert_text((60, 100), 'Unit: million VND')
            for x in (60, 200, 300, 400):
                page.draw_line((x, 130), (x, 190))
            for y in (130, 160, 190):
                page.draw_line((60, y), (400, y))
            for y, row in ((150, ('Metric', '2024', '2025')), (180, ('Revenue', str(value - 20), str(value)))):
                for x, text in zip((70, 210, 310), row):
                    page.insert_text((x, y), text)
            pdf.save(path)
        response = client.post('/ingest-and-index', json={'path': str(path)})
        assert response.status_code == 200
        identity = response.json()['document_id']
        ids.append(identity)
        assert client.post(f'/workspaces/{workspace}/documents/{identity}').status_code == 200
    response = client.post(f'/workspaces/{workspace}/query', json={
        'question': 'What was Revenue in 2025 in million VND?', 'document_ids': ids})
    assert response.status_code == 200
    data = response.json()
    comparisons = data['synthesis']['comparisons']
    assert len(comparisons) == 1, data
    comparison = comparisons[0]
    assert comparison['metric'] == 'revenue'
    assert comparison['period'] == '2025'
    assert comparison['unit'] == 'million:vnd'
    assert not comparison['same_value']
    assert [item['value'] for item in comparison['values']] == ['120', '180']
    assert comparison['numeric_summary']['difference'] == '60'
    for identity, item in zip(ids, comparison['values']):
        assert item['document_id'] == identity
        assert item['source_refs'][0]['document_id'] == identity
        assert item['source_refs'][0]['page'] == 1
        assert item['source_refs'][0]['bbox']
    question = 'Compare Revenue in 2025 in million VND across documents'
    response = client.post(f'/workspaces/{workspace}/query', json={'question': question, 'document_ids': ids})
    assert response.status_code == 200
    assert response.json()['synthesis']['comparisons'][0]['numeric_summary']['difference'] == '60'
    for identity in ids:
        assert main.application_state.history(identity)[0]['question'] == question

    follow_up = 'Còn năm 2024 thì sao?'
    streamed = client.post(f'/workspaces/{workspace}/query/stream', json={
        'question': follow_up, 'document_ids': list(reversed(ids)),
    })
    assert streamed.status_code == 200
    events = [json.loads(line) for line in streamed.iter_lines()]
    assert events[0] == {'type': 'context', 'resolved_question': 'Compare Revenue in 2024 in million VND across documents'}
    comparison = events[-1]['synthesis']['comparisons'][0]
    assert comparison['period'] == '2024' and comparison['numeric_summary']['difference'] == '60'
    assert {value['value'] for value in comparison['values']} == {'100', '160'}
    assert all(event['result']['answer']['metadata']['answer_route'] == 'exact_financial_row'
               for event in events if event['type'] == 'result')
    saved = client.get(f'/workspaces/{workspace}/query/history').json()[-1]
    assert saved['question'] == follow_up and saved['resolved_question'] == events[0]['resolved_question']
    assert client.post(f'/workspaces/{workspace}/query', json={
        'question': 'Còn năm 2025 thì sao?', 'document_ids': ids[:1],
    }).status_code == 422


def test_workspace_stream_disconnect_skips_remaining_documents(tmp_path, monkeypatch):
    client = setup_app(tmp_path, monkeypatch)
    client.post('/auth/register', json={'email': 'demo@example.com', 'password': 'demo-password', 'display_name': 'Demo User'})
    user = client.get('/auth/status').json()['user']
    workspace_id = client.post('/workspaces', json={'name': 'Interrupted'}).json()['workspace_id']
    monkeypatch.setattr(main, '_workspace_query_documents', lambda *args: ['first', 'second'])
    calls = []

    def document_result(identity, *args):
        calls.append(identity)
        return {'document_id': identity, 'error': 'test error'}

    class Request:
        disconnected = False

        async def is_disconnected(self):
            return self.disconnected

    monkeypatch.setattr(main, '_workspace_document_result', document_result)
    request = Request()
    payload = main.WorkspaceQueryRequest(question='Revenue', document_ids=['first', 'second'])
    response = main.stream_workspace_query(workspace_id, payload, request, user)

    async def consume():
        iterator = response.body_iterator
        assert json.loads(await anext(iterator))['type'] == 'progress'
        assert json.loads(await anext(iterator))['result']['error'] == 'test error'
        request.disconnected = True
        assert [event async for event in iterator] == []

    asyncio.run(consume())
    rounds = client.get(f'/workspaces/{workspace_id}/query/history').json()
    assert len(rounds) == 1 and rounds[0]['status'] == 'cancelled'
    assert [result['document_id'] for result in rounds[0]['results']] == ['first']
    assert calls == ['first']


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


def test_local_account_protects_existing_documents(tmp_path, monkeypatch, sample_native_pdf):
    client = setup_app(tmp_path, monkeypatch)
    identity = client.post('/ingest-and-index', json={'path': str(sample_native_pdf)}).json()['document_id']
    assert client.get('/documents').status_code == 200
    credentials = {'email': 'demo@example.com', 'password': 'demo-password', 'display_name': 'Demo User'}
    registered = client.post('/auth/register', json=credentials)
    assert registered.status_code == 201
    assert 'httponly' in registered.headers['set-cookie'].lower()
    assert 'samesite=strict' in registered.headers['set-cookie'].lower()
    token = registered.json()['token']
    assert client.get('/auth/status').json()['authenticated'] is True
    assert client.post('/auth/register', json=credentials).status_code == 409
    assert client.get('/documents').json()[0]['document_id'] == identity
    assert client.get(f'/documents/{identity}/pdf-data').status_code == 200
    anonymous = TestClient(main.app)
    for path in ('/documents', '/dashboard', '/history', '/knowledge', '/workspaces',
                 f'/documents/{identity}/file', f'/documents/{identity}/pdf-data',
                 f'/documents/{identity}/pages/1/image', f'/documents/{identity}/history',
                 f'/documents/{identity}/evidence/example/image', '/document-jobs/example'):
        assert anonymous.get(path).status_code == 401, path
    for path in ('/query', '/index', '/ingest', '/ingest-and-index', '/document-jobs',
                 f'/documents/{identity}/archive', f'/documents/{identity}/restore'):
        assert anonymous.post(path, json={}).status_code == 401, path
    assert anonymous.get('/documents', headers={'Authorization': 'Bearer invalid'}).status_code == 401
    assert anonymous.get('/documents', headers={'Authorization': f'Bearer {token}'}).status_code == 200
    assert client.post('/auth/logout').status_code == 200
    assert client.get('/documents').status_code == 401
    assert anonymous.get('/documents', headers={'Authorization': f'Bearer {token}'}).status_code == 401
    assert client.post('/auth/login', json=credentials).status_code == 200
    second_token = client.post('/auth/login', json=credentials).json()['token']
    assert client.put('/profile/password', json={'current_password': 'wrong', 'new_password': 'changed-password'}).status_code == 400
    assert client.put('/profile/password', json={'current_password': credentials['password'], 'new_password': 'changed-password'}).status_code == 200
    assert client.get('/profile').status_code == 401
    assert anonymous.get('/profile', headers={'Authorization': f'Bearer {second_token}'}).status_code == 401
    assert client.post('/auth/login', json=credentials).status_code == 401
    assert client.post('/auth/login', json={**credentials, 'password': 'changed-password'}).status_code == 200


def test_account_workspace_knowledge_and_history_flow(tmp_path, monkeypatch, sample_native_pdf):
    client = setup_app(tmp_path, monkeypatch)
    assert client.post('/auth/register', json={'email': 'demo@example.com', 'password': 'demo-password', 'display_name': 'Demo User'}).status_code == 201
    identity = client.post('/ingest-and-index', json={'path': str(sample_native_pdf)}).json()['document_id']
    answer = client.post('/query', json={'question': 'Revenue 120', 'document_id': identity}).json()
    assert answer['evidence']
    workspace = client.post('/workspaces', json={'name': 'Research', 'description': 'PDF reports'})
    assert workspace.status_code == 201
    path = '/workspaces/' + workspace.json()['workspace_id']
    assert client.post(f'{path}/documents/{identity}').status_code == 200
    assert client.get(path).json()['documents'][0]['document_id'] == identity
    assert client.put(path, json={'name': 'Research updated', 'description': 'Reports'}).status_code == 200
    note = client.post('/knowledge', json={'title': 'Revenue', 'content': answer['answer'], 'document_id': identity, 'source_query_id': answer['query_id']})
    assert note.status_code == 201
    note_path = '/knowledge/' + note.json()['entry_id']
    assert client.put(note_path, json={'title': 'Revenue updated', 'content': answer['answer']}).status_code == 200
    assert client.get('/knowledge', params={'search': 'Revenue updated'}).json()[0]['source_query_id'] == answer['query_id']
    stored = client.get('/history', params={'search': 'Revenue 120'}).json()[0]['answer']
    assert stored['query_id'] == answer['query_id']
    assert stored['pages'] == answer['pages']
    for original, restored in zip(answer['evidence'], stored['evidence'], strict=True):
        for key in ('evidence_id', 'page', 'bbox', 'provenance'):
            assert restored[key] == original[key]
    metrics = client.get('/dashboard').json()['metrics']
    assert metrics['documents'] == metrics['workspace_count'] == metrics['query_count'] == metrics['knowledge_count'] == 1
    assert client.put('/settings', json={'theme': 'system', 'default_top_k': 7, 'auto_save_notes': False, 'reader_zoom': 125, 'restore_reading_page': False, 'note_sort': 'title'}).status_code == 200
    assert client.put('/settings', json={'default_top_k': 21}).status_code == 422
    for invalid in ({'reader_zoom': 126}, {'restore_reading_page': 'false'}, {'note_sort': 'invalid'}, {'default_top_k': True}):
        assert client.put('/settings', json=invalid).status_code == 422
    with pymupdf.open(sample_native_pdf) as doc:
        raw = doc[0].get_pixmap(matrix=pymupdf.Matrix(0.2, 0.2)).tobytes('jpeg')
    avatar = 'data:image/jpeg;base64,' + base64.b64encode(raw).decode('ascii')
    assert client.put('/profile', json={'email': 'updated@example.com', 'display_name': 'Updated User', 'bio': 'Research notes', 'avatar': avatar}).status_code == 200
    assert client.put('/profile', json={'email': 'updated@example.com', 'display_name': 'Updated User', 'avatar': 'data:image/jpeg;base64,invalid'}).status_code == 422
    monkeypatch.setattr(main, 'application_state', AppState(tmp_path / 'app.sqlite'))
    saved = client.get('/settings').json()
    assert saved['default_top_k'] == 7 and saved['theme'] == 'system'
    assert saved['reader_zoom'] == 125 and saved['restore_reading_page'] is False and saved['note_sort'] == 'title'
    saved_profile = client.get('/profile').json()
    assert saved_profile['display_name'] == 'Updated User' and saved_profile['bio'] == 'Research notes' and saved_profile['avatar'] == avatar
    assert client.put('/profile', json={'email': 'updated@example.com', 'display_name': 'Updated User', 'avatar': ''}).json()['avatar'] == ''
    storage = client.get('/settings/storage').json()
    assert storage['pdf_bytes'] == sample_native_pdf.stat().st_size and storage['database_bytes'] > 0
    assert client.post(f'/documents/{identity}/archive').status_code == 200
    assert client.get('/documents').json() == []
    assert client.get('/documents', params={'archived': 'true'}).json()[0]['document_id'] == identity
    assert client.post(f'/documents/{identity}/restore').status_code == 200
    assert client.delete(f'{path}/documents/{identity}').status_code == 200
    assert client.get(path).json()['document_ids'] == []
    assert client.delete(path).status_code == 200
    assert client.delete(note_path).status_code == 200
    assert client.get('/documents').json()[0]['document_id'] == identity
