from __future__ import annotations

from pathlib import Path
from contextvars import ContextVar
from dataclasses import dataclass
from uuid import uuid4
from time import monotonic
import sqlite3
import base64
import binascii
import json
import pymupdf
from threading import RLock

from fastapi import FastAPI, File, UploadFile, HTTPException, Response, BackgroundTasks, Depends, Request, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.routing import get_route_path

from app.config import Settings
from app.reasoning.pipeline import ReasoningPipeline
from app.reasoning.generator import GroundedAnswerGenerator
from app.reasoning.multimodal_reasoner import create_multimodal_reasoner
from app.ingestion.pipeline import DocumentIngestionPipeline, PDF_READER_VERSION
from app.ingestion.ocr import create_ocr
from app.ingestion.outline import read_pdf_outline
from app.indexing.indexer import HierarchicalIndexer
from app.indexing.text_embeddings import create_text_embedder, SentenceTransformerTextEmbedder
from app.indexing.visual_embeddings import create_visual_embedder
from app.query.pipeline import QueryPipeline
from app.retrieval.service import HybridRetrievalService
from app.retrieval.reranker import create_reranker
from app.runtime.model_manager import ModelManager, ModelNotInstalledError, UnknownProfileError
from app.models.api import QueryRequest, IngestRequest, WorkspaceQueryRequest
from app.reasoning.workspace_synthesis import compare_documents, document_lookup_question, resolve_workspace_followup, workspace_followup_year
from app.reasoning.workspace_financial_rows import exact_financial_answer, normalize_financial_comparison, recover_financial_facts
from app.reasoning.structured_synthesis import period_comparison, unmatched_financial_company
from app.models.answer import Answer
from app.models.document import DocumentIR
from app.api.state import AppState
from app.storage.workspace import DocumentWorkspace

app = FastAPI(title="Multimodal Long-Document Intelligence")
settings = Settings.from_env()
model_manager = ModelManager(settings.model_dir)
active_runtime_profile: str | None = None
startup_profile = None
saved_profile_id = model_manager.active_profile_id()
if saved_profile_id:
    try:
        startup_profile = model_manager.resolve(saved_profile_id)
        active_runtime_profile = saved_profile_id
    except (ModelNotInstalledError, UnknownProfileError):
        startup_profile = None

embedding_config = startup_profile['embedding'] if startup_profile else {
    'provider': settings.text_embedding_provider,
    'model_path': settings.text_embedding_model_path,
}
reranker_config = startup_profile['reranker'] if startup_profile else {
    'provider': settings.reranker_provider,
    'model_path': settings.reranker_model_path,
}
visual_config = startup_profile['visual'] if startup_profile else {
    'provider': settings.visual_embedding_provider,
    'model_path': settings.visual_embedding_model_path,
}
vlm_config = startup_profile['vlm'] if startup_profile else {
    'provider': settings.vlm_provider,
    'model_path': settings.vlm_model_path,
}
configured_embedder = create_text_embedder(
    embedding_config['provider'],
    model_path=embedding_config['model_path'],
    device=settings.text_embedding_device,
    query_prefix=settings.text_embedding_query_prefix,
    document_prefix=settings.text_embedding_document_prefix,
)
configured_reranker = create_reranker(
    reranker_config['provider'],
    model_path=reranker_config['model_path'],
    device=settings.reranker_device,
    batch_size=settings.reranker_batch_size,
)
configured_visual_embedder = create_visual_embedder(
    visual_config['provider'],
    model_path=visual_config['model_path'],
    device=settings.visual_embedding_device,
)
index_file: Path | None = (
    None if settings.runtime_profile == "hosted-demo"
    else settings.data_dir / "indexes" / "hierarchical-index.json"
)
indexer = (
    HierarchicalIndexer.load(
        index_file,
        embedder=configured_embedder,
        visual_embedder=configured_visual_embedder,
        vector_store_provider=settings.vector_store_provider,
    )
    if index_file is not None and index_file.exists()
    else HierarchicalIndexer(
        embedder=configured_embedder,
        visual_embedder=configured_visual_embedder,
        vector_store_provider=settings.vector_store_provider,
    )
)


def _evidence_render_scale(evidence: dict) -> float:
    provenance = evidence.get('provenance') or []
    if ('formula_label_anchor' in provenance
            or 'visual:vector_formula_region' in provenance):
        return 3.0
    if 'explicit_figure_caption' in provenance:
        return 1.0
    return 1.5


def _render_evidence_crop(evidence: dict) -> bytes | None:
    document_id = evidence.get('document_id')
    document = _current_indexer().documents.get(document_id) if document_id else None
    source = document.get('source_path') if document else None
    page_number = int(evidence.get('page') or 0)
    if source is None or page_number < 1 or not Path(source).is_file():
        return None
    try:
        with pymupdf.open(source) as pdf:
            if page_number > len(pdf):
                return None
            page = pdf[page_number - 1]
            bbox = evidence.get('bbox')
            clip = page.rect
            if bbox:
                clip = pymupdf.Rect(
                    float(bbox.get('x0', 0)),
                    float(bbox.get('y0', 0)),
                    float(bbox.get('x1', page.rect.x1)),
                    float(bbox.get('y1', page.rect.y1)),
                ) & page.rect
            if clip.is_empty or clip.width <= 0 or clip.height <= 0:
                return None
            scale = _evidence_render_scale(evidence)
            pixels = page.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale),
                clip=clip,
                alpha=False,
            )
            return pixels.tobytes('png')
    except (OSError, pymupdf.FileDataError, ValueError):
        return None


configured_multimodal_reasoner = create_multimodal_reasoner(
    vlm_config['provider'],
    model_path=vlm_config['model_path'],
    device=settings.vlm_device,
    image_loader=_render_evidence_crop,
    max_images=settings.vlm_max_images,
    max_new_tokens=settings.vlm_max_new_tokens,
)
upload_dir = settings.data_dir / "uploads" if settings.runtime_profile == "hosted-demo" else Path("workspace/uploads")
application_state = AppState(settings.data_dir / 'application.sqlite')
document_workspace = DocumentWorkspace(settings.data_dir)
application_state.recover_interrupted_jobs()
application_state.recover_interrupted_workspace_rounds()
processing_lock = RLock()
model_processing_lock = RLock()
reindex_jobs_lock = RLock()
model_download_jobs: dict[str, dict] = {}


@dataclass
class AccountLibrary:
    state: AppState
    documents: DocumentWorkspace
    uploads: Path
    index_path: Path | None
    index: HierarchicalIndexer
    model_key: tuple


account_library: ContextVar[AccountLibrary | None] = ContextVar('account_library', default=None)
account_libraries: dict[Path, AccountLibrary] = {}


def _account_root() -> Path:
    return application_state.path.resolve().parent / 'accounts'


def _private_library(user_id: str) -> AccountLibrary:
    root = _account_root() / user_id
    models = (getattr(configured_embedder, 'identifier', None), getattr(configured_visual_embedder, 'identifier', None))
    library = account_libraries.get(root)
    if library is not None and library.model_key == models:
        return library
    with processing_lock:
        models = (getattr(configured_embedder, 'identifier', None), getattr(configured_visual_embedder, 'identifier', None))
        library = account_libraries.get(root)
        options = {
            'embedder': configured_embedder,
            'visual_embedder': configured_visual_embedder,
            'vector_store_provider': settings.vector_store_provider,
        }
        if library is not None:
            if library.model_key != models:
                replacement = HierarchicalIndexer(**options)
                for document in library.index.documents.values():
                    replacement.index(document)
                if library.index_path is not None:
                    replacement.save(library.index_path)
                library.index, library.model_key = replacement, models
            return library
        path = None if settings.runtime_profile == "hosted-demo" else root / 'indexes' / 'hierarchical-index.json'
        state = AppState(root / 'application.sqlite')
        state.recover_interrupted_jobs()
        state.recover_interrupted_workspace_rounds()
        scoped_index = (
            HierarchicalIndexer.load(path, **options)
            if path is not None and path.exists() else HierarchicalIndexer(**options)
        )
        library = AccountLibrary(state, DocumentWorkspace(root), root / 'uploads', path, scoped_index, models)
        account_libraries[root] = library
        return library


def _current_indexer() -> HierarchicalIndexer:
    library = account_library.get()
    return library.index if library is not None else indexer


def _data_state() -> AppState:
    library = account_library.get()
    return library.state if library is not None else application_state


def _current_index_file() -> Path | None:
    library = account_library.get()
    return library.index_path if library is not None else index_file


def _session_token(request: Request) -> str:
    scheme, _, token = request.headers.get('authorization', '').partition(' ')
    return token if scheme.lower() == 'bearer' else request.cookies.get('mldi_session', '')


@app.middleware('http')
async def protect_local_account(request: Request, call_next):
    # Keep the original library with the first account and preserve the local
    # setup API before any account has been registered.
    path = get_route_path(request.scope).rstrip('/')
    hosted = settings.runtime_profile == 'hosted-demo'
    if hosted and (path in {'/index', '/ingest', '/ingest-and-index'}
                   or path.startswith(('/model-profiles/', '/model-jobs/'))):
        return JSONResponse({'detail': 'Chức năng này chỉ có trong bản chạy trên máy.'}, status_code=404)
    public = {'/health', '/auth/status', '/auth/register', '/auth/login', '/auth/logout', '/auth/guest'}
    if path in public:
        return await call_next(request)
    primary = await run_in_threadpool(application_state.primary_account_id)
    user = await run_in_threadpool(application_state.user_for_token, _session_token(request))
    if user is None:
        if primary is None and not hosted:
            return await call_next(request)
        return JSONResponse({'detail': 'Vui lòng đăng nhập hoặc tiếp tục với tư cách khách.'}, status_code=401)
    if hosted and request.method == 'POST' and path in {'/documents', '/document-jobs'}:
        size = request.headers.get('content-length', '')
        if not size.isdecimal():
            return JSONResponse({'detail': 'Thiếu kích thước tải lên.'}, status_code=411)
        if int(size) > 32 * 1024 * 1024:
            return JSONResponse({'detail': 'Bản demo hỗ trợ tệp PDF tối đa 32 MiB.'}, status_code=413)
    request.state.user = user
    if user['user_id'] == primary:
        return await call_next(request)
    if path in {'/index', '/ingest', '/ingest-and-index'} or path.startswith(('/model-profiles/', '/model-jobs/')):
        return JSONResponse({'detail': 'Chức năng này dành cho tài khoản đầu tiên trên máy.'}, status_code=403)
    library = await run_in_threadpool(_private_library, user['user_id'])
    scope = account_library.set(library)
    try:
        return await call_next(request)
    finally:
        account_library.reset(scope)


def reset_index(
    embedder=None,
    visual_embedder=None,
    *,
    persistence_path: str | Path | None = None,
    load_existing: bool = False,
    vector_store_provider: str | None = None,
) -> None:
    global indexer, index_file
    index_file = Path(persistence_path) if persistence_path is not None else None
    provider = vector_store_provider or settings.vector_store_provider
    if load_existing:
        if index_file is None or not index_file.exists():
            raise FileNotFoundError(index_file)
        indexer = HierarchicalIndexer.load(
            index_file,
            embedder=embedder,
            visual_embedder=visual_embedder,
            vector_store_provider=provider,
        )
    else:
        indexer = HierarchicalIndexer(embedder=embedder, visual_embedder=visual_embedder,
                                      vector_store_provider=provider)


def _save_index() -> None:
    path = _current_index_file()
    if path is not None:
        _current_indexer().save(path)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "mode": "offline"}


@app.get('/runtime/status')
def runtime_status():
    return {'contract_version': '1', 'mode': 'offline',
            'text_embedding_provider': settings.text_embedding_provider,
            'reranker_provider': settings.reranker_provider,
            'visual_embedding_provider': settings.visual_embedding_provider,
            'vlm_provider': settings.vlm_provider,
            'ocr_provider': settings.ocr_provider, 'ocr_language': settings.ocr_language,
            'vector_store_provider': _current_indexer().vector_store_provider,
            'layout_provider': 'heuristic',
            'reasoner': getattr(configured_multimodal_reasoner, 'provider', 'none'),
            'reranker_device': getattr(configured_reranker, 'device', 'cpu'),
            'reranker_requested_device': getattr(configured_reranker, 'requested_device', settings.reranker_device),
            'indexed_documents': len(_current_indexer().documents),
            'persistence_enabled': _current_index_file() is not None}


@app.get('/model-runtime')
def model_runtime_status():
    payload = model_manager.status()
    payload['can_manage_profiles'] = account_library.get() is None
    payload['active_profile'] = active_runtime_profile
    if payload['active_profile'] is None:
        embedding_name = configured_embedder.__class__.__name__ if configured_embedder is not None else 'none'
        reranker_name = getattr(configured_reranker, 'mode', configured_reranker.__class__.__name__)
        if embedding_name == 'HashingTextEmbedder' and reranker_name in {'CandidateReranker', 'heuristic'}:
            payload['active_profile'] = (
                'lite-vision'
                if getattr(configured_multimodal_reasoner, 'enabled', False)
                else 'lite'
            )
        elif (
            embedding_name == 'SentenceTransformerTextEmbedder'
            and reranker_name == 'cross-encoder'
            and getattr(configured_visual_embedder, 'enabled', False)
        ):
            model_path = str(getattr(configured_embedder, 'model_path', ''))
            payload['active_profile'] = 'quality' if 'e5-base' in model_path else 'balanced'
    payload.update({
        'embedding_provider': configured_embedder.__class__.__name__ if configured_embedder is not None else 'none',
        'embedding_identifier': getattr(configured_embedder, 'identifier', None),
        'reranker_provider': getattr(configured_reranker, 'mode', configured_reranker.__class__.__name__),
        'reranker_device': getattr(configured_reranker, 'device', 'cpu'),
        'reranker_requested_device': getattr(configured_reranker, 'requested_device', settings.reranker_device),
        'reranker_device_fallback_reason': getattr(configured_reranker, 'device_fallback_reason', None),
        'visual_embedding_provider': (
            'none'
            if not getattr(configured_visual_embedder, 'enabled', True)
            else getattr(configured_visual_embedder, 'provider', configured_visual_embedder.__class__.__name__)
        ),
        'visual_embedding_identifier': getattr(configured_visual_embedder, 'identifier', None),
        'vlm_provider': (
            'none'
            if not getattr(configured_multimodal_reasoner, 'enabled', False)
            else getattr(configured_multimodal_reasoner, 'provider', configured_multimodal_reasoner.__class__.__name__)
        ),
        'vlm_model': getattr(configured_multimodal_reasoner, 'model_name', None),
    })
    return payload


def _activate_model_profile(profile_id: str) -> dict:
    global configured_embedder, configured_reranker, configured_visual_embedder, configured_multimodal_reasoner, indexer, active_runtime_profile
    try:
        profile = model_manager.resolve(profile_id)
    except ModelNotInstalledError as exc:
        raise HTTPException(
            409,
            {
                'code': 'models_not_installed',
                'profile_id': profile_id,
                'missing_model_ids': exc.missing_model_ids,
            },
        ) from exc
    except UnknownProfileError as exc:
        raise HTTPException(404, str(exc)) from exc

    embedding_config = profile['embedding']
    reranker_config = profile['reranker']
    visual_config = profile['visual']
    vlm_config = profile['vlm']
    new_embedder = create_text_embedder(
        embedding_config['provider'],
        model_path=embedding_config['model_path'],
        device=settings.text_embedding_device,
    )
    new_reranker = create_reranker(
        reranker_config['provider'],
        model_path=reranker_config['model_path'],
        device=settings.reranker_device,
        batch_size=settings.reranker_batch_size,
    )
    new_visual_embedder = create_visual_embedder(
        visual_config['provider'],
        model_path=visual_config['model_path'],
        device=settings.visual_embedding_device,
    )
    new_multimodal_reasoner = create_multimodal_reasoner(
        vlm_config['provider'],
        model_path=vlm_config['model_path'],
        device=settings.vlm_device,
        image_loader=_render_evidence_crop,
        max_images=settings.vlm_max_images,
        max_new_tokens=settings.vlm_max_new_tokens,
    )

    previous_identifier = getattr(indexer.embedder, 'identifier', None)
    next_identifier = getattr(new_embedder, 'identifier', None)
    previous_visual_identifier = getattr(indexer.visual_embedder, 'identifier', None)
    next_visual_identifier = getattr(new_visual_embedder, 'identifier', None)
    reindexed_documents = 0
    if (
        previous_identifier != next_identifier
        or previous_visual_identifier != next_visual_identifier
    ):
        documents = list(indexer.documents.values())
        replacement = HierarchicalIndexer(
            embedder=new_embedder,
            visual_embedder=new_visual_embedder,
            vector_store_provider=settings.vector_store_provider,
        )
        for document in documents:
            replacement.index(document)
        indexer = replacement
        reindexed_documents = len(documents)
        _save_index()
    else:
        indexer.embedder = new_embedder
        indexer.visual_embedder = new_visual_embedder

    configured_embedder = new_embedder
    configured_reranker = new_reranker
    configured_visual_embedder = new_visual_embedder
    configured_multimodal_reasoner = new_multimodal_reasoner
    model_manager.activate(profile_id)
    active_runtime_profile = profile_id
    return {
        'active_profile': profile_id,
        'embedding_provider': embedding_config['provider'],
        'reranker_provider': reranker_config['provider'],
        'visual_embedding_provider': visual_config['provider'],
        'vlm_provider': vlm_config['provider'],
        'reindexed_documents': reindexed_documents,
        'profile': model_manager.profile(profile_id),
    }


@app.post('/model-profiles/{profile_id}/activate')
def activate_model_profile(profile_id: str):
    with processing_lock:
        return _activate_model_profile(profile_id)


def _download_model_profile(job_id: str, profile_id: str) -> None:
    job = model_download_jobs[job_id]
    job['stage'] = 'downloading'
    try:
        with model_processing_lock:
            result = model_manager.download_profile(profile_id)
        job.update(stage='ready', result=result)
    except Exception as exc:
        job.update(stage='failed', error=str(exc))


@app.post('/model-profiles/{profile_id}/download', status_code=202)
def download_model_profile(profile_id: str, background: BackgroundTasks):
    try:
        model_manager.profile(profile_id)
    except UnknownProfileError as exc:
        raise HTTPException(404, str(exc)) from exc
    job = {'job_id': uuid4().hex, 'profile_id': profile_id, 'stage': 'queued'}
    model_download_jobs[job['job_id']] = job
    background.add_task(_download_model_profile, job['job_id'], profile_id)
    return job


@app.get('/model-jobs/{job_id}')
def model_download_job(job_id: str):
    job = model_download_jobs.get(job_id)
    if job is None:
        raise HTTPException(404, 'Không tìm thấy lượt tải model')
    return job


def _ingestion_pipeline():
    return DocumentIngestionPipeline(ocr=create_ocr(
        settings.ocr_provider, settings.ocr_language, settings.tesseract_executable,
        settings.tessdata_dir,
    ))


def _parse(path, progress=None):
    try:
        return _ingestion_pipeline().ingest(path, progress=progress)
    except FileNotFoundError:
        raise HTTPException(404, 'Không tìm thấy PDF')
    except (pymupdf.FileDataError, RuntimeError, ValueError) as exc:
        raise HTTPException(400, f'Không xử lý được PDF: {exc}')



def _persist_document(document: dict, original_path: str | Path) -> dict:
    """Keep the PDF and complete DocumentIR together for later recovery."""
    library = account_library.get()
    workspace = library.documents if library is not None else document_workspace
    source = workspace.save_source(document["document_id"], original_path)
    document["source_path"] = str(source.resolve())
    workspace.save_ir(DocumentIR.model_validate(document))
    return document


def _ingest_and_index(path: str | Path, stage=None) -> dict:
    if stage:
        stage('parsing')
    document = _parse(
        path,
        progress=(lambda done, total: stage('parsing', phase='pages', completed=done, total=total))
        if stage else None,
    )
    if stage:
        stage('indexing')
    with processing_lock:
        _persist_document(document, path)
        indexed = _current_indexer().index(
            document,
            progress=(lambda phase, done, total: stage('indexing', phase=phase, completed=done, total=total))
            if stage else None,
        )
        if stage:
            stage('saving')
        _save_index()
    return {
        "document_id": document["document_id"],
        "title": document["title"],
        "kind": document["kind"],
        "page_count": document["metadata"]["page_count"],
        "elements": indexed["elements"],
        "status": document["metadata"]["processing_status"],
        "warnings": [{"page": page["number"], "metadata": page["metadata"]}
                     for page in document["pages"]
                     if "ocr_error" in page["metadata"] or "layout_error" in page["metadata"]],
    }


async def _save_upload(file):
    library = account_library.get()
    directory = library.uploads if library is not None else upload_dir
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / uuid4().hex
    destination.mkdir()
    target = destination / Path(file.filename or "document.pdf").name
    with target.open('wb') as stream:
        while chunk := await file.read(1024 * 1024):
            stream.write(chunk)
    return target


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)) -> dict:
    target = await _save_upload(file)
    return {"filename": target.name, "path": str(target), **_ingest_and_index(target)}


def _replace_document_index(document_id, source, stage) -> dict:
    global indexer
    previous = _document(document_id)
    stage('parsing')
    parsed = _parse(source, progress=lambda done, total: stage('parsing', phase='pages', completed=done, total=total))
    if parsed["document_id"] != document_id:
        raise HTTPException(409, 'PDF gốc đã thay đổi. Hãy tải PDF này thành tài liệu mới.')
    parsed.update(title=previous.get("title", parsed["title"]), source_path=str(source))
    stage('indexing')
    candidate = _current_indexer().with_replaced_document(
        parsed, progress=lambda phase, done, total: stage('indexing', phase=phase, completed=done, total=total),
    )
    stage('saving')
    path = _current_index_file()
    if path is not None:
        candidate.save(path)
    library = account_library.get()
    if library is None:
        indexer = candidate
    else:
        library.index = candidate
    warnings = [{"page": page["number"], "metadata": page["metadata"]} for page in parsed["pages"]
                if "ocr_error" in page["metadata"] or "layout_error" in page["metadata"]]
    try:
        (document_workspace if library is None else library.documents).save_ir(DocumentIR.model_validate(parsed))
    except (OSError, ValueError):
        warnings.append({"page": 0, "metadata": {"message": "Chỉ mục đã cập nhật nhưng chưa lưu được bản sao dữ liệu PDF."}})
    return {"document_id": document_id, "title": parsed["title"], "page_count": parsed["metadata"]["page_count"],
            "status": parsed["metadata"]["processing_status"], "warnings": warnings}


def _process_upload(job_id, target, reindex_document_id=None):
    job = _data_state().job(job_id)
    started = monotonic()
    last_saved = [0.0]
    def stage(value, **detail):
        changed = job['stage'] != value or job.get('phase') != detail.get('phase')
        job['stage'] = value
        if changed:
            for field in ('phase', 'completed', 'total'):
                job.pop(field, None)
        job.update(detail)
        now = monotonic()
        if changed or now - last_saved[0] >= 1.0:
            job['elapsed_seconds'] = round(now - started)
            _data_state().save_job(job)
            last_saved[0] = now
    try:
        # Serialize processing to bound RAM usage on the demo laptop.
        with processing_lock:
            result = (_ingest_and_index(target, stage) if reindex_document_id is None
                      else _replace_document_index(reindex_document_id, target, stage))
        job.update(stage=result['status'], result=result)
    except Exception as exc:
        job.update(stage='failed', error=exc.detail if isinstance(exc, HTTPException) else str(exc))
    job['elapsed_seconds'] = round(monotonic() - started)
    _data_state().save_job(job)


@app.post('/document-jobs', status_code=202)
async def submit_document(background: BackgroundTasks, file: UploadFile = File(...),
                          request_id: str | None = Query(default=None, pattern=r'^[0-9a-f]{32}$')):
    if request_id:
        existing = _data_state().job(request_id)
        if existing is not None:
            return existing
    target = await _save_upload(file)
    # Another request with the same ID may have completed while reading the file.
    if request_id:
        existing = _data_state().job(request_id)
        if existing is not None:
            target.unlink()
            target.parent.rmdir()
            return existing
    job = {'job_id': request_id or uuid4().hex, 'filename': target.name, 'stage': 'queued'}
    _data_state().save_job(job)
    background.add_task(_process_upload, job['job_id'], target)
    return job


@app.get('/document-jobs/{job_id}')
def upload_job(job_id: str):
    job = _data_state().job(job_id)
    if job is None:
        raise HTTPException(404, 'Không tìm thấy lượt xử lý')
    return job


def _document(document_id):
    document = _current_indexer().documents.get(document_id)
    if document is None:
        raise HTTPException(404, 'Không tìm thấy tài liệu')
    return document


@app.post('/documents/{document_id}/reindex', status_code=202)
def reindex_document(document_id: str, background: BackgroundTasks):
    document = _document(document_id)
    source = _source(document_id)
    with reindex_jobs_lock:
        existing = _data_state().active_reindex_job(document_id)
        if existing is not None:
            return existing
        job = {'job_id': uuid4().hex, 'filename': document.get('title', source.name),
               'stage': 'queued', 'reindex_document_id': document_id}
        _data_state().save_job(job)
    background.add_task(_process_upload, job['job_id'], source, document_id)
    return job


@app.get('/documents')
def list_documents(archived: bool = False):
    archived_ids = _data_state().archived()
    return [{'document_id': d['document_id'], 'title': d.get('title', d['document_id']),
             'page_count': d.get('page_count', len(d.get('pages', []))),
             'status': d.get('metadata', {}).get('processing_status', 'ready'),
             'needs_reindex': d.get('metadata', {}).get('reader_version') != PDF_READER_VERSION}
            for d in _current_indexer().documents.values()
            if (d['document_id'] in archived_ids) == archived]


@app.get('/documents/{document_id}/history')
def document_history(document_id: str):
    _document(document_id)
    return _data_state().history(document_id)


@app.post('/documents/{document_id}/archive')
def archive_document(document_id: str):
    _document(document_id)
    _data_state().archive(document_id)
    return {'status': 'archived'}


@app.post('/documents/{document_id}/restore')
def restore_document(document_id: str):
    _document(document_id)
    _data_state().archive(document_id, restore=True)
    return {'status': 'restored'}


@app.get('/documents/{document_id}')
def get_document(document_id: str):
    return _document(document_id)


@app.get('/documents/{document_id}/status')
def document_status(document_id: str):
    document = _document(document_id)
    return {'document_id': document_id,
            'status': document.get('metadata', {}).get('processing_status', 'ready')}


@app.get('/documents/{document_id}/pages/{page_number}')
def document_page(document_id: str, page_number: int):
    document = _document(document_id)
    page = next((p for p in document.get('pages', []) if p['number'] == page_number), None)
    if page is None:
        raise HTTPException(404, 'Không tìm thấy trang')
    return page


def _source(document_id):
    source = _document(document_id).get('source_path')
    if source is None or not Path(source).is_file():
        raise HTTPException(404, 'PDF gốc không còn trên máy')
    return Path(source)


@app.get('/documents/{document_id}/file')
def source_pdf(document_id: str):
    return FileResponse(_source(document_id), media_type='application/pdf')


@app.get('/documents/{document_id}/outline')
def document_outline(document_id: str):
    source = _source(document_id)
    try:
        return read_pdf_outline(source)
    except (OSError, pymupdf.FileDataError, RuntimeError) as exc:
        raise HTTPException(422, 'Không đọc được mục lục PDF') from exc


@app.get('/documents/{document_id}/pdf-data')
def pdf_data(document_id: str):
    """Binary transport for the in-app reader, separate from browser PDF navigation."""
    return FileResponse(_source(document_id), media_type='application/octet-stream')


@app.get('/documents/{document_id}/pages/{page_number}/image')
def page_image(document_id: str, page_number: int):
    document_page(document_id, page_number)
    with pymupdf.open(_source(document_id)) as pdf:
        pixels = pdf[page_number - 1].get_pixmap(dpi=110, alpha=False)
        return Response(pixels.tobytes('png'), media_type='image/png')


@app.get('/documents/{document_id}/evidence/{evidence_id}/image')
def evidence_image(document_id: str, evidence_id: str, query_id: str | None = None):
    _document(document_id)
    evidence = (
        _data_state().answer_evidence(document_id, query_id, evidence_id)
        if query_id else None
    )
    if evidence is None:
        evidence = _current_indexer().evidence(document_id, evidence_id)
    if evidence is None:
        raise HTTPException(404, 'Không tìm thấy bằng chứng')
    page_number = int(evidence.get('page') or 0)
    if page_number < 1:
        raise HTTPException(404, 'Bằng chứng không có trang nguồn')
    with pymupdf.open(_source(document_id)) as pdf:
        if page_number > len(pdf):
            raise HTTPException(404, 'Không tìm thấy trang nguồn')
        page = pdf[page_number - 1]
        bbox = evidence.get('bbox')
        clip = page.rect
        if bbox:
            clip = pymupdf.Rect(
                float(bbox.get('x0', 0)),
                float(bbox.get('y0', 0)),
                float(bbox.get('x1', page.rect.x1)),
                float(bbox.get('y1', page.rect.y1)),
            ) & page.rect
        if clip.is_empty or clip.width <= 0 or clip.height <= 0:
            raise HTTPException(404, 'Vùng bằng chứng không hợp lệ')
        pixels = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), clip=clip, alpha=False)
        return Response(pixels.tobytes('png'), media_type='image/png')




@app.post("/reasoning")
def reason(payload: dict) -> dict:
    """Prepare grounded answer context from retrieved evidence."""
    return ReasoningPipeline().prepare_answer_context(
        payload.get("evidence", []),
        payload.get("seed_ids", []),
        payload.get("claims", []),
    )


@app.post("/answer")
def answer(payload: dict) -> dict:
    context = ReasoningPipeline().prepare_answer_context(
        payload.get("evidence", []),
        payload.get("seed_ids", []),
        payload.get("claims", []),
    )
    return GroundedAnswerGenerator().generate(
        payload.get("query", ""),
        context.get("evidence", payload.get("evidence", [])),
    )


@app.post("/index")
def index_document(payload: dict) -> dict:
    if payload.get('source_path'):
        _check_local_import(payload['source_path'])
    with processing_lock:
        result = _current_indexer().index(payload)
        _save_index()
    return result


@app.post("/query", response_model=Answer)
def query(payload: QueryRequest) -> dict:
    return _query_answer(payload)


def _query_answer(payload: QueryRequest, history_question: str | None = None, comparison_question: str | None = None,
                  workspace_fact: tuple[str, str] | None = None) -> dict:
    document = None
    if payload.document_id:
        document = _document(payload.document_id)
        if payload.document_id in _data_state().archived():
            raise HTTPException(409, 'Khôi phục tài liệu trước khi đặt câu hỏi')
    elif _data_state().archived():
        raise HTTPException(409, 'Chọn một tài liệu đang hoạt động để đặt câu hỏi')
    with processing_lock:
        result = None
        if (document is not None and not payload.claims and not period_comparison(payload.question)
                and not unmatched_financial_company(payload.question, document)):
            native_query, unit = workspace_fact or (comparison_question or payload.question, None)
            result = exact_financial_answer(
                native_query, document, _current_indexer().elements.values(),
                allow_single_period=bool(workspace_fact or (comparison_question and comparison_question != payload.question)),
                expected_unit=unit,
            )
        if result is None:
            result = QueryPipeline(
                HybridRetrievalService(_current_indexer(), reranker=configured_reranker),
                multimodal_reasoner=configured_multimodal_reasoner,
            ).run(
                payload.question, document_id=payload.document_id,
                top_k=payload.top_k, claims=payload.claims,
            )
    if payload.document_id:
        _data_state().add_answer(payload.document_id, history_question or payload.question, result)
    return result


@app.post("/ingest-and-index")
def ingest_and_index(payload: IngestRequest) -> dict:
    _check_local_import(payload.path)
    return _ingest_and_index(payload.path)


@app.post("/ingest", response_model=DocumentIR)
def ingest(payload: IngestRequest) -> dict:
    """Parse a local PDF into a provenance-preserving document IR."""
    _check_local_import(payload.path)
    return _parse(payload.path)


def _check_local_import(path: str | Path) -> None:
    if Path(path).resolve().is_relative_to(_account_root().resolve()):
        raise HTTPException(403, 'Không thể nhập tệp thuộc kho dữ liệu của tài khoản khác.')


def _require_user(request: Request) -> dict:
    user = getattr(request.state, 'user', None) or application_state.user_for_token(_session_token(request))
    if user is None:
        raise HTTPException(401, 'Phiên đăng nhập đã hết hạn. Vui lòng đăng nhập lại.')
    return user


def _valid_email(value: str) -> bool:
    import re
    return bool(re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value.strip()))


@app.get('/auth/status')
def auth_status(request: Request):
    user = application_state.user_for_token(_session_token(request))
    return {'has_account': application_state.has_account(), 'authenticated': user is not None, 'user': user}


@app.post('/auth/guest', status_code=201)
def enter_guest_mode(request: Request, response: Response):
    token = _session_token(request)
    user = application_state.user_for_token(token)
    if user is not None:
        if not user.get('is_guest'):
            raise HTTPException(409, 'Hãy đăng xuất trước khi dùng chế độ khách.')
        response.status_code = 200
        return {'user': user}
    session = application_state.create_guest_session()
    _set_session_cookie(response, request, session['token'])
    return {'user': session['user']}


@app.post('/auth/register', status_code=201)
def register(payload: dict, response: Response, request: Request):
    email = str(payload.get('email', '')).strip()
    display_name = str(payload.get('display_name', '')).strip()
    password = str(payload.get('password', ''))
    if not _valid_email(email):
        raise HTTPException(422, 'Email không hợp lệ.')
    if len(display_name) < 2 or len(display_name) > 80:
        raise HTTPException(422, 'Tên hiển thị cần từ 2 đến 80 ký tự.')
    if len(password) < 8:
        raise HTTPException(422, 'Mật khẩu cần có ít nhất 8 ký tự.')
    try:
        application_state.create_account(email, display_name, password)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    session = application_state.create_session(email, password)
    _set_session_cookie(response, request, session['token'])
    return session


@app.post('/auth/login')
def login(payload: dict, response: Response, request: Request):
    session = application_state.create_session(
        str(payload.get('email', '')), str(payload.get('password', '')),
    )
    if session is None:
        raise HTTPException(401, 'Email hoặc mật khẩu chưa chính xác.')
    _set_session_cookie(response, request, session['token'])
    return session


def _set_session_cookie(response: Response, request: Request, token: str):
    response.set_cookie('mldi_session', token, httponly=True, samesite='strict',
                        secure=settings.runtime_profile == 'hosted-demo' or request.url.scheme == 'https',
                        max_age=30 * 86400)


@app.post('/auth/logout')
def logout(request: Request, response: Response):
    application_state.delete_session(_session_token(request))
    response.delete_cookie('mldi_session')
    return {'status': 'signed_out'}


@app.get('/profile')
def get_profile(user: dict = Depends(_require_user)):
    return user


@app.put('/profile')
def update_profile(payload: dict, user: dict = Depends(_require_user)):
    if user.get('is_guest'):
        raise HTTPException(403, 'Cần tài khoản để sửa hồ sơ cá nhân.')
    email = str(payload.get('email', '')).strip()
    display_name = str(payload.get('display_name', '')).strip()
    if not _valid_email(email):
        raise HTTPException(422, 'Email không hợp lệ.')
    if len(display_name) < 2 or len(display_name) > 80:
        raise HTTPException(422, 'Tên hiển thị cần từ 2 đến 80 ký tự.')
    bio = payload.get('bio')
    avatar = payload.get('avatar')
    if bio is not None and (not isinstance(bio, str) or len(bio) > 300):
        raise HTTPException(422, 'Giới thiệu tối đa 300 ký tự.')
    if avatar is not None:
        if not isinstance(avatar, str) or len(avatar) > 180000:
            raise HTTPException(422, 'Ảnh đại diện quá lớn.')
        if avatar:
            prefix = 'data:image/jpeg;base64,'
            try:
                if not avatar.startswith(prefix):
                    raise ValueError('Invalid image type')
                raw = base64.b64decode(avatar[len(prefix):], validate=True)
                if not raw.startswith(b'\xff\xd8\xff'):
                    raise ValueError('Invalid JPEG')
                with pymupdf.open(stream=raw, filetype='jpeg') as image:
                    rect = image[0].rect
                    if max(rect.width, rect.height) > 512:
                        raise ValueError('Image too large')
            except (ValueError, RuntimeError, binascii.Error) as exc:
                raise HTTPException(422, 'Ảnh đại diện JPEG không hợp lệ.') from exc
    try:
        updated = application_state.update_profile(user['user_id'], email, display_name, bio, avatar)
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, 'Email này đã được sử dụng.') from exc
    return updated


@app.put('/profile/password')
def update_profile_password(payload: dict, user: dict = Depends(_require_user)):
    if user.get('is_guest'):
        raise HTTPException(403, 'Cần tài khoản để đổi mật khẩu.')
    current_password = str(payload.get('current_password', ''))
    new_password = str(payload.get('new_password', ''))
    if len(new_password) < 8:
        raise HTTPException(422, 'Mật khẩu mới cần có ít nhất 8 ký tự.')
    if not application_state.update_password(user['user_id'], current_password, new_password):
        raise HTTPException(400, 'Mật khẩu hiện tại chưa chính xác.')
    return {'status': 'password_updated'}


@app.get('/settings')
def get_settings(user: dict = Depends(_require_user)):
    return _data_state().settings(user['user_id'])


@app.put('/settings')
def update_settings(payload: dict, user: dict = Depends(_require_user)):
    allowed = {'language', 'theme', 'default_top_k', 'auto_save_notes', 'reader_zoom', 'restore_reading_page', 'note_sort'}
    values = {key: value for key, value in payload.items() if key in allowed}
    if 'language' in values and values['language'] not in ('vi', 'en'):
        raise HTTPException(422, 'Ngôn ngữ không được hỗ trợ.')
    if 'theme' in values and values['theme'] not in ('light', 'dark', 'system'):
        raise HTTPException(422, 'Giao diện không được hỗ trợ.')
    if 'default_top_k' in values and (type(values['default_top_k']) is not int or not 1 <= values['default_top_k'] <= 20):
        raise HTTPException(422, 'Số lượng kết quả cần nằm trong khoảng 1 đến 20.')
    if 'auto_save_notes' in values and not isinstance(values['auto_save_notes'], bool):
        raise HTTPException(422, 'Giá trị tự động lưu sổ tay không hợp lệ.')
    if 'reader_zoom' in values and (type(values['reader_zoom']) is not int or values['reader_zoom'] not in range(50, 251, 25)):
        raise HTTPException(422, 'Mức phóng to không hợp lệ.')
    if 'restore_reading_page' in values and not isinstance(values['restore_reading_page'], bool):
        raise HTTPException(422, 'Tùy chọn khôi phục trang không hợp lệ.')
    if 'note_sort' in values and values['note_sort'] not in ('recent', 'oldest', 'title'):
        raise HTTPException(422, 'Cách sắp xếp không hợp lệ.')
    return _data_state().save_settings(user['user_id'], values)


@app.get('/settings/storage')
def storage_usage(user: dict = Depends(_require_user)):
    def size(path):
        try:
            return path.stat().st_size if path and path.is_file() else 0
        except OSError:
            return 0

    with processing_lock:
        sources = {Path(doc['source_path']).resolve() for doc in _current_indexer().documents.values() if doc.get('source_path')}
        pdf_bytes = sum(size(path) for path in sources)
        index_bytes = size(_current_index_file())
    return {'pdf_bytes': pdf_bytes, 'index_bytes': index_bytes, 'database_bytes': size(_data_state().path)}


@app.get('/workspaces')
def list_workspaces(user: dict = Depends(_require_user)):
    return _data_state().workspaces(user['user_id'])


@app.post('/workspaces', status_code=201)
def create_workspace(payload: dict, user: dict = Depends(_require_user)):
    name = str(payload.get('name', '')).strip()
    description = str(payload.get('description', '')).strip()
    if not 2 <= len(name) <= 100:
        raise HTTPException(422, 'Tên workspace cần từ 2 đến 100 ký tự.')
    if len(description) > 500:
        raise HTTPException(422, 'Mô tả workspace tối đa 500 ký tự.')
    return _data_state().create_workspace(user['user_id'], name, description)


@app.get('/workspaces/{workspace_id}')
def get_workspace(workspace_id: str, user: dict = Depends(_require_user)):
    workspace = _data_state().workspace(user['user_id'], workspace_id)
    if workspace is None:
        raise HTTPException(404, 'Không tìm thấy workspace.')
    workspace['documents'] = [
        {'document_id': identity, 'title': _document(identity).get('title', identity)}
        for identity in workspace['document_ids'] if identity in _current_indexer().documents
    ]
    return workspace


def _workspace_query_documents(workspace_id: str, payload: WorkspaceQueryRequest, user: dict) -> list[str]:
    workspace = get_workspace(workspace_id, user)
    identities = list(dict.fromkeys(payload.document_ids))
    if not set(identities).issubset(workspace['document_ids']):
        raise HTTPException(422, 'Chỉ có thể hỏi các tài liệu thuộc workspace.')
    for identity in identities:
        _document(identity)
        if identity in _data_state().archived():
            raise HTTPException(409, 'Khôi phục tài liệu trước khi đặt câu hỏi.')
    return identities


def _workspace_document_result(identity: str, payload: WorkspaceQueryRequest, lookup: str, comparison_question: str | None = None,
                               workspace_fact: tuple[str, str] | None = None) -> dict:
    try:
        answer = _query_answer(QueryRequest(question=lookup, document_id=identity,
                                            top_k=payload.top_k, claims=payload.claims),
                               history_question=payload.question, comparison_question=comparison_question, workspace_fact=workspace_fact)
        return {'document_id': identity, 'answer': Answer.model_validate(answer).model_dump(mode='json')}
    except HTTPException as exc:
        return {'document_id': identity, 'error': str(exc.detail)}
    except Exception:
        return {'document_id': identity, 'error': 'Không thể tra cứu tài liệu này.'}


def _workspace_synthesis(payload: WorkspaceQueryRequest, results: list[dict], comparison_question: str | None = None) -> dict:
    with processing_lock:
        encode_documents = (configured_embedder.encode_documents
                            if isinstance(configured_embedder, SentenceTransformerTextEmbedder) else None)
        return compare_documents(results, encode_documents, fallback_facts=lambda identity, evidence:
            recover_financial_facts(comparison_question or payload.question, _document(identity).get('source_path'), evidence))


def _workspace_lookup(payload: WorkspaceQueryRequest, identities: list[str], resolved: str | None = None) -> tuple[str, str]:
    question = resolved or payload.question
    if len(identities) <= 1 or payload.claims:
        return question, question
    comparison = normalize_financial_comparison(question, [_current_indexer().documents.get(identity, {}) for identity in identities])
    return document_lookup_question(comparison), comparison


def _workspace_followup(workspace_id, user, payload, identities):
    year = workspace_followup_year(payload.question)
    if not year or payload.claims:
        return None, None
    context = _data_state().workspace_followup_context(user['user_id'], workspace_id)
    resolved = resolve_workspace_followup(year, context, identities)
    if resolved is None:
        raise HTTPException(422, f'Bạn muốn hỏi chỉ tiêu nào cho năm {year} trong các PDF đang chọn?')
    comparison = context['comparisons'][0]
    exact = f"So sánh {comparison['metric']} năm {year} giữa các tài liệu"
    return resolved, (exact, comparison['unit'])


@app.get('/workspaces/{workspace_id}/query/history')
def workspace_query_history(workspace_id: str, user: dict = Depends(_require_user)):
    get_workspace(workspace_id, user)
    return _data_state().workspace_rounds(user['user_id'], workspace_id)


def _record_workspace_result(round_id, ordinal, result):
    identity = result['document_id']
    title = _current_indexer().documents.get(identity, {}).get('title') or identity
    _data_state().save_workspace_round_result(round_id, ordinal, {**result, 'document_title': title})


@app.post('/workspaces/{workspace_id}/query')
def query_workspace(workspace_id: str, payload: WorkspaceQueryRequest, user: dict = Depends(_require_user)):
    identities = _workspace_query_documents(workspace_id, payload, user)
    resolved, workspace_fact = _workspace_followup(workspace_id, user, payload, identities)
    lookup, comparison = _workspace_lookup(payload, identities, resolved)
    round_id = _data_state().start_workspace_round(user['user_id'], workspace_id, payload.question, resolved)
    if round_id is None:
        raise HTTPException(404, 'Không tìm thấy workspace.')
    results = []
    try:
        for ordinal, identity in enumerate(identities):
            result = _workspace_document_result(identity, payload, lookup, comparison, workspace_fact)
            _record_workspace_result(round_id, ordinal, result)
            results.append(result)
        synthesis = _workspace_synthesis(payload, results, comparison)
        _data_state().finish_workspace_round(round_id, 'complete', synthesis)
        response = {'results': results, 'synthesis': synthesis}
        if resolved:
            response['resolved_question'] = resolved
        return response
    except Exception:
        _data_state().finish_workspace_round(round_id, 'failed', error='Không thể tổng hợp kết quả đối chiếu.')
        raise


@app.post('/workspaces/{workspace_id}/query/stream')
def stream_workspace_query(workspace_id: str, payload: WorkspaceQueryRequest, request: Request,
                           user: dict = Depends(_require_user)):
    identities = _workspace_query_documents(workspace_id, payload, user)
    resolved, workspace_fact = _workspace_followup(workspace_id, user, payload, identities)
    lookup, comparison = _workspace_lookup(payload, identities, resolved)

    def line(event: dict) -> str:
        return json.dumps(event, ensure_ascii=False) + '\n'

    async def events():
        round_id = _data_state().start_workspace_round(user['user_id'], workspace_id, payload.question, resolved)
        if round_id is None:
            yield line({'type': 'error', 'error': 'Không tìm thấy workspace.'})
            return
        results = []
        total = len(identities)
        try:
            if resolved:
                yield line({'type': 'context', 'resolved_question': resolved})
            for index, identity in enumerate(identities):
                if await request.is_disconnected():
                    return
                yield line({'type': 'progress', 'stage': 'querying', 'document_id': identity,
                            'completed': index, 'total': total})
                if await request.is_disconnected():
                    return
                result = await run_in_threadpool(_workspace_document_result, identity, payload, lookup, comparison, workspace_fact)
                _record_workspace_result(round_id, index, result)
                results.append(result)
                yield line({'type': 'result', 'result': result})
            if await request.is_disconnected():
                return
            yield line({'type': 'progress', 'stage': 'synthesizing', 'completed': total, 'total': total})
            if await request.is_disconnected():
                return
            synthesis = await run_in_threadpool(_workspace_synthesis, payload, results, comparison)
            _data_state().finish_workspace_round(round_id, 'complete', synthesis)
            yield line({'type': 'complete', 'synthesis': synthesis})
        except Exception:
            _data_state().finish_workspace_round(round_id, 'failed', error='Không thể tổng hợp kết quả đối chiếu.')
            yield line({'type': 'error', 'error': 'Không thể tổng hợp kết quả đối chiếu.'})
        finally:
            _data_state().finish_workspace_round(round_id, 'cancelled')

    return StreamingResponse(events(), media_type='application/x-ndjson',
                             headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})


@app.put('/workspaces/{workspace_id}')
def update_workspace(workspace_id: str, payload: dict, user: dict = Depends(_require_user)):
    name = str(payload.get('name', '')).strip()
    description = str(payload.get('description', '')).strip()
    if not 2 <= len(name) <= 100:
        raise HTTPException(422, 'Tên workspace cần từ 2 đến 100 ký tự.')
    if len(description) > 500:
        raise HTTPException(422, 'Mô tả workspace tối đa 500 ký tự.')
    workspace = _data_state().update_workspace(user['user_id'], workspace_id, name, description)
    if workspace is None:
        raise HTTPException(404, 'Không tìm thấy workspace.')
    return workspace


@app.delete('/workspaces/{workspace_id}')
def delete_workspace(workspace_id: str, user: dict = Depends(_require_user)):
    if not _data_state().delete_workspace(user['user_id'], workspace_id):
        raise HTTPException(404, 'Không tìm thấy workspace.')
    return {'status': 'deleted'}


@app.post('/workspaces/{workspace_id}/documents/{document_id}')
def add_workspace_document(workspace_id: str, document_id: str, user: dict = Depends(_require_user)):
    _document(document_id)
    if not _data_state().attach_document(user['user_id'], workspace_id, document_id):
        raise HTTPException(404, 'Không tìm thấy workspace.')
    return _data_state().workspace(user['user_id'], workspace_id)


@app.delete('/workspaces/{workspace_id}/documents/{document_id}')
def remove_workspace_document(workspace_id: str, document_id: str, user: dict = Depends(_require_user)):
    if not _data_state().detach_document(user['user_id'], workspace_id, document_id):
        raise HTTPException(404, 'Không tìm thấy tài liệu trong workspace.')
    return _data_state().workspace(user['user_id'], workspace_id)


@app.get('/knowledge')
def list_knowledge(search: str = '', user: dict = Depends(_require_user)):
    return _data_state().knowledge_entries(user['user_id'], search)


@app.post('/knowledge', status_code=201)
def create_knowledge(payload: dict, user: dict = Depends(_require_user)):
    title = str(payload.get('title', '')).strip()
    content = str(payload.get('content', '')).strip()
    document_id = payload.get('document_id')
    source_query_id = payload.get('source_query_id')
    if not title or len(title) > 160:
        raise HTTPException(422, 'Tiêu đề cần từ 1 đến 160 ký tự.')
    if not content or len(content) > 30000:
        raise HTTPException(422, 'Nội dung cần từ 1 đến 30.000 ký tự.')
    if document_id:
        _document(str(document_id))
    return _data_state().create_knowledge_entry(
        user['user_id'], title, content, str(document_id) if document_id else None,
        str(source_query_id) if source_query_id else None,
    )


@app.put('/knowledge/{entry_id}')
def update_knowledge(entry_id: str, payload: dict, user: dict = Depends(_require_user)):
    title = str(payload.get('title', '')).strip()
    content = str(payload.get('content', '')).strip()
    if not title or len(title) > 160 or not content or len(content) > 30000:
        raise HTTPException(422, 'Tiêu đề hoặc nội dung sổ tay không hợp lệ.')
    entry = _data_state().update_knowledge_entry(user['user_id'], entry_id, title, content)
    if entry is None:
        raise HTTPException(404, 'Không tìm thấy mục sổ tay.')
    return entry


@app.delete('/knowledge/{entry_id}')
def delete_knowledge(entry_id: str, user: dict = Depends(_require_user)):
    if not _data_state().delete_knowledge_entry(user['user_id'], entry_id):
        raise HTTPException(404, 'Không tìm thấy mục sổ tay.')
    return {'status': 'deleted'}


@app.get('/history')
def list_all_history(search: str = '', limit: int = Query(default=100, ge=1, le=500), user: dict = Depends(_require_user)):
    items = _data_state().all_history(search, limit)
    for item in items:
        document = _current_indexer().documents.get(item['document_id']) if item['document_id'] else None
        item['document_title'] = document.get('title', item['document_id']) if document else 'Tài liệu đã bị xóa'
    return items


@app.get('/dashboard')
def dashboard(user: dict = Depends(_require_user)):
    counts = _data_state().dashboard_counts(user['user_id'])
    documents = list_documents(False)
    archived_documents = list_documents(True)
    recent_history = _data_state().all_history(limit=5)
    for item in recent_history:
        document = _current_indexer().documents.get(item['document_id']) if item['document_id'] else None
        item['document_title'] = document.get('title', item['document_id']) if document else 'Tài liệu đã bị xóa'
    return {
        'metrics': {
            'documents': len(documents),
            'archived_documents': len(archived_documents),
            **counts,
        },
        'recent_documents': documents[:5],
        'recent_workspaces': _data_state().workspaces(user['user_id'])[:4],
        'recent_knowledge': _data_state().knowledge_entries(user['user_id'])[:4],
        'recent_history': recent_history,
    }
