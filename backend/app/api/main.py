from __future__ import annotations

from pathlib import Path
from uuid import uuid4
from time import monotonic
import pymupdf
from threading import RLock

from fastapi import FastAPI, File, UploadFile, HTTPException, Response, BackgroundTasks
from fastapi.responses import FileResponse

from app.config import Settings
from app.reasoning.pipeline import ReasoningPipeline
from app.reasoning.generator import GroundedAnswerGenerator
from app.reasoning.multimodal_reasoner import create_multimodal_reasoner
from app.ingestion.pipeline import DocumentIngestionPipeline
from app.ingestion.ocr import create_ocr
from app.indexing.indexer import HierarchicalIndexer
from app.indexing.text_embeddings import create_text_embedder
from app.indexing.visual_embeddings import create_visual_embedder
from app.query.pipeline import QueryPipeline
from app.retrieval.service import HybridRetrievalService
from app.retrieval.reranker import create_reranker
from app.runtime.model_manager import ModelManager, ModelNotInstalledError, UnknownProfileError
from app.models.api import QueryRequest, IngestRequest
from app.models.answer import Answer
from app.models.document import DocumentIR
from app.api.state import AppState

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
index_file: Path | None = settings.data_dir / "indexes" / "hierarchical-index.json"
indexer = (
    HierarchicalIndexer.load(
        index_file,
        embedder=configured_embedder,
        visual_embedder=configured_visual_embedder,
        vector_store_provider=settings.vector_store_provider,
    )
    if index_file.exists()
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
    document = indexer.documents.get(document_id) if document_id else None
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
upload_dir = Path("workspace/uploads")
application_state = AppState(settings.data_dir / 'application.sqlite')
application_state.recover_interrupted_jobs()
processing_lock = RLock()
model_processing_lock = RLock()
model_download_jobs: dict[str, dict] = {}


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
    if index_file is not None:
        indexer.save(index_file)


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
            'vector_store_provider': indexer.vector_store_provider,
            'layout_provider': 'heuristic',
            'reasoner': getattr(configured_multimodal_reasoner, 'provider', 'none'),
            'indexed_documents': len(indexer.documents),
            'persistence_enabled': index_file is not None}


@app.get('/model-runtime')
def model_runtime_status():
    payload = model_manager.status()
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
        indexed = indexer.index(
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
    upload_dir.mkdir(parents=True, exist_ok=True)
    destination = upload_dir / uuid4().hex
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


def _process_upload(job_id, target):
    job = application_state.job(job_id)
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
            application_state.save_job(job)
            last_saved[0] = now
    try:
        # Serialize processing to bound RAM usage on the demo laptop.
        with processing_lock:
            result = _ingest_and_index(target, stage)
        job.update(stage=result['status'], result=result)
    except Exception as exc:
        job.update(stage='failed', error=exc.detail if isinstance(exc, HTTPException) else str(exc))
    job['elapsed_seconds'] = round(monotonic() - started)
    application_state.save_job(job)


@app.post('/document-jobs', status_code=202)
async def submit_document(background: BackgroundTasks, file: UploadFile = File(...)):
    target = await _save_upload(file)
    job = {'job_id': uuid4().hex, 'filename': target.name, 'stage': 'queued'}
    application_state.save_job(job)
    background.add_task(_process_upload, job['job_id'], target)
    return job


@app.get('/document-jobs/{job_id}')
def upload_job(job_id: str):
    job = application_state.job(job_id)
    if job is None:
        raise HTTPException(404, 'Không tìm thấy lượt xử lý')
    return job


def _document(document_id):
    document = indexer.documents.get(document_id)
    if document is None:
        raise HTTPException(404, 'Không tìm thấy tài liệu')
    return document


@app.get('/documents')
def list_documents(archived: bool = False):
    archived_ids = application_state.archived()
    return [{'document_id': d['document_id'], 'title': d.get('title', d['document_id']),
             'page_count': d.get('page_count', len(d.get('pages', []))),
             'status': d.get('metadata', {}).get('processing_status', 'ready')}
            for d in indexer.documents.values()
            if (d['document_id'] in archived_ids) == archived]


@app.get('/documents/{document_id}/history')
def document_history(document_id: str):
    _document(document_id)
    return application_state.history(document_id)


@app.post('/documents/{document_id}/archive')
def archive_document(document_id: str):
    _document(document_id)
    application_state.archive(document_id)
    return {'status': 'archived'}


@app.post('/documents/{document_id}/restore')
def restore_document(document_id: str):
    _document(document_id)
    application_state.archive(document_id, restore=True)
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
def evidence_image(document_id: str, evidence_id: str):
    _document(document_id)
    evidence = indexer.evidence(document_id, evidence_id)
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
    with processing_lock:
        result = indexer.index(payload)
        _save_index()
    return result


@app.post("/query", response_model=Answer)
def query(payload: QueryRequest) -> dict:
    if payload.document_id:
        _document(payload.document_id)
        if payload.document_id in application_state.archived():
            raise HTTPException(409, 'Khôi phục tài liệu trước khi đặt câu hỏi')
    elif application_state.archived():
        raise HTTPException(409, 'Chọn một tài liệu đang hoạt động để đặt câu hỏi')
    with processing_lock:
        result = QueryPipeline(
            HybridRetrievalService(indexer, reranker=configured_reranker),
            multimodal_reasoner=configured_multimodal_reasoner,
        ).run(
            payload.question, document_id=payload.document_id,
            top_k=payload.top_k, claims=payload.claims,
        )
    if payload.document_id:
        application_state.add_answer(payload.document_id, payload.question, result)
    return result


@app.post("/ingest-and-index")
def ingest_and_index(payload: IngestRequest) -> dict:
    return _ingest_and_index(payload.path)


@app.post("/ingest", response_model=DocumentIR)
def ingest(payload: IngestRequest) -> dict:
    """Parse a local PDF into a provenance-preserving document IR."""
    return _parse(payload.path)
