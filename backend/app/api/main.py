from __future__ import annotations

from pathlib import Path
from uuid import uuid4
import pymupdf
from threading import RLock

from fastapi import FastAPI, File, UploadFile, HTTPException, Response, BackgroundTasks
from fastapi.responses import FileResponse

from app.config import Settings
from app.reasoning.pipeline import ReasoningPipeline
from app.reasoning.generator import GroundedAnswerGenerator
from app.ingestion.pipeline import DocumentIngestionPipeline
from app.ingestion.ocr import create_ocr
from app.indexing.indexer import HierarchicalIndexer
from app.indexing.text_embeddings import create_text_embedder
from app.query.pipeline import QueryPipeline
from app.retrieval.service import HybridRetrievalService
from app.models.api import QueryRequest, IngestRequest
from app.models.answer import Answer
from app.models.document import DocumentIR
from app.api.state import AppState
from app.storage.workspace import DocumentWorkspace

app = FastAPI(title="Multimodal Long-Document Intelligence")
settings = Settings.from_env()
configured_embedder = create_text_embedder(
    settings.text_embedding_provider,
    model_path=settings.text_embedding_model_path,
    device=settings.text_embedding_device,
)
index_file: Path | None = settings.data_dir / "indexes" / "hierarchical-index.json"
indexer = (
    HierarchicalIndexer.load(index_file, embedder=configured_embedder)
    if index_file.exists()
    else HierarchicalIndexer(embedder=configured_embedder)
)
upload_dir = Path("workspace/uploads")
application_state = AppState(settings.data_dir / 'application.sqlite')
document_workspace = DocumentWorkspace(settings.data_dir)
application_state.recover_interrupted_jobs()
processing_lock = RLock()


def reset_index(
    embedder=None,
    *,
    persistence_path: str | Path | None = None,
    load_existing: bool = False,
) -> None:
    global indexer, index_file
    index_file = Path(persistence_path) if persistence_path is not None else None
    if load_existing:
        if index_file is None or not index_file.exists():
            raise FileNotFoundError(index_file)
        indexer = HierarchicalIndexer.load(index_file, embedder=embedder)
    else:
        indexer = HierarchicalIndexer(embedder=embedder)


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
            'ocr_provider': settings.ocr_provider, 'ocr_language': settings.ocr_language,
            'layout_provider': 'heuristic', 'reasoner': 'extractive',
            'indexed_documents': len(indexer.documents),
            'persistence_enabled': index_file is not None}


def _ingestion_pipeline():
    return DocumentIngestionPipeline(ocr=create_ocr(
        settings.ocr_provider, settings.ocr_language, settings.tesseract_executable,
        settings.tessdata_dir,
    ))


def _parse(path):
    try:
        return _ingestion_pipeline().ingest(path)
    except FileNotFoundError:
        raise HTTPException(404, 'Không tìm thấy PDF')
    except (pymupdf.FileDataError, RuntimeError, ValueError) as exc:
        raise HTTPException(400, f'Không xử lý được PDF: {exc}')



def _persist_document(document: dict, original_path: str | Path) -> dict:
    """Keep the PDF and complete DocumentIR together for later recovery."""
    source = document_workspace.save_source(document["document_id"], original_path)
    document["source_path"] = str(source.resolve())
    document_workspace.save_ir(DocumentIR.model_validate(document))
    return document


def _ingest_and_index(path: str | Path, stage=None) -> dict:
    if stage:
        stage('parsing')
    document = _parse(path)
    if stage:
        stage('indexing')
    with processing_lock:
        _persist_document(document, path)
        indexed = indexer.index(document)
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
    def stage(value):
        job['stage'] = value
        application_state.save_job(job)
    try:
        # Serialize processing to bound RAM usage on the demo laptop.
        with processing_lock:
            result = _ingest_and_index(target, stage)
        job.update(stage=result['status'], result=result)
    except Exception as exc:
        job.update(stage='failed', error=exc.detail if isinstance(exc, HTTPException) else str(exc))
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
        result = QueryPipeline(HybridRetrievalService(indexer)).run(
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
