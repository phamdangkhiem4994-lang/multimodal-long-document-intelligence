from __future__ import annotations

from pathlib import Path
from uuid import uuid4
import pymupdf

from fastapi import FastAPI, File, UploadFile, HTTPException, Response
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


def _ingest_and_index(path: str | Path) -> dict:
    document = _parse(path)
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


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)) -> dict:
    """Save, parse and index an uploaded PDF for immediate querying."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    destination = upload_dir / uuid4().hex
    destination.mkdir()
    target = destination / Path(file.filename or "document.pdf").name
    target.write_bytes(await file.read())
    return {"filename": target.name, "path": str(target), **_ingest_and_index(target)}


def _document(document_id):
    document = indexer.documents.get(document_id)
    if document is None:
        raise HTTPException(404, 'Không tìm thấy tài liệu')
    return document


@app.get('/documents')
def list_documents():
    return [{'document_id': d['document_id'], 'title': d.get('title', d['document_id']),
             'page_count': d.get('page_count', len(d.get('pages', []))),
             'status': d.get('metadata', {}).get('processing_status', 'ready')}
            for d in indexer.documents.values()]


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
    result = indexer.index(payload)
    _save_index()
    return result


@app.post("/query", response_model=Answer)
def query(payload: QueryRequest) -> dict:
    if payload.document_id:
        _document(payload.document_id)
    return QueryPipeline(HybridRetrievalService(indexer)).run(
        payload.question,
        document_id=payload.document_id,
        top_k=payload.top_k,
        claims=payload.claims,
    )


@app.post("/ingest-and-index")
def ingest_and_index(payload: IngestRequest) -> dict:
    return _ingest_and_index(payload.path)


@app.post("/ingest", response_model=DocumentIR)
def ingest(payload: IngestRequest) -> dict:
    """Parse a local PDF into a provenance-preserving document IR."""
    return _parse(payload.path)
