from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, UploadFile

from app.config import Settings
from app.reasoning.pipeline import ReasoningPipeline
from app.reasoning.generator import GroundedAnswerGenerator
from app.ingestion.pipeline import DocumentIngestionPipeline
from app.indexing.indexer import HierarchicalIndexer
from app.indexing.text_embeddings import create_text_embedder
from app.query.pipeline import QueryPipeline
from app.retrieval.service import HybridRetrievalService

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


def _ingest_and_index(path: str | Path) -> dict:
    document = DocumentIngestionPipeline().ingest(path)
    indexed = indexer.index(document)
    _save_index()
    return {
        "document_id": document["document_id"],
        "title": document["title"],
        "kind": document["kind"],
        "page_count": document["metadata"]["page_count"],
        "elements": indexed["elements"],
        "status": "ready",
    }


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)) -> dict:
    """Save, parse and index an uploaded PDF for immediate querying."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = upload_dir / Path(file.filename or "document.pdf").name
    target.write_bytes(await file.read())
    return {"filename": target.name, "path": str(target), **_ingest_and_index(target)}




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


@app.post("/query")
def query(payload: dict) -> dict:
    return QueryPipeline(HybridRetrievalService(indexer)).run(
        payload["question"],
        document_id=payload.get("document_id"),
        top_k=max(1, min(int(payload.get("top_k", 5)), 50)),
        claims=payload.get("claims", []),
    )


@app.post("/ingest-and-index")
def ingest_and_index(payload: dict) -> dict:
    return _ingest_and_index(payload["path"])


@app.post("/ingest")
def ingest(payload: dict) -> dict:
    """Parse a local PDF into a provenance-preserving document IR."""
    return DocumentIngestionPipeline().ingest(payload["path"])
