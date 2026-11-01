"""Verify that upload ingestion can persist and reload the complete DocumentIR."""
from pathlib import Path

from app.api import main
from app.ingestion.pipeline import DocumentIngestionPipeline
from app.storage.workspace import DocumentWorkspace


def test_persist_document_ir_and_original_pdf(tmp_path, sample_native_pdf, monkeypatch):
    workspace = DocumentWorkspace(tmp_path)
    monkeypatch.setattr(main, "document_workspace", workspace)

    parsed = DocumentIngestionPipeline().ingest(sample_native_pdf)
    result = main._persist_document(parsed, sample_native_pdf)
    document_id = result["document_id"]

    saved_pdf = workspace.source_path(document_id)
    saved_ir = workspace.load_ir(document_id)

    assert saved_pdf.is_file()
    assert saved_pdf.read_bytes() == Path(sample_native_pdf).read_bytes()
    assert Path(result["source_path"]).resolve() == saved_pdf.resolve()
    assert saved_ir.document_id == document_id
    assert len(saved_ir.pages) == len(result["pages"])
    assert [e.content for p in saved_ir.pages for e in p.elements] == [
        e["content"] for p in result["pages"] for e in p["elements"]
    ]
    assert [e.bbox.model_dump() if e.bbox else None
            for p in saved_ir.pages for e in p.elements] == [
        e.get("bbox") for p in result["pages"] for e in p["elements"]
    ]
