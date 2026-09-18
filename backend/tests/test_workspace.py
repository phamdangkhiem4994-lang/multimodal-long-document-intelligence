from app.models.document import DocumentIR
from app.storage.workspace import DocumentWorkspace


def test_workspace_persists_ir(tmp_path):
    ws = DocumentWorkspace(tmp_path)
    ws.save_ir(DocumentIR(document_id="d1", title="x", page_count=0))
    assert ws.load_ir("d1").title == "x"
    assert ws.document_dir("d1").name == "d1"


def test_workspace_tracks_status(tmp_path):
    ws = DocumentWorkspace(tmp_path)
    ws.save_status("d1", {"stage": "indexing", "progress": 0.6})
    assert ws.load_status("d1")["stage"] == "indexing"

