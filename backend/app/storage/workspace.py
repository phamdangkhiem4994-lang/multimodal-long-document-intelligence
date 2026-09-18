from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from app.models.document import DocumentIR


class DocumentWorkspace:
    def __init__(self, root: str | Path):
        root_path = Path(root)
        self.root = root_path if root_path.name == "documents" else root_path / "documents"
        self.root.mkdir(parents=True, exist_ok=True)

    def document_dir(self, document_id: str) -> Path:
        path = self.root / document_id
        path.mkdir(parents=True, exist_ok=True)
        for name in ("pages", "indexes", "cache"):
            (path / name).mkdir(exist_ok=True)
        return path

    def source_path(self, document_id: str) -> Path:
        return self.document_dir(document_id) / "source.pdf"

    def save_source(self, document_id: str, source: str | Path) -> Path:
        target = self.source_path(document_id)
        source_path = Path(source)
        if source_path.resolve() != target.resolve():
            shutil.copy2(source_path, target)
        return target

    def save_ir(self, ir: DocumentIR) -> Path:
        path = self.document_dir(ir.document_id) / "ir.json"
        path.write_text(ir.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load_ir(self, document_id: str) -> DocumentIR:
        path = self.document_dir(document_id) / "ir.json"
        return DocumentIR.model_validate_json(path.read_text(encoding="utf-8"))

    def save_status(self, document_id: str, status: dict[str, Any]) -> Path:
        path = self.document_dir(document_id) / "status.json"
        path.write_text(
            json.dumps(status, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    def load_status(self, document_id: str) -> dict[str, Any]:
        path = self.document_dir(document_id) / "status.json"
        if not path.exists():
            return {"stage": "unknown", "progress": 0.0}
        return json.loads(path.read_text(encoding="utf-8"))

    def list_document_ids(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())

    def delete_document(self, document_id: str) -> None:
        path = self.root / document_id
        if path.exists():
            shutil.rmtree(path)

