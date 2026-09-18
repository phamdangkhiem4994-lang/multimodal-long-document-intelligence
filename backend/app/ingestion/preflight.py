from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pymupdf
from pydantic import BaseModel, ConfigDict, Field


class PreflightReport(BaseModel):
    model_config = ConfigDict(extra="allow")

    path: str
    sha256: str
    page_count: int
    document_kind: str
    text_coverage: float
    pages_with_text: int
    pages_with_images: int
    title: str
    metadata: dict[str, Any] = Field(default_factory=dict)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preflight_pdf(path: str | Path) -> PreflightReport:
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)

    pages_with_text = 0
    pages_with_images = 0
    metadata: dict[str, Any] = {}
    with pymupdf.open(pdf_path) as doc:
        page_count = doc.page_count
        metadata = {k: v for k, v in (doc.metadata or {}).items() if v}
        for page in doc:
            if page.get_text("text").strip():
                pages_with_text += 1
            if page.get_images(full=True):
                pages_with_images += 1

    coverage = pages_with_text / page_count if page_count else 0.0
    if coverage == 0:
        kind = "scanned"
    elif coverage >= 0.98:
        kind = "native"
    else:
        kind = "hybrid"

    title = str(metadata.get("title") or pdf_path.stem)
    return PreflightReport(
        path=str(pdf_path),
        sha256=_sha256(pdf_path),
        page_count=page_count,
        document_kind=kind,
        text_coverage=coverage,
        pages_with_text=pages_with_text,
        pages_with_images=pages_with_images,
        title=title,
        metadata=metadata,
    )
