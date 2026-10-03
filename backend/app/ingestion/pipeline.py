from __future__ import annotations

from pathlib import Path

import pymupdf

from app.ingestion.preflight import preflight_pdf


class DocumentIngestionPipeline:
    """Create a document representation while preserving page provenance."""

    def ingest(self, path: str | Path) -> dict:
        report = preflight_pdf(path)
        pages: list[dict] = []
        elements: list[dict] = []

        with pymupdf.open(path) as document:
            for index, page in enumerate(document):
                page_number = index + 1
                page_elements: list[dict] = []
                for block_index, block in enumerate(page.get_text("blocks")):
                    x0, y0, x1, y1, text, *_ = block
                    content = text.strip()
                    if not content:
                        continue
                    element = {
                        "element_id": f"{report.sha256}:page:{page_number}:block:{block_index}",
                        "page": page_number,
                        "bbox": {"x0": x0, "y0": y0, "x1": x1, "y1": y1},
                        "content": content,
                        "type": "text",
                        "provenance": ["pdf_native:block"],
                    }
                    page_elements.append(element)
                    elements.append(element)
                pages.append(
                    {
                        "number": page_number,
                        "width": page.rect.width,
                        "height": page.rect.height,
                        "raw_text": page.get_text("text"),
                        "elements": page_elements,
                    }
                )

        return {
            "document_id": report.sha256,
            "title": report.title,
            "kind": report.document_kind,
            "metadata": report.model_dump(),
            "pages": pages,
            "elements": elements,
        }
