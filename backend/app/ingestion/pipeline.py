from __future__ import annotations

from pathlib import Path

import pymupdf

from app.ingestion.preflight import preflight_pdf
from .layout import extract_native, extract_tables
from .routing import text_quality
from .structure import build_structure
from .scan_layout import analyze_scan_layout
from .table_reconstruction import reconstruct_ruled_tables


class DocumentIngestionPipeline:
    """Create a document representation while preserving page provenance."""

    def __init__(self, ocr=None):
        self.ocr = ocr

    def ingest(self, path: str | Path) -> dict:
        report = preflight_pdf(path)
        pages: list[dict] = []
        elements: list[dict] = []

        with pymupdf.open(path) as document:
            for index, page in enumerate(document):
                page_number = index + 1
                page_elements: list[dict] = []
                raw_text = page.get_text("text")
                quality = text_quality(raw_text)
                needs_ocr = not raw_text.strip() or quality < 0.85
                page_metadata = {"route": "scanned" if not raw_text.strip() else
                                 ("text_corrupt" if needs_ocr else "native"),
                                 "text_quality": quality,
                                 "ocr_required": needs_ocr, "ocr_applied": False}
                extracted = extract_native(page)
                if needs_ocr:
                    try:
                        if self.ocr is None:
                            raise RuntimeError("OCR provider is not configured")
                        ocr_elements = self.ocr.extract(page)
                        if ocr_elements:
                            extracted = [e for e in extracted if e["type"] == "figure"]
                            scanned = analyze_scan_layout(ocr_elements, page.rect.width)
                            # Conservative scan-table extraction. Failure is isolated to this
                            # optional enhancement; text OCR stays available.
                            try:
                                tables = reconstruct_ruled_tables(page, self.ocr)
                                if tables:
                                    def inside_table(item):
                                        bb = item.get("bbox")
                                        if not bb:
                                            return False
                                        cx = (bb["x0"] + bb["x1"]) / 2
                                        cy = (bb["y0"] + bb["y1"]) / 2
                                        return any(t["bbox"]["x0"] <= cx <= t["bbox"]["x1"] and
                                                   t["bbox"]["y0"] <= cy <= t["bbox"]["y1"]
                                                   for t in tables)
                                    scanned = [e for e in scanned if not inside_table(e)]
                                    scanned.extend(tables)
                                    scanned.sort(key=lambda e: (e["bbox"]["y0"], e["bbox"]["x0"]))
                                    page_metadata["scan_tables"] = len(tables)
                            except (ImportError, RuntimeError, ValueError) as exc:
                                page_metadata["table_warning"] = str(exc)
                            extracted.extend(scanned)
                        page_metadata["ocr_applied"] = bool(ocr_elements)
                        if not ocr_elements:
                            page_metadata["ocr_error"] = "OCR returned no text"
                    except Exception as exc:
                        page_metadata["ocr_error"] = str(exc)
                else:
                    figures = [e for e in extracted if e["type"] == "figure"]
                    if figures:
                        page_metadata["route"] = "complex"
                        page_metadata["ocr_required"] = True
                        for figure in figures:
                            try:
                                if self.ocr is None:
                                    raise RuntimeError("OCR provider is not configured")
                                region = tuple(figure["bbox"][k] for k in ("x0", "y0", "x1", "y1"))
                                extracted.extend(self.ocr.extract(page, clip=region))
                                page_metadata["ocr_applied"] = True
                            except Exception as exc:
                                page_metadata["ocr_error"] = str(exc)
                    try:
                        extracted.extend(extract_tables(page))
                    except Exception as exc:
                        page_metadata["layout_error"] = str(exc)
                for block_index, item in enumerate(extracted):
                    element = {**item,
                               "element_id": f"{report.sha256}:page:{page_number}:block:{block_index}",
                               "page": page_number}
                    page_elements.append(element)
                    elements.append(element)
                pages.append(
                    {
                        "number": page_number,
                        "width": page.rect.width,
                        "height": page.rect.height,
                        "raw_text": raw_text,
                        "metadata": page_metadata,
                        "elements": page_elements,
                    }
                )

        sections, relations = build_structure(report.sha256, elements, report.page_count)
        return {
            "document_id": report.sha256,
            "title": report.title,
            "page_count": report.page_count,
            "source_path": str(Path(path).resolve()),
            "sha256": report.sha256,
            "kind": report.document_kind,
            "metadata": {**report.model_dump(), "processing_status":
                         "partial" if any("ocr_error" in p["metadata"] or
                                          "layout_error" in p["metadata"] for p in pages)
                         else "ready"},
            "pages": pages,
            "elements": elements,
            "sections": sections,
            "relations": relations,
        }
