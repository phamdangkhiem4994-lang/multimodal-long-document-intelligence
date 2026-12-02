from __future__ import annotations

from pathlib import Path
from typing import Callable

import pymupdf

from app.ingestion.preflight import preflight_pdf
from .layout import extract_native, extract_tables, extract_vector_formulas
from .routing import text_quality
from .structure import build_structure
from .scan_layout import analyze_scan_layout
from .table_reconstruction import reconstruct_ruled_tables
from .vector_charts import extract_vector_charts


PDF_READER_VERSION = 1


class DocumentIngestionPipeline:
    """Create a document representation while preserving page provenance."""

    def __init__(self, ocr=None):
        self.ocr = ocr

    def ingest(self, path: str | Path, progress: Callable[[int, int], None] | None = None) -> dict:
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
                    # Hairline image strips are decorations; keep them as visual
                    # evidence but avoid spawning OCR for regions too thin for text.
                    figures = [e for e in extracted if e["type"] == "figure"
                               and min(e['bbox']['x1'] - e['bbox']['x0'],
                                       e['bbox']['y1'] - e['bbox']['y0']) >= 2]
                    if figures:
                        page_metadata["route"] = "complex"
                        page_metadata["ocr_required"] = True
                        # Busy pages may contain dozens of tiny image tiles.
                        # One page render retains text/bboxes while bounding calls.
                        ocr_regions = [None] if len(figures) > 8 else [
                            tuple(figure["bbox"][k] for k in ("x0", "y0", "x1", "y1"))
                            for figure in figures]
                        page_metadata['ocr_mode'] = 'page' if len(figures) > 8 else 'regions'
                        try:
                            if self.ocr is None:
                                raise RuntimeError("OCR provider is not configured")
                            if len(ocr_regions) > 1 and hasattr(self.ocr, "extract_many"):
                                region_results = self.ocr.extract_many(page, ocr_regions)
                                if len(region_results) != len(ocr_regions):
                                    raise RuntimeError("OCR returned an unexpected number of regions")
                            else:
                                region_results = []
                                for region in ocr_regions:
                                    try:
                                        region_results.append(self.ocr.extract(page, clip=region))
                                    except Exception as exc:
                                        region_results.append(exc)
                        except Exception as exc:
                            region_results = [exc]
                        for region_result in region_results:
                            try:
                                if isinstance(region_result, Exception):
                                    raise region_result
                                extracted.extend(region_result)
                                page_metadata["ocr_applied"] = True
                            except Exception as exc:
                                page_metadata["ocr_error"] = str(exc)
                    try:
                        extracted.extend(extract_tables(page))
                    except Exception as exc:
                        page_metadata["layout_error"] = str(exc)
                    try:
                        extracted.extend(extract_vector_charts(page))
                    except Exception as exc:
                        page_metadata.setdefault("layout_error", str(exc))
                extracted.extend(extract_vector_formulas(page))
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
                if progress is not None:
                    progress(page_number, report.page_count)

        sections, relations = build_structure(report.sha256, elements, report.page_count)
        return {
            "document_id": report.sha256,
            "title": report.title,
            "page_count": report.page_count,
            "source_path": str(Path(path).resolve()),
            "sha256": report.sha256,
            "kind": report.document_kind,
            "metadata": {**report.model_dump(), "reader_version": PDF_READER_VERSION, "processing_status":
                         "partial" if any("ocr_error" in p["metadata"] or
                                          "layout_error" in p["metadata"] for p in pages)
                         else "ready"},
            "pages": pages,
            "elements": elements,
            "sections": sections,
            "relations": relations,
        }
