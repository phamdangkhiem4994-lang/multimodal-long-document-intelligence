from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

import pymupdf

from app.ingestion.layout import extract_tables, table_cell_bboxes, table_rows_match
from app.reasoning.answer_selection import (
    entity_ownership_row_match, focus_tokens, matrix_difference_request, matrix_header_recovery_candidate,
    matrix_lookup, ownership_request,
)
from app.reasoning.answer_selection import table_footnote_markers, table_footnote_texts
from .context_expansion import expand_context
from .chart_resolver import resolve_horizontal_year_labels, resolve_labeled_horizontal_value, resolve_percentage_from_legend
from .reranker import CandidateReranker


@dataclass
class RetrievalResult:
    evidence: list[dict[str, Any]] = field(default_factory=list)
    query: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class HybridRetrievalService:
    def __init__(self, indexer: Any | None = None, reranker: CandidateReranker | None = None) -> None:
        self.indexer = indexer
        self.reranker = reranker or CandidateReranker()

    @staticmethod
    def _targeted_text_queries(query: str) -> list[str]:
        """Recover exact report terminology lost in verbose/paraphrased questions."""
        lowered = query.casefold()
        variants = []
        for phrase in ("lợi nhuận sau thuế", "lợi nhuận trước thuế", "doanh thu thuần"):
            if phrase in lowered:
                variants.append(phrase)
        if (re.search(r"\b(?:ba|3)\s+(?:lĩnh vực|trụ cột)\b", lowered)
                and any(term in lowered for term in ("trọng tâm", "chính", "kinh doanh", "trụ cột"))):
            variants.append("ba trụ cột chính")
        return variants

    def _ownership_row_hits(self, query: str, document_id: str | None) -> list[dict]:
        """Recall exact legal-entity table rows lost to BM25 length normalization.

        These are candidate hints only: the answer pipeline still checks the
        real table headers and cell values before grounding a percentage.
        """
        if self.indexer is None or not ownership_request(query):
            return []
        hits = []
        for key, item in getattr(self.indexer, "elements", {}).items():
            if document_id is not None and item.get("document_id") != document_id:
                continue
            if not entity_ownership_row_match(query, item):
                continue
            hits.append({**item, "id": item["evidence_id"],
                         "_index_key": key, "score": 1.0})
        return hits

    def _matrix_hits(self, query: str, document_id: str | None, *, restrict_pages: bool = True) -> list[dict]:
        """Recall matrices by cell labels, including detached PDF headers."""
        pages = self.requested_pages(query) if restrict_pages else set()
        entries = [(key, item) for key, item in getattr(self.indexer, 'elements', {}).items()
                   if item.get('type') == 'table'
                   and (not pages or item.get('page') in pages)
                   and (document_id is None or item.get('document_id') == document_id)]
        legacy = [(key, item) for key, item in entries if matrix_header_recovery_candidate(query, item)]
        hydrated = dict(zip((key for key, _ in legacy),
                            self.recover_matrix_headers([item for _, item in legacy]))) if legacy else {}
        hits = []
        for key, item in entries:
            item = hydrated.get(key, item)
            recognized, answer = matrix_lookup(query, [item])
            if recognized:
                hits.append({**item, 'id': item['evidence_id'], '_index_key': key,
                             'score': 1.0 if answer else 0.5})
        return hits

    def matrix_comparison_evidence(self, query: str, document_id: str | None) -> list[dict] | None:
        """Resolve numeric table comparisons before embedding and reranking the question."""
        if not document_id or not matrix_difference_request(query) or re.search(
            r"\b(?:biểu đồ|đồ thị|hình|chart|graph|figure)\b", query, re.I,
        ):
            return None
        hits = self._matrix_hits(query, document_id)
        if not hits:
            # An identified matrix on a different page is a scope failure,
            # never evidence for the requested page.
            if self.requested_pages(query) and self._matrix_hits(query, document_id, restrict_pages=False):
                return []
            return None
        return [{key: value for key, value in hit.items() if key not in {"id", "_index_key", "score"}} for hit in hits]

    def table_footnote(self, query: str, document_id: str | None) -> tuple[str, dict] | None:
        requested_pages = self.requested_pages(query)
        matches: dict[str, dict] = {}
        for identity, document in getattr(self.indexer, 'documents', {}).items():
            if document_id is not None and identity != document_id:
                continue
            for page in document.get('pages', []):
                if requested_pages and page['number'] not in requested_pages:
                    continue
                positioned = [item for item in page.get('elements', []) if item.get('bbox')]
                tables = [item for item in positioned if item.get('type') == 'table']
                for table in tables:
                    markers = table_footnote_markers(query, table)
                    if len(markers) != 1:
                        continue
                    marker = next(iter(markers))
                    box = table['bbox']
                    below = box['y1']
                    # Stop before a second table in the same column.
                    stop = min((other['bbox']['y0'] for other in tables
                                if below <= other['bbox']['y0']
                                and other['bbox']['x0'] < box['x1'] and other['bbox']['x1'] > box['x0']),
                               default=below + 96)
                    for item in positioned:
                        location = item['bbox']
                        if (item.get('type') != 'text' or not item.get('element_id')
                                or not below <= location['y0'] < min(stop, below + 96)
                                or not box['x0'] - 6 <= location['x0'] < box['x1']):
                            continue
                        for text in table_footnote_texts(item.get('content') or '', marker):
                            note = self.indexer.evidence(identity, item['element_id'])
                            if note:
                                matches.setdefault(text, note)
        return next(iter(matches.items())) if len(matches) == 1 else None

    def complete_table_column_headers(self, evidence: list[dict]) -> list[dict]:
        """Resolve legacy table headers and cell rectangles from the original PDF.

        Match by page, bounding box and column count. Cell rectangles require
        an additional exact row-grid match. All PDF data is copied while open.
        """
        if self.indexer is None:
            return evidence
        extracted: dict[tuple[str, int], list[tuple[tuple[float, ...], int, list[str], list, list | None]]] = {}
        result = []
        for item in evidence:
            metadata = item.get("metadata") or {}
            rows = metadata.get("rows") or []
            bbox = item.get("bbox") or {}
            if (item.get("type") != "table" or not rows or
                    (metadata.get("column_headers") and metadata.get("cell_bboxes")) or not bbox):
                result.append(item)
                continue
            document_id = str(item.get("document_id") or "")
            page = int(item.get("page") or 0)
            document = getattr(self.indexer, "documents", {}).get(document_id) or {}
            source = document.get("source_path")
            if not source or page < 1:
                result.append(item)
                continue
            key = (str(source), page)
            if key not in extracted:
                extracted[key] = []
                try:
                    with pymupdf.open(source) as pdf:
                        if page <= len(pdf):
                            extracted[key] = [
                                (tuple(table.bbox), table.col_count,
                                 list(table.header.names), table.extract(),
                                 table_cell_bboxes(table, table.extract()))
                                for table in pdf[page - 1].find_tables().tables
                            ]
                except (OSError, ValueError, RuntimeError):
                    pass
            corners = ("x0", "y0", "x1", "y1")
            for table_bbox, column_count, headers, pdf_rows, cells in extracted[key]:
                if (column_count != len(rows[0]) or
                        any(c not in bbox for c in corners) or
                        any(abs(float(bbox[c]) - table_bbox[n]) > 2
                            for n, c in enumerate(corners))):
                    continue
                if len(headers) != len(rows[0]):
                    continue
                enriched = dict(metadata)
                if not enriched.get("column_headers"):
                    enriched["column_headers"] = headers
                if (not enriched.get("cell_bboxes") and cells is not None
                        and table_rows_match(pdf_rows, rows)):
                    enriched["cell_bboxes"] = cells
                item = {**item, "metadata": enriched}
                break
            result.append(item)
        return result

    def recover_matrix_headers(self, evidence: list[dict]) -> list[dict]:
        """Hydrate an older index only when its original grid matches exactly."""
        if self.indexer is None:
            return evidence
        pages = {}
        result = []
        corners = ('x0', 'y0', 'x1', 'y1')
        for item in evidence:
            metadata = item.get('metadata') or {}
            bbox = item.get('bbox') or {}
            document = getattr(self.indexer, 'documents', {}).get(item.get('document_id')) or {}
            source = document.get('source_path')
            page = int(item.get('page') or 0)
            if not source or page < 1 or not all(c in bbox for c in corners):
                result.append(item)
                continue
            key = (str(source), page)
            if key not in pages:
                pages[key] = []
                try:
                    with pymupdf.open(source) as pdf:
                        if page <= len(pdf):
                            pages[key] = extract_tables(pdf[page - 1])
                except (OSError, ValueError, RuntimeError):
                    pass
            matches = [table for table in pages[key]
                       if table['metadata'].get('matrix_column_headers')
                       and all(abs(float(bbox[c]) - table['bbox'][c]) <= 2 for c in corners)
                       and table_rows_match(table['metadata']['rows'], metadata.get('rows', []))]
            if len(matches) == 1:
                fresh = matches[0]['metadata']
                item = {**item, 'metadata': {**metadata, 'column_headers': fresh['column_headers'],
                        'matrix_column_headers': True, 'cell_bboxes': fresh['cell_bboxes']}}
            result.append(item)
        return result

    @staticmethod
    def requested_pages(query: str) -> set[int]:
        return {
            int(value)
            for value in re.findall(r"\b(?:trang|page)\s*(\d{1,4})\b", query.lower())
        }

    @staticmethod
    def _requested_figure_numbers(query: str) -> set[int]:
        matches = re.findall(
            r"\b(?:hình|figure|fig\.?)\s*(\d{1,3})\b(?![.-]\d)",
            str(query),
            re.IGNORECASE,
        )
        return {int(number) for number in matches}

    @classmethod
    def _matching_figure_caption(cls, page: dict, query: str) -> dict | None:
        figure_numbers = cls._requested_figure_numbers(query)
        if not figure_numbers:
            return None
        caption_pattern = re.compile(
            r"^\s*(?:hình|figure|fig\.?)\s*(\d{1,3})\b(?![.-]\d)",
            re.IGNORECASE,
        )
        matching = []
        for element in page.get("elements", []):
            content = str(element.get("content", "")).strip()
            match = caption_pattern.search(content)
            if (
                str(element.get("type", "")).lower() == "caption"
                and element.get("bbox")
                and match
                and int(match.group(1)) in figure_numbers
            ):
                matching.append(element)
        # An arbitrary text anchor cannot distinguish two figures on the same page.
        return matching[0] if len(matching) == 1 else None

    def _named_figure_hits(self, query: str, document_id: str | None) -> list[dict]:
        """Recall explicitly numbered figures outside the ordinary candidate window."""
        numbers = self._requested_figure_numbers(query)
        if not numbers or self.indexer is None:
            return []
        pattern = re.compile(
            r"^\s*(?:hình|figure|fig\.?)\s*(\d{1,3})\b(?![.-]\d)",
            re.IGNORECASE,
        )
        hits = {}
        visual_types = {"figure", "chart", "image", "diagram"}
        for key, item in getattr(self.indexer, "elements", {}).items():
            kind = item.get("type")
            if kind not in visual_types | {"caption"} or not item.get("bbox"):
                continue
            if document_id is not None and item.get("document_id") != document_id:
                continue
            label = item.get("caption") or item.get("content") or ""
            match = pattern.match(str(label))
            if not match or int(match.group(1)) not in numbers:
                continue
            identity = (item.get("document_id"), item.get("page"), int(match.group(1)))
            previous = hits.get(identity)
            if previous is None or (previous.get("type") == "caption" and kind in visual_types):
                hits[identity] = {**item, "id": item["evidence_id"],
                                  "_index_key": key, "score": 1.0}
        return list(hits.values())

    def _chart_topic_hits(self, query: str, document_id: str | None, limit: int) -> list[dict]:
        """Recall matching chart regions even without visual embeddings."""
        if self.indexer is None or not CandidateReranker._is_chart_query(query):
            return []
        generic = {
            "biểu", "đồ", "thị", "chart", "graph", "plot", "figure", "số", "tăng",
            "giảm", "lần", "lượt", "khoảng", "trăm", "phần", "trực", "tiếp",
            "ghi", "cao", "thấp", "hơn", "thay", "đổi", "xu", "hướng", "sánh",
            "so", "đến", "triệu", "nghìn", "tỷ", "đồng", "value", "values",
            "percent", "percentage", "increase", "decrease", "compare", "trend",
        }
        topic = focus_tokens(query) - generic
        if not topic:
            return []
        hits = []
        for key, item in getattr(self.indexer, "elements", {}).items():
            if document_id is not None and item.get("document_id") != document_id:
                continue
            kind = str(item.get("type", "")).lower()
            caption = str(item.get("caption") or "")
            if not item.get("bbox") or not (
                kind in {"chart", "plot"}
                or (kind in {"figure", "image", "caption"}
                    and CandidateReranker._is_chart_query(caption or str(item.get("content") or "")))
            ):
                continue
            label = focus_tokens(caption) - generic
            content = focus_tokens(str(item.get("content") or "")) - generic
            matched = topic & (label | content)
            if len(matched) < min(2, len(topic)):
                continue
            coverage = len(matched) / len(topic)
            title_match = len(topic & label) / max(len(label), 1)
            score = 0.75 * coverage + 0.25 * title_match
            if score < 0.25:
                continue
            hits.append({**item, "id": item["evidence_id"], "_index_key": key, "score": score})
        return sorted(hits, key=lambda item: (-item["score"], item["id"]))[:limit]

    @staticmethod
    def _formula_query_hint(query: str) -> re.Match | None:
        return re.search(
            r"\b(?:công\s+thức|formula|phương\s+trình|equation)\b",
            str(query),
            re.IGNORECASE,
        )

    def _named_formula_hits(self, query: str, document_id: str | None) -> list[dict]:
        """Recall indexed formula regions when a question names a formula.

        The label must match a whole identifier (or its descriptive suffix),
        so a request for F1 cannot accidentally anchor an F10 equation.
        """
        hint = self._formula_query_hint(query)
        if hint is None or self.indexer is None:
            return []
        match = re.match(
            r"\s*(?:(?:của|for|the|tính|để\s+tính)\s+)?([A-Za-z][A-Za-z0-9_.-]*)",
            query[hint.end():],
            re.IGNORECASE,
        )
        if match is None:
            return []
        target = match.group(1).casefold()
        hits = []
        for key, item in getattr(self.indexer, "elements", {}).items():
            if item.get("type") != "formula":
                continue
            if document_id is not None and item.get("document_id") != document_id:
                continue
            labels = (item.get("content", ""), item.get("caption", ""))
            if not any(
                (label_match := re.match(r"\s*([A-Za-z][A-Za-z0-9_.-]*)", str(label)))
                and (label_match.group(1).casefold() == target or
                     any(label_match.group(1).casefold().startswith(target + sep)
                         for sep in ("-", ".", "_")))
                for label in labels
            ):
                continue
            hits.append({**item, "id": item["evidence_id"],
                         "_index_key": key, "score": 1.0})
        return hits

    @classmethod
    def _matching_formula_anchor(cls, page: dict, query: str) -> dict | None:
        hint = cls._formula_query_hint(query)
        if hint is None:
            return None

        normalized_query = str(query).lower()
        target_match = re.match(
            r"\s*(?:(?:của|for|the)\s+)?([A-Za-z0-9][A-Za-z0-9_.-]*)",
            str(query)[hint.end() :],
            re.IGNORECASE,
        )
        requested_target = target_match.group(1).lower() if target_match else ""
        candidates: list[tuple[int, int, int, dict, str]] = []
        for element in page.get("elements", []):
            bbox = element.get("bbox")
            content = str(element.get("content", "")).strip()
            if not bbox or not content:
                continue
            label = re.sub(r"^[\s•·\-–—*]+", "", content).strip().rstrip(":").strip()
            if not label or len(label) > 80 or len(label.split()) > 6:
                continue
            normalized_label = label.lower()
            target_match_rank = 1
            if requested_target and (
                normalized_label == requested_target
                or normalized_label.startswith(f"{requested_target}-")
                or normalized_label.startswith(f"{requested_target} ")
            ):
                target_match_rank = 0
            position = normalized_query.find(normalized_label)
            if position < 0 and target_match_rank != 0:
                continue
            distance = 0 if target_match_rank == 0 else abs(position - hint.end())
            if position >= 0 and position < hint.start():
                distance += len(normalized_query)
            candidates.append((target_match_rank, distance, -len(label), element, label))

        if not candidates:
            return None

        _, _, _, label_element, _ = min(
            candidates,
            key=lambda value: (value[0], value[1], value[2]),
        )
        label_bbox = label_element["bbox"]
        height = float(page.get("height") or 0.0)
        nearby: list[tuple[float, dict]] = []
        for element in page.get("elements", []):
            if element is label_element or not element.get("bbox"):
                continue
            content = str(element.get("content", "")).strip()
            element_type = str(element.get("type", "")).lower()
            if element_type != "formula" and not re.fullmatch(r"\(\s*\d+\s*\)", content):
                continue
            element_bbox = element["bbox"]
            vertical_distance = float(element_bbox.get("y0", 0.0)) - float(
                label_bbox.get("y0", 0.0)
            )
            if vertical_distance < -height * 0.02 or vertical_distance > height * 0.10:
                continue
            nearby.append((abs(vertical_distance), element))

        anchor_bbox = dict(label_bbox)
        neighbor_bbox = None
        if nearby:
            _, neighbor = min(nearby, key=lambda value: value[0])
            neighbor_bbox = neighbor["bbox"]
            anchor_bbox = {
                "x0": min(float(label_bbox.get("x0", 0.0)), float(neighbor_bbox.get("x0", 0.0))),
                "y0": min(float(label_bbox.get("y0", 0.0)), float(neighbor_bbox.get("y0", 0.0))),
                "x1": max(float(label_bbox.get("x1", 0.0)), float(neighbor_bbox.get("x1", 0.0))),
                "y1": max(float(label_bbox.get("y1", 0.0)), float(neighbor_bbox.get("y1", 0.0))),
            }

        return {
            **label_element,
            "bbox": anchor_bbox,
            "_formula_label_bbox": dict(label_bbox),
            "_formula_neighbor_bbox": dict(neighbor_bbox) if neighbor_bbox else None,
        }

    def _page_anchor_hits(self, pages: set[int], document_id: str | None) -> list[dict]:
        if not pages or document_id is None or self.indexer is None:
            return []
        elements = getattr(self.indexer, "elements", {})
        hits = []
        for key, item in elements.items():
            if item.get("document_id") != document_id:
                continue
            if int(item.get("page") or 0) not in pages:
                continue
            hits.append(
                {
                    **item,
                    "id": item["evidence_id"],
                    "_index_key": key,
                    "score": 1.0,
                }
            )
        return hits

    def page_render_evidence(self, document_id: str, pages: set[int]) -> list[dict]:
        if self.indexer is None or not pages:
            return []
        document = getattr(self.indexer, "documents", {}).get(document_id)
        if not document:
            return []
        rendered = []
        for page in document.get("pages", []):
            page_number = int(page.get("number") or 0)
            if page_number not in pages:
                continue
            rendered.append(
                {
                    "evidence_id": f"{document_id}:page:{page_number}:visual",
                    "document_id": document_id,
                    "page": page_number,
                    "bbox": {
                        "x0": 0.0,
                        "y0": 0.0,
                        "x1": float(page.get("width") or 0.0),
                        "y1": float(page.get("height") or 0.0),
                    },
                    "type": "page_image",
                    "content": str(page.get("raw_text", "")).strip(),
                    "caption": f"Trang {page_number}",
                    "level": "page",
                    "provenance": ["visual:page_render", "page_anchor"],
                }
            )
        return rendered

    def _vehicle_sales_charts(self, document_id: str, pages: set[int]):
        for item in getattr(self.indexer, "elements", {}).values():
            if (item.get("document_id") != document_id or item.get("type") != "chart"
                    or not item.get("bbox") or (pages and item["page"] not in pages)):
                continue
            content = item.get("content", "").casefold()
            if "doanh số" in content and ("ô tô" in content or "xe máy" in content):
                yield item

    def vehicle_sales_chart_in_scope(self, document_id: str, pages: set[int]) -> bool:
        return bool(pages) and next(self._vehicle_sales_charts(document_id, pages), None) is not None

    def labeled_chart_values(self, document_id: str, company: str, series: str, year: str, pages: set[int]):
        document = getattr(self.indexer, "documents", {}).get(document_id)
        source = Path(str((document or {}).get("source_path") or ""))
        if not source.is_file():
            return
        candidates = [item for item in self._vehicle_sales_charts(document_id, pages)
                      if company.casefold() in item.get("content", "").casefold()]
        if not candidates:
            return
        with pymupdf.open(source) as pdf:
            for item in candidates:
                if 1 <= item["page"] <= len(pdf):
                    proof = resolve_labeled_horizontal_value(pdf[item["page"] - 1], item["bbox"], year, series)
                    if proof:
                        yield {
                            **item, "bbox": proof["bbox"],
                            "provenance": [*item.get("provenance", []), "native_pdf_text", "year_row", "vector_legend_color"],
                            "metadata": {**(item.get("metadata") or {}), "chart_label_proof": proof},
                        }

    def labeled_report_chart_values(self, document_id, title, years, pages, *, stacked_total=False):
        document = getattr(self.indexer, "documents", {}).get(document_id)
        source = Path(str((document or {}).get("source_path") or ""))
        if not source.is_file():
            return
        title = title.casefold()
        candidates = [item for item in self.indexer.elements.values()
                      if item.get("document_id") == document_id and item.get("type") == "chart"
                      and item.get("bbox") and (not pages or item["page"] in pages)
                      and (item.get("content") or "").strip().partition("\n")[0].strip().casefold() == title]
        if not candidates:
            return
        with pymupdf.open(source) as pdf:
            for item in candidates:
                if 1 <= item["page"] <= len(pdf):
                    values = resolve_horizontal_year_labels(
                        pdf[item["page"] - 1], item["bbox"], years, stacked_total=stacked_total,
                    )
                    if values:
                        yield item, values

    def resolve_chart_percentage(
        self,
        document_id: str,
        query: str,
        evidence: list[dict],
    ) -> dict | None:
        explicit_chart = bool(re.search(
            r"biểu\s*đồ|đồ\s*thị|(?<!\w)(?:chart|graph|plot|pie|donut)(?!\w)",
            query, re.IGNORECASE,
        ))
        table_only = bool(re.search(r"(?<!\w)(?:bảng|table)(?!\w)", query, re.IGNORECASE))
        if not explicit_chart and (table_only or not any(
            str(item.get("type", "")).lower() in {"chart", "figure"}
            for item in evidence
        )):
            # Table/formula/general visual questions should not OCR chart
            # legends across many candidate pages.
            return None
        if self.indexer is None:
            return None
        document = getattr(self.indexer, "documents", {}).get(document_id)
        if not document:
            return None

        source_path = Path(str(document.get("source_path") or ""))
        if not source_path.is_file():
            return None

        requested_pages = self.requested_pages(query)
        candidate_pages: list[int] = []
        for item in evidence:
            page_number = int(item.get("page") or 0)
            if page_number > 0 and page_number not in candidate_pages:
                candidate_pages.append(page_number)
        if requested_pages:
            candidate_pages = [
                page_number
                for page_number in candidate_pages
                if page_number in requested_pages
            ] or sorted(requested_pages)
        if not candidate_pages:
            return None

        page_map = {
            int(page.get("number") or 0): page
            for page in document.get("pages", [])
        }
        with pymupdf.open(source_path) as pdf:
            # A chart can rank behind surrounding narrative pages. Keep the
            # search bounded, but inspect enough ranked candidates to reach it.
            for page_number in candidate_pages[:8]:
                if page_number < 1 or page_number > len(pdf):
                    continue
                stored_page = page_map.get(page_number)
                if not stored_page:
                    continue

                page = pdf[page_number - 1]
                label_elements = [
                    element
                    for element in stored_page.get("elements", [])
                    if element.get("bbox") and str(element.get("content", "")).strip()
                ]
                region_bboxes: list[dict] = []
                seen_regions: set[tuple[float, float, float, float]] = set()

                def add_region(bbox: dict | None) -> None:
                    if not bbox:
                        return
                    key = (
                        float(bbox.get("x0", 0.0)),
                        float(bbox.get("y0", 0.0)),
                        float(bbox.get("x1", 0.0)),
                        float(bbox.get("y1", 0.0)),
                    )
                    if key in seen_regions or key[2] <= key[0] or key[3] <= key[1]:
                        return
                    seen_regions.add(key)
                    region_bboxes.append(
                        {"x0": key[0], "y0": key[1], "x1": key[2], "y1": key[3]}
                    )

                for item in evidence:
                    if int(item.get("page") or 0) != page_number:
                        continue
                    if str(item.get("type", "")).lower() in {
                        "chart",
                        "figure",
                        "image",
                    }:
                        add_region(item.get("bbox"))
                for element in stored_page.get("elements", []):
                    if str(element.get("type", "")).lower() in {"chart", "figure"}:
                        add_region(element.get("bbox"))
                add_region(
                    {
                        "x0": 0.0,
                        "y0": 0.0,
                        "x1": float(stored_page.get("width") or page.rect.width),
                        "y1": float(stored_page.get("height") or page.rect.height),
                    }
                )

                for region_bbox in region_bboxes:
                    resolved = resolve_percentage_from_legend(
                        page,
                        query,
                        label_elements,
                        region_bbox,
                    )
                    if resolved is None:
                        continue
                    value_bbox = resolved["value_bbox"]
                    evidence_id = (
                        f"{document_id}:page:{page_number}:native-percent:"
                        f"{value_bbox['x0']:.2f}:{value_bbox['y0']:.2f}"
                    )
                    source_provenance = list(resolved.get("provenance") or [
                        "native_pdf_text", "raster_legend_marker", "legend_color_match",
                    ])
                    return {
                        "answer": resolved["value_text"],
                        "page": page_number,
                        "evidence": {
                            "evidence_id": evidence_id,
                            "document_id": document_id,
                            "page": page_number,
                            "type": "text",
                            "content": resolved["value_text"],
                            "caption": resolved["target_text"],
                            "bbox": value_bbox,
                            "level": "element",
                            "provenance": source_provenance,
                        },
                        "proof": resolved,
                    }
        return None

    def focused_render_evidence(
        self,
        document_id: str,
        evidence: list[dict],
        pages: set[int],
        query: str = "",
    ) -> list[dict]:
        if self.indexer is None or not pages:
            return []
        document = getattr(self.indexer, "documents", {}).get(document_id)
        if not document:
            return []
        page_map = {
            int(page.get("number") or 0): page for page in document.get("pages", [])
        }
        crops = []
        seen_pages = set()
        for item in evidence:
            page_number = int(item.get("page") or 0)
            bbox = item.get("bbox") or {}
            page = page_map.get(page_number)
            if page_number not in pages or page_number in seen_pages or not page or not bbox:
                continue
            width = float(page.get("width") or 0.0)
            height = float(page.get("height") or 0.0)
            if width <= 0 or height <= 0:
                continue
            target_caption = self._matching_figure_caption(page, query)
            caption_bbox = target_caption.get("bbox") if target_caption else None
            formula_anchor = None if target_caption else self._matching_formula_anchor(page, query)
            crop_bbox = bbox
            horizontal_margin = width * 0.08
            vertical_margin = height * 0.28
            top_margin = vertical_margin
            bottom_margin = vertical_margin
            provenance = ["visual:evidence_crop", "bbox_anchor"]
            if caption_bbox:
                crop_bbox = {
                    "x0": min(float(bbox.get("x0", 0.0)), float(caption_bbox.get("x0", 0.0))),
                    "y0": min(float(bbox.get("y0", 0.0)), float(caption_bbox.get("y0", 0.0))),
                    "x1": max(float(bbox.get("x1", width)), float(caption_bbox.get("x1", width))),
                    "y1": max(float(bbox.get("y1", height)), float(caption_bbox.get("y1", height))),
                }
                horizontal_margin = width * 0.05
                vertical_margin = height * 0.04
                top_margin = vertical_margin
                bottom_margin = vertical_margin
                provenance.append("explicit_figure_caption")
            elif formula_anchor:
                crop_bbox = formula_anchor["bbox"]
                horizontal_margin = width * 0.05
                vertical_margin = height * 0.0015
                top_margin = height * 0.006
                bottom_margin = vertical_margin
                label_bbox = formula_anchor.get("_formula_label_bbox")
                neighbor_bbox = formula_anchor.get("_formula_neighbor_bbox")
                if label_bbox and neighbor_bbox:
                    formula_left_margin = width * 0.06
                    formula_right_margin = width * 0.03
                    formula_x0 = float(label_bbox.get("x1", 0.0)) + formula_left_margin
                    formula_x1 = float(neighbor_bbox.get("x1", width)) + formula_right_margin
                    if formula_x1 > formula_x0:
                        crop_bbox = {
                            "x0": formula_x0,
                            "y0": float(crop_bbox.get("y0", 0.0)),
                            "x1": formula_x1,
                            "y1": float(crop_bbox.get("y1", height)),
                        }
                        horizontal_margin = 0.0
                provenance.append("formula_label_anchor")
            x0 = max(0.0, float(crop_bbox.get("x0", 0.0)) - horizontal_margin)
            x1 = min(width, float(crop_bbox.get("x1", width)) + horizontal_margin)
            y0 = max(0.0, float(crop_bbox.get("y0", 0.0)) - top_margin)
            y1 = min(height, float(crop_bbox.get("y1", height)) + bottom_margin)
            crops.append(
                {
                    "evidence_id": f"{item['evidence_id']}:visual_crop",
                    "document_id": document_id,
                    "page": page_number,
                    "bbox": {"x0": x0, "y0": y0, "x1": x1, "y1": y1},
                    "type": "image",
                    "content": (
                        str(formula_anchor.get("content", "")).strip()
                        if formula_anchor
                        else str(item.get("content", "")).strip()
                    ),
                    "caption": (
                        str(target_caption.get("content", "")).strip()
                        if target_caption
                        else str(item.get("caption", "")).strip()
                    ),
                    "level": "region",
                    "provenance": provenance,
                }
            )
            seen_pages.add(page_number)
        return crops

    @staticmethod
    def _is_contextual_text(item: dict[str, Any]) -> bool:
        return str(item.get("type", "")).lower() in {"text", "paragraph"}

    def _text_neighbors(self, evidence: list[dict], radius: int = 2) -> list[dict]:
        if self.indexer is None or radius < 1:
            return []

        seen = {
            (item.get("document_id"), item.get("evidence_id"))
            for item in evidence
        }
        neighbors: list[dict] = []
        documents = getattr(self.indexer, "documents", {})
        evidence_fn = getattr(self.indexer, "evidence", None)

        for seed in evidence:
            if not self._is_contextual_text(seed):
                continue
            document_id = seed.get("document_id")
            page_number = int(seed.get("page") or 0)
            evidence_id = seed.get("evidence_id")
            document = documents.get(document_id)
            if not document or not evidence_id or page_number < 1:
                continue

            page = next(
                (
                    item
                    for item in document.get("pages", [])
                    if int(item.get("number") or 0) == page_number
                ),
                None,
            )
            if page is None:
                continue

            page_elements = page.get("elements", [])
            position = next(
                (
                    index
                    for index, item in enumerate(page_elements)
                    if item.get("element_id") == evidence_id
                ),
                None,
            )
            if position is None:
                continue

            start = max(0, position - radius)
            stop = min(len(page_elements), position + radius + 1)
            for sibling in page_elements[start:stop]:
                sibling_id = sibling.get("element_id")
                identity = (document_id, sibling_id)
                if not sibling_id or identity in seen or not self._is_contextual_text(sibling):
                    continue
                hydrated = evidence_fn(document_id, sibling_id) if callable(evidence_fn) else None
                neighbor = dict(hydrated or sibling)
                neighbor.setdefault("evidence_id", sibling_id)
                neighbor.setdefault("document_id", document_id)
                neighbor.setdefault("page", page_number)
                neighbor.setdefault("level", "element")
                neighbors.append(neighbor)
                seen.add(identity)

        return neighbors

    def fact_contexts(self, anchor: re.Pattern, document_id: str, pages: set[int]):
        """Recall matching native passages, allowing line breaks within one column."""
        by_page: dict[int, list[dict]] = {}
        for item in getattr(self.indexer, 'elements', {}).values():
            if (item.get('document_id') == document_id and item.get('type') in {'text', 'paragraph'}
                    and item.get('content') and (not pages or item['page'] in pages)):
                by_page.setdefault(item['page'], []).append(item)
        for items in by_page.values():
            positioned = [item for item in items if item.get('bbox')]
            for seed in items:
                if not anchor.search(seed['content']):
                    continue
                yield [seed]
                if not seed.get('bbox'):
                    continue
                box = seed['bbox']
                column = sorted((item for item in positioned
                                 if abs(item['bbox']['x0'] - box['x0']) <= 10
                                 and abs(item['bbox']['y0'] - box['y0']) <= 74),
                                key=lambda item: item['bbox']['y0'])
                position = next(i for i, item in enumerate(column) if item is seed)
                for start in range(max(0, position - 2), position + 1):
                    for stop in range(position + 1, min(len(column), position + 3) + 1):
                        window = column[start:stop]
                        if len(window) > 1 and all(-1 <= right['bbox']['y0'] - left['bbox']['y1'] <= 12
                                                   for left, right in zip(window, window[1:])):
                            yield window

    def _metric_narrative_neighbors(self, evidence: list[dict], radius: int = 3) -> list[dict]:
        """Join table-like metric text to its nearby narrative on the same page.

        Reports often extract a financial table row and its explanatory
        paragraph into distant block IDs. Require an exact metric label plus
        an explicit narrative predicate before expanding; never use page IDs.
        """
        if self.indexer is None:
            return []
        documents = getattr(self.indexer, "documents", {})
        evidence_fn = getattr(self.indexer, "evidence", None)
        seen = {(item.get("document_id"), item.get("evidence_id")) for item in evidence}
        neighbors = []
        for seed in evidence:
            if not self._is_contextual_text(seed):
                continue
            content = str(seed.get("content") or "")
            lines = [line.strip() for line in content.splitlines() if line.strip()]
            if len(lines) < 3 or not re.search(r"\d[\d.,]*", lines[1]):
                continue
            label = " ".join(lines[0].split())
            if not (8 <= len(label) <= 75 and len(label.split()) <= 12):
                continue
            document_id = seed.get("document_id")
            page_number = int(seed.get("page") or 0)
            document = documents.get(document_id) or {}
            page = next((p for p in document.get("pages", [])
                         if int(p.get("number") or 0) == page_number), None)
            if page is None:
                continue
            elements = page.get("elements", [])
            predicate = re.compile(rf"^{re.escape(label)}\s+(?:đạt|reached|was)\b", re.I)
            for position, item in enumerate(elements):
                if not self._is_contextual_text(item) or not predicate.search(
                        " ".join(str(item.get("content") or "").split())):
                    continue
                for sibling in elements[max(0, position - radius):position + radius + 1]:
                    sibling_id = sibling.get("element_id")
                    identity = (document_id, sibling_id)
                    if not sibling_id or identity in seen or not self._is_contextual_text(sibling):
                        continue
                    hydrated = evidence_fn(document_id, sibling_id) if callable(evidence_fn) else None
                    neighbor = dict(hydrated or sibling)
                    neighbor.setdefault("evidence_id", sibling_id)
                    neighbor.setdefault("document_id", document_id)
                    neighbor.setdefault("page", page_number)
                    neighbor.setdefault("level", "element")
                    neighbors.append(neighbor)
                    seen.add(identity)
        return neighbors

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_id: str | None = None,
    ) -> RetrievalResult:
        if self.indexer is None:
            return RetrievalResult(query=query, metadata={"mode": "empty"})
        candidate_k = max(top_k * 8, 40)
        requested_pages = self.requested_pages(query)
        visual_intent = CandidateReranker._is_visual_query(query)
        sources = {
            "lexical": [
                hit
                for hit in self.indexer.search_text(query, candidate_k, document_id)
                if float(hit["score"]) > 0
            ],
            "lexical_coverage": [
                hit
                for hit in (
                    self.indexer.search_text_coverage(query, candidate_k, document_id)
                    if hasattr(self.indexer, "search_text_coverage") else []
                )
                if float(hit["score"]) > 0
            ],
            "dense": [
                hit
                for hit in self.indexer.search_vector(query, candidate_k, document_id)
                if float(hit["score"]) > 0
            ],
            "visual": [
                hit
                for hit in (
                    self.indexer.search_visual(query, candidate_k, document_id)
                    if hasattr(self.indexer, "search_visual")
                    else []
                )
                if float(hit["score"]) > 0
            ],
            "page_anchor": self._page_anchor_hits(requested_pages, document_id),
            "formula_anchor": self._named_formula_hits(query, document_id),
            "figure_anchor": self._named_figure_hits(query, document_id),
            "chart_topic": self._chart_topic_hits(query, document_id, candidate_k),
            "ownership_row": self._ownership_row_hits(query, document_id),
            "matrix_cell": self._matrix_hits(query, document_id),
        }
        targeted_queries = self._targeted_text_queries(query)
        if targeted_queries:
            targeted_hits = {}
            for targeted_query in targeted_queries:
                for hit in self.indexer.search_text(targeted_query, candidate_k, document_id):
                    if float(hit["score"]) > 0:
                        targeted_hits.setdefault(hit.get("_index_key", hit["id"]), hit)
            sources["targeted"] = list(targeted_hits.values())
        fused: dict[str, dict[str, Any]] = {}
        for source, hits in sources.items():
            maximum = max((max(float(hit["score"]), 0.0) for hit in hits), default=0.0)
            for rank, hit in enumerate(hits, start=1):
                key = hit.get("_index_key", hit["id"])
                candidate = fused.setdefault(
                    key,
                    {
                        **{
                            k: v
                            for k, v in hit.items()
                            if k not in {"id", "_index_key", "score"}
                        },
                        "provenance": [],
                        "source_provenance": list(hit.get("provenance", []) or []),
                        "component_scores": {},
                    },
                )
                normalized = (float(hit["score"]) if source == "chart_topic" else
                              max(float(hit["score"]), 0.0) / maximum if maximum else 0.0)
                candidate["component_scores"][source] = normalized
                candidate["component_scores"][f"{source}_rrf"] = 1.0 / (60 + rank)
                candidate["provenance"].append(source)

        weights = (
            {"dense": 0.30, "lexical": 0.08, "visual": 0.45}
            if visual_intent
            else {"dense": 0.45, "lexical": 0.15, "visual": 0.15}
        )
        for candidate in fused.values():
            components = candidate["component_scores"]
            candidate["component_scores"]["fusion"] = (
                weights["dense"] * components.get("dense", 0.0)
                + weights["lexical"] * components.get("lexical", 0.0)
                + (0.32 if visual_intent else 0.50)
                * components.get("lexical_coverage", 0.0)
                + weights["visual"] * components.get("visual", 0.0)
                + 0.75 * components.get("page_anchor", 0.0)
                + 2.0 * components.get("formula_anchor", 0.0)
                + 2.0 * components.get("figure_anchor", 0.0)
                + 0.65 * components.get("chart_topic", 0.0)
                + 0.35 * components.get("ownership_row", 0.0)
                + 0.75 * components.get("matrix_cell", 0.0)
                + 0.35 * components.get("targeted", 0.0)
                + 0.05
                * sum(
                    components.get(f"{source}_rrf", 0.0)
                    for source in ("dense", "lexical", "lexical_coverage", "visual", "page_anchor", "formula_anchor", "figure_anchor", "chart_topic", "ownership_row", "targeted")
                )
            )

        evidence = self.reranker.rerank(query, list(fused.values()), top_k)
        return RetrievalResult(
            query=query,
            evidence=evidence,
            metadata={
                "top_k": top_k,
                "candidate_count": len(fused),
                "sources": [name for name, hits in sources.items() if hits],
                "visual_intent": visual_intent,
                "requested_pages": sorted(requested_pages),
                "targeted_queries": targeted_queries,
                "reranker": getattr(self.reranker, "mode", self.reranker.__class__.__name__),
            },
        )

    def expand_adjacent(self, evidence: list[dict], seed_ids: list[str]) -> list[dict]:
        """Add bounded same-page context for an insufficient retrieval result."""
        lookup = getattr(self.indexer, "evidence", None)
        if not callable(lookup):
            return evidence
        items = {item["evidence_id"]: item for item in evidence}
        candidates = dict(items)
        for seed_id in seed_ids:
            seed = items.get(seed_id)
            if not seed:
                continue
            match = re.fullmatch(r"(.+:page:\d+:block:)(\d+)", seed_id)
            if not match:
                continue
            for block in (int(match[2]) - 1, int(match[2]) + 1):
                if block < 0:
                    continue
                neighbor_id = f"{match[1]}{block}"
                if neighbor_id not in candidates:
                    neighbor = lookup(seed.get("document_id"), neighbor_id)
                    if neighbor and neighbor.get("type") in {"heading", "caption", "text", "paragraph"}:
                        candidates[neighbor_id] = neighbor
        result = expand_context(seed_ids, candidates)
        additions = [item for item in result["context_elements"] if item["evidence_id"] not in items]
        if not additions:
            return evidence
        output = []
        for item in evidence:
            if item["evidence_id"] in seed_ids:
                related = [neighbor["evidence_id"] for neighbor in additions
                           if neighbor.get("document_id") == item.get("document_id")
                           and neighbor.get("page") == item.get("page")]
                item = {**item, "related_evidence_ids": list(dict.fromkeys([
                    *(item.get("related_evidence_ids") or []), *related]))}
            output.append(item)
        return [*output, *additions]

    def expand(self, evidence: list[dict]) -> list[dict]:
        if self.indexer is None:
            return evidence
        seeds = [dict(item) for item in evidence]
        text_neighbors = [
            *self._text_neighbors(seeds),
            *self._metric_narrative_neighbors(seeds),
        ]
        neighbors_by_page: dict[tuple[Any, int], list[str]] = {}
        for neighbor in text_neighbors:
            identity = (
                neighbor.get("document_id"),
                int(neighbor.get("page") or 0),
            )
            neighbors_by_page.setdefault(identity, []).append(neighbor["evidence_id"])

        for seed in seeds:
            if not self._is_contextual_text(seed):
                continue
            identity = (seed.get("document_id"), int(seed.get("page") or 0))
            contextual_ids = neighbors_by_page.get(identity, [])
            if not contextual_ids:
                continue
            related_ids = list(seed.get("related_evidence_ids", []) or [])
            seed["related_evidence_ids"] = list(
                dict.fromkeys([*related_ids, *contextual_ids])
            )

        first_hop = [
            *seeds,
            *text_neighbors,
            *self.indexer.related(evidence),
        ]
        return [*first_hop, *self.indexer.related(first_hop)]
