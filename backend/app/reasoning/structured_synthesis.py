"""Deterministic multi-page synthesis with checkable, cell-level provenance.

Only requirements with a directly provable numeric operation or explicit
source relation are handled here. Other queries remain with the legacy path.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

from .answer_selection import (
    _format_decimal,
    _row_matches,
    _scope_matches,
    _unit_signature,
    focus_tokens,
    requested_years,
    select_percentage_point_difference,
    select_table_growth,
)
from .generator import GroundedAnswerGenerator


def _number(raw: str) -> Decimal | None:
    """Parse a cell with the same decimal convention as existing selectors."""
    value = str(raw or "").strip().replace(" ", "").replace("%", "")
    if not re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?", value):
        return None
    try:
        return Decimal(value.replace(",", "."))
    except InvalidOperation:
        return None


def _unit(unit: str) -> str:
    signature = _unit_signature(unit)
    if signature:
        return ":".join(signature)
    return "percent" if unit.casefold().strip() in {"%", "percent", "phần trăm"} else unit.casefold().strip()


def _source(item: dict, cell: dict | None = None) -> dict:
    cell = cell or {}
    return {
        "evidence_id": item["evidence_id"],
        "document_id": item.get("document_id"),
        "page": item.get("page"),
        "bbox": cell.get("bbox") if cell else item.get("bbox"),
        "row_index": cell.get("row_index"),
        "column_index": cell.get("column_index"),
        "header": cell.get("header"),
        "label": cell.get("label"),
        "raw_value": cell.get("value"),
    }


def _cell(item: dict, row_index: int, column: int, label: str, year: str) -> dict:
    metadata = item.get("metadata") or {}
    rows = metadata.get("rows") or []
    boxes = metadata.get("cell_bboxes") or []
    bbox = boxes[row_index][column] if row_index < len(boxes) and column < len(boxes[row_index]) else None
    return {
        "evidence_id": item["evidence_id"], "page": item.get("page"),
        "row_index": row_index, "column_index": column, "header": year,
        "label": label, "value": str(rows[row_index][column]).strip(),
        "unit": str(metadata.get("unit") or "").strip(), "bbox": bbox,
    }


def _periods(query: str) -> tuple[str, str] | None:
    years = requested_years(query)
    match = re.search(r"\b(?:năm\s+)?((?:19|20)\d{2})\s+tăng\b", query, re.I)
    target = match[1] if match else (years[0] if years else None)
    if not target:
        return None
    match = re.search(r"\bso\s+với\s+(?:năm\s+)?((?:19|20)\d{2})\b", query, re.I)
    if match:
        baseline = match[1]
    elif len(years) == 2:
        baseline = next((year for year in years if year != target), None)
    elif len(years) == 1 and any(x in query.casefold() for x in ("phần trăm", "percent", "%")):
        baseline = str(int(target) - 1)
    else:
        baseline = None
    if not baseline or baseline == target:
        return None
    return target, baseline


def _table_candidates(query: str, evidence: list[dict], year: str, document_id: str | None) -> list[tuple[dict, dict]]:
    matches: list[tuple[dict, dict]] = []
    requested = focus_tokens(query)
    for item in evidence:
        if item.get("type") != "table" or not item.get("evidence_id"):
            continue
        if document_id and item.get("document_id") != document_id:
            continue
        if not _scope_matches(query, item):
            continue
        table_number = re.search(r"\b(?:bảng|table)\s*(\d+)\b", query, re.I)
        if table_number and not re.search(r"\b(?:bảng|table)\s*" + table_number[1] + r"\b", str(item.get("caption") or ""), re.I):
            continue
        rows = (item.get("metadata") or {}).get("rows") or []
        if len(rows) < 2:
            continue
        header = [str(value).strip() for value in rows[0]]
        if header.count(year) != 1:
            continue
        column = header.index(year)
        for row_index, row in enumerate(rows[1:], 1):
            if not row or len(row) <= column:
                continue
            label = str(row[0] or "").strip()
            label_words = focus_tokens(label)
            overlap = len(label_words & requested)
            if not label_words or not overlap or overlap / len(label_words) < .5:
                continue
            if not _row_matches(query, label, item):
                continue
            cell = _cell(item, row_index, column, label, year)
            if _number(cell["value"]) is None:
                continue
            matches.append((item, cell))
    return matches


def _operands(query: str, evidence: list[dict], document_id: str | None) -> tuple[list[tuple[dict, dict]], str] | tuple[None, str]:
    periods = _periods(query)
    if not periods:
        return None, "missing_period"
    target, baseline = periods
    # Reuse proven same-table selector first: it preserves existing row and
    # column choice when an entire pair lives inside one table.
    legacy = select_table_growth(query, evidence)
    if legacy:
        _, _, cells, _ = legacy
        if len(cells) == 2:
            by_id = {item["evidence_id"]: item for item in evidence}
            matching = [(by_id[cell["evidence_id"]], cell) for cell in cells if cell["evidence_id"] in by_id]
            if len(matching) == 2 and all(not document_id or item.get("document_id") == document_id for item, _ in matching):
                return matching, ""
    left = _table_candidates(query, evidence, target, document_id)
    right = _table_candidates(query, evidence, baseline, document_id)
    pairs = []
    for target_item, target_cell in left:
        for baseline_item, baseline_cell in right:
            if (not target_item.get("document_id") or target_item.get("document_id") != baseline_item.get("document_id")):
                continue
            if target_cell["label"].casefold().strip() != baseline_cell["label"].casefold().strip():
                continue
            if not _unit(target_cell["unit"]) or _unit(target_cell["unit"]) != _unit(baseline_cell["unit"]):
                continue
            requested_unit = _unit_signature(query)
            if requested_unit and _unit(target_cell["unit"]) != ":".join(requested_unit):
                continue
            pairs.append([(target_item, target_cell), (baseline_item, baseline_cell)])
    # Two different values for the same period/metric is ambiguous. Duplicate
    # evidence copies of the exact same cell can be safely deduplicated.
    unique = {
        tuple((item["evidence_id"], cell["row_index"], cell["column_index"]) for item, cell in pair): pair
        for pair in pairs
    }
    if len(unique) != 1:
        return None, "ambiguous_operands" if unique else "missing_or_incompatible_operands"
    return next(iter(unique.values())), ""


def _numeric_claim(query: str, evidence: list[dict], document_id: str | None, ordinal: int) -> tuple[dict | None, str]:
    is_growth = bool(re.search(r"\b(?:tăng|increase|increased|grew)\b", query, re.I))
    is_pp = "điểm phần trăm" in query.casefold() or "percentage point" in query.casefold()
    if is_pp:
        selected = select_percentage_point_difference(query, evidence)
        if selected is None:
            return None, "unsupported_percentage_point_operands"
        answer, _, cells, legacy_calculation = selected
        linked = {item["evidence_id"]: item for item in evidence}
        if len(cells) != 2 or any(cell["evidence_id"] not in linked for cell in cells):
            return None, "missing_operands"
        operands = [(linked[cell["evidence_id"]], cell) for cell in cells]
        if document_id and any(item.get("document_id") != document_id for item, _ in operands):
            return None, "document_mismatch"
        operation = "subtract"
    elif is_growth:
        operands, error = _operands(query, evidence, document_id)
        if operands is None:
            return None, error
        operation = "relative_growth"
    else:
        return None, "not_structured"

    (target_item, target_cell), (baseline_item, baseline_cell) = operands
    values = [_number(target_cell["value"]), _number(baseline_cell["value"])]
    if any(value is None for value in values):
        return None, "unparseable_value"
    target_value, baseline_value = values
    if not is_pp and (_unit(target_cell["unit"]) != _unit(baseline_cell["unit"]) or baseline_value == 0):
        return None, "unit_mismatch_or_zero_baseline"
    delta = target_value - baseline_value
    if is_growth and delta < 0:
        return None, "negative_growth"
    if is_pp and legacy_calculation["result"] != _format_decimal(abs(delta)):
        return None, "calculation_mismatch"

    facts = []
    for index, (item, cell) in enumerate(operands, 1):
        raw = cell["value"]
        facts.append({
            "fact_id": f"f{ordinal}-{index}", "metric": cell["label"],
            "entity": item.get("document_id"), "period": cell["header"],
            "value": _format_decimal(_number(raw)), "raw_value": raw,
            "unit": cell.get("unit") or ("percent" if is_pp else ""),
            "source_refs": [_source(item, cell)],
        })
    fact_ids = [fact["fact_id"] for fact in facts]
    calculations = [{
        "calculation_id": f"calc-{ordinal}" if is_pp else f"calc-{2 * ordinal - 1}",
        "operation": "subtract", "operand_fact_ids": fact_ids,
        "result": _format_decimal(abs(delta) if is_pp else delta),
        "unit": "percentage_point" if is_pp else target_cell["unit"],
        "validation_status": "valid",
    }]
    if is_pp:
        text = answer
        legacy = legacy_calculation
    else:
        relative = (delta / baseline_value * Decimal("100")).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        calculations.append({
            "calculation_id": f"calc-{2 * ordinal}",
            "operation": "relative_growth", "operand_fact_ids": fact_ids,
            "result": _format_decimal(relative), "unit": "percent", "validation_status": "valid",
        })
        suffix = f" {target_cell['unit']}" if target_cell["unit"] else ""
        text = f"Tăng {_format_decimal(delta)}{suffix}, tương ứng khoảng {_format_decimal(relative).replace('.', ',')}%."
        legacy = [
            {"operation": "subtract", "unit": target_cell["unit"],
             "left": {"evidence_id": target_item["evidence_id"], "page": target_item.get("page"), "value": _format_decimal(target_value)},
             "right": {"evidence_id": baseline_item["evidence_id"], "page": baseline_item.get("page"), "value": _format_decimal(baseline_value)},
             "result": _format_decimal(delta)},
            {"operation": "relative_growth", "unit": "percent",
             "left": {"evidence_id": target_item["evidence_id"], "page": target_item.get("page"), "value": _format_decimal(target_value)},
             "right": {"evidence_id": baseline_item["evidence_id"], "page": baseline_item.get("page"), "value": _format_decimal(baseline_value)},
             "result": _format_decimal(relative)},
        ]
    ids = list(dict.fromkeys(item["evidence_id"] for item, _ in operands))
    claim = {"claim_id": f"s{ordinal}", "requirement_id": f"r{ordinal}",
             "text": text, "status": "supported", "evidence_ids": ids,
             "source_refs": [fact["source_refs"][0] for fact in facts],
             "calculation_ids": [calc["calculation_id"] for calc in calculations]}
    return {"claim": claim, "facts": facts, "calculations": calculations,
            "selected_cells": [cell for _, cell in operands], "legacy_calculation": legacy}, ""


def _prose_claim(query: str, evidence: list[dict], document_id: str | None, ordinal: int) -> tuple[dict | None, str]:
    # An explicit relation and subject pattern is required to verify a prose
    # answer; best-span lexical similarity by itself is never enough.
    match = re.search(r"\b(?:khối|nhóm)\s+nào\b.*?\b(?:là|được\s+xác\s+định\s+là)\s+(.+?)[?.!]?$", query, re.I)
    if not match:
        return None, "unverified_prose_relation"
    relation = match[1].casefold().strip(" ?.!")
    if len(relation.split()) < 2:
        return None, "unverified_prose_relation"
    matches = []
    contradictions = []
    for item in evidence:
        if item.get("type") not in {"text", "paragraph"} or (document_id and item.get("document_id") != document_id):
            continue
        for span in GroundedAnswerGenerator._candidate_spans(str(item.get("content") or "")):
            if relation not in span.casefold():
                continue
            subject = re.search(
                r"\b(?:khối|nhóm)\s+([\w-]+(?:\s+[\w-]+){0,3}?)"
                r"(?=\s+(?:là|được|ghi\s+nhận|đóng\s+vai\s+trò|tiếp\s+tục))",
                span,
                re.I,
            )
            if not subject:
                continue
            explicit_relation = re.search(
                rf"\b(?:là|được\s+xác\s+định\s+là|đóng\s+vai\s+trò|"
                rf"tiếp\s+tục\s+đóng\s+vai\s+trò)\s+{re.escape(relation)}\b",
                span,
                re.I,
            )
            if not explicit_relation:
                continue
            if re.search(r"\b(?:không|not|never)\b", span, re.I):
                contradictions.append((item, span, subject[1]))
            else:
                matches.append((item, span, subject[1]))
    if contradictions or not matches or len({name.casefold() for _, _, name in matches}) != 1:
        return None, "conflicting_or_missing_prose_proof"
    item, span, _ = matches[0]
    text = GroundedAnswerGenerator._trim_compound_claim_span(query, span)
    source = _source(item)
    return {"claim": {"claim_id": f"s{ordinal}", "requirement_id": f"r{ordinal}",
             "text": text, "status": "supported", "evidence_ids": [item["evidence_id"]],
             "source_refs": [source], "calculation_ids": []},
            "facts": [], "calculations": [], "selected_cells": [], "legacy_calculation": None}, ""


def synthesize(question: str, evidence: list[dict], *, document_id: str | None = None) -> dict | None:
    """Return a complete proof or an explicit unsupported result.

    Non-structured requests return None so OCR, visual and other extractive
    handling keep their existing behavior.
    """
    clauses = GroundedAnswerGenerator._compound_clauses(question) or [question]
    if not any(re.search(r"\b(?:tăng|increased?|grew)\b", clause, re.I) and requested_years(clause) or
               "điểm phần trăm" in clause.casefold() for clause in clauses):
        return None
    if not any(item.get("type") == "table" for item in evidence):
        return None
    requirements = []
    claims = []
    facts = []
    calculations = []
    selected_cells = []
    legacy_calculations = []
    failures = []
    for ordinal, clause in enumerate(clauses, 1):
        numeric = bool(re.search(r"\b(?:tăng|increased?|grew)\b", clause, re.I) and requested_years(clause)) or "điểm phần trăm" in clause.casefold()
        kind = ("percentage_point_difference" if "điểm phần trăm" in clause.casefold()
                else "growth" if numeric else "extractive")
        requirements.append({"requirement_id": f"r{ordinal}", "question_text": clause,
                             "kind": kind, "requested_years": requested_years(clause),
                             "requested_unit": _unit_signature(clause), "document_scope": document_id})
        result, error = (_numeric_claim(clause, evidence, document_id, ordinal)
                         if numeric else _prose_claim(clause, evidence, document_id, ordinal))
        if result is None:
            failures.append(error)
            requirements[-1]["status"] = "unsupported"
            claims.append({"claim_id": f"s{ordinal}", "requirement_id": f"r{ordinal}",
                           "text": "", "status": "unsupported", "evidence_ids": [],
                           "source_refs": [], "calculation_ids": [], "reason": error})
            continue
        requirements[-1]["status"] = "supported"
        claims.append(result["claim"])
        facts.extend(result["facts"])
        calculations.extend(result["calculations"])
        selected_cells.extend(result["selected_cells"])
        legacy = result["legacy_calculation"]
        if legacy:
            legacy_calculations.extend(legacy if isinstance(legacy, list) else [legacy])
    status = "unsupported" if failures else "supported"
    evidence_ids = list(dict.fromkeys(eid for claim in claims if claim["status"] == "supported" for eid in claim["evidence_ids"]))
    actual = {item["evidence_id"]: item for item in evidence}
    pages = sorted({actual[eid]["page"] for eid in evidence_ids if eid in actual and actual[eid].get("page") is not None})
    return {"version": 1, "status": status, "reason": ", ".join(failures) if failures else None,
            "answer": " ".join(claim["text"] for claim in claims if claim["status"] == "supported") if not failures else "",
            "requirements": requirements, "claims": claims, "facts": facts, "calculations": calculations,
            "selected_cells": selected_cells, "answer_evidence_ids": evidence_ids,
            "pages": pages, "legacy_calculation": legacy_calculations or None}
