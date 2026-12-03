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
    _normalized_label,
    _row_matches,
    _scope_matches,
    _table_matches,
    _unit_signature,
    focus_tokens,
    requested_years,
    select_percentage_point_difference,
    select_table_growth,
)
from .generator import GroundedAnswerGenerator
from .sufficiency import direct_year_question


def _number(raw: str) -> Decimal | None:
    """Parse a cell with the same decimal convention as existing selectors."""
    value = str(raw or "").strip().replace(" ", "").replace("%", "")
    if not re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?", value):
        return None
    try:
        return Decimal(value.replace(",", "."))
    except InvalidOperation:
        return None


def _vietnamese_report_number(raw: str) -> Decimal | None:
    """Parse report amounts with dotted thousands and comma decimals.

    This is deliberately scoped to explicit Vietnamese narrative units; table
    selectors retain their existing decimal conventions.
    """
    value = str(raw).strip()
    if re.fullmatch(r"[-+]?\d{1,3}(?:\.\d{3})+", value):
        return Decimal(value.replace(".", ""))
    if re.fullmatch(r"[-+]?\d+(?:,\d+)?", value):
        return Decimal(value.replace(",", "."))
    return None


def _format_vietnamese_report_number(value: Decimal) -> str:
    whole, _, fraction = format(value, "f").partition(".")
    displayed = f"{int(whole):,}".replace(",", ".")
    fraction = fraction.rstrip("0")
    return f"{displayed},{fraction}" if fraction else displayed


def _narrative_growth_claim(query: str, evidence: list[dict], document_id: str | None,
                            ordinal: int) -> tuple[dict | None, str]:
    """Prove year-over-year growth from an adjacent, explicitly dated report paragraph.

    Source blocks must belong to the same document/page, name the requested
    metric, cite both years, and arithmetically agree with any compact metric
    row on that page. Derived facts never claim physical PDF cells.
    """
    periods = _periods(query)
    if not periods:
        return None, "missing_period"
    target_year, baseline_year = periods
    grouped: dict[tuple[str, int], dict[int, dict]] = {}
    for item in evidence:
        if item.get("type") not in {"text", "paragraph"}:
            continue
        if document_id and item.get("document_id") != document_id:
            continue
        block = re.search(r":block:(\d+)$", str(item.get("evidence_id") or ""))
        if not block or not item.get("page") or not item.get("document_id"):
            continue
        key = (item["document_id"], int(item["page"]))
        grouped.setdefault(key, {})[int(block[1])] = item

    unit_pattern = r"(?:tỷ|triệu|nghìn)\s+(?:đồng|vnd|vnđ)"
    pattern = re.compile(
        rf"^(?P<metric>[^\n]{{5,85}}?)\s+đạt\s+(?P<target>[\d.,]+)\s+"
        rf"(?P<unit>{unit_pattern})\s*,?\s*tăng\s+(?P<delta>[\d.,]+)\s+"
        rf"(?P<delta_unit>{unit_pattern})\s*\(tương đương\s+"
        rf"(?P<percentage>[\d.,]+)\s*%\)\s+so với năm\s+"
        rf"(?P<baseline>(?:19|20)\d{{2}})\b", re.I,
    )
    candidates = []
    for blocks in grouped.values():
        for number, item in blocks.items():
            # Text extraction may keep the sentence intact or split it into
            # several consecutive lines; use the shortest sufficient span.
            segment = []
            match = None
            for offset in range(4):
                part = blocks.get(number + offset)
                if part is None:
                    break
                segment.append(part)
                passage = " ".join(" ".join(str(p["content"]).split()) for p in segment)
                match = pattern.search(passage)
                if match:
                    break
            if not match or match["baseline"] != baseline_year:
                continue
            metric = " ".join(match["metric"].split())
            if metric.casefold() not in " ".join(query.split()).casefold():
                continue
            heading = [blocks.get(number - distance) for distance in range(1, 5)]
            dated = [x for x in heading if x is not None and re.search(
                rf"\bnăm\s+{re.escape(target_year)}\b", str(x.get("content") or ""), re.I)]
            if not dated:
                continue
            target = _vietnamese_report_number(match["target"])
            delta = _vietnamese_report_number(match["delta"])
            reported = _vietnamese_report_number(match["percentage"])
            unit = " ".join(match["unit"].split())
            if (target is None or delta is None or reported is None or delta <= 0
                    or target <= delta or _unit(unit) != _unit(match["delta_unit"])):
                continue
            expected_unit = _unit_signature(query)
            if expected_unit and _unit(unit) != ":".join(expected_unit):
                continue
            baseline = target - delta
            actual_rate = delta / baseline * Decimal("100")
            precision = Decimal("0.1") if "," in match["percentage"] else Decimal("1")
            if actual_rate.quantize(precision, rounding=ROUND_HALF_UP) != reported:
                continue

            # Check the independent text representation of a tabular row when
            # present. It carries actual values but no claim to cell bboxes.
            row_sources = []
            row_conflict = False
            for row in blocks.values():
                lines = [line.strip() for line in str(row.get("content") or "").splitlines()
                         if line.strip()]
                if len(lines) < 3 or " ".join(lines[0].split()).casefold() != metric.casefold():
                    continue
                values = [_vietnamese_report_number(value) for value in lines[1:3]]
                if values == [target, baseline]:
                    row_sources.append(row)
                elif all(value is not None for value in values):
                    row_conflict = True
            if row_conflict:
                continue
            support = list(dict.fromkeys(x["evidence_id"] for x in
                                              [*dated[:1], *segment, *row_sources]))
            candidates.append((metric, unit, target, baseline, delta, reported, support,
                               match["target"], match["delta"], match["percentage"]))

    unique = {(metric.casefold(), unit.casefold(), target, baseline, delta, reported):
              (metric, unit, target, baseline, delta, reported, sources, raw_target, raw_delta, raw_rate)
              for metric, unit, target, baseline, delta, reported, sources,
                  raw_target, raw_delta, raw_rate in candidates}
    if len(unique) != 1:
        return None, "ambiguous_narrative_growth" if unique else "unverified_narrative_growth"

    metric, unit, target, baseline, delta, reported, sources, raw_target, raw_delta, raw_rate = next(iter(unique.values()))
    by_id = {item["evidence_id"]: item for item in evidence}
    refs = [_source(by_id[source_id]) for source_id in sources]
    first_source = refs[0]
    facts = [
        {"fact_id": f"f{ordinal}-1", "metric": metric, "period": target_year,
         "value": _format_decimal(target), "raw_value": raw_target, "unit": unit,
         "entity": first_source["document_id"], "source_refs": refs},
        {"fact_id": f"f{ordinal}-2", "metric": metric, "period": baseline_year,
         "value": _format_decimal(baseline), "raw_value": None, "unit": unit,
         "entity": first_source["document_id"], "derived": True,
         "derived_from_fact_ids": [f"f{ordinal}-1", f"f{ordinal}-3"],
         "source_refs": refs},
        {"fact_id": f"f{ordinal}-3", "metric": f"{metric} tăng", "period": target_year,
         "value": _format_decimal(delta), "raw_value": raw_delta, "unit": unit,
         "entity": first_source["document_id"], "source_refs": refs},
        {"fact_id": f"f{ordinal}-4", "metric": f"{metric} tăng (%)", "period": target_year,
         "value": _format_decimal(reported), "raw_value": raw_rate, "unit": "percent",
         "entity": first_source["document_id"], "source_refs": refs},
    ]
    calculations = [
        {"calculation_id": f"calc-{2 * ordinal - 1}", "operation": "subtract",
         "operand_fact_ids": [f"f{ordinal}-1", f"f{ordinal}-2"],
         "result": _format_decimal(delta), "unit": unit, "validation_status": "valid"},
        {"calculation_id": f"calc-{2 * ordinal}", "operation": "relative_growth",
         "operand_fact_ids": [f"f{ordinal}-1", f"f{ordinal}-2"],
         "result": _format_decimal(reported), "unit": "percent", "validation_status": "valid"},
    ]
    text = (f"{metric} năm {target_year}: {_format_vietnamese_report_number(target)} {unit}; "
            f"năm {baseline_year}: {_format_vietnamese_report_number(baseline)} {unit}; "
            f"tăng {_format_vietnamese_report_number(delta)} {unit} "
            f"(tương đương {_format_vietnamese_report_number(reported)}%).")
    return {
        "claim": {"claim_id": f"s{ordinal}", "requirement_id": f"r{ordinal}",
                  "text": text, "status": "supported", "evidence_ids": sources,
                  "source_refs": refs, "calculation_ids": [c["calculation_id"] for c in calculations]},
        "facts": facts, "calculations": calculations, "selected_cells": [],
        "legacy_calculation": None,
    }, ""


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


_LOOKUP_WITH_CHANGE = re.compile(
    r"\b(?:19|20)\d{2}\s+(?:(?:là|đạt)\s+)?bao nhiêu"
    r"(?:\s+(?:nghìn|triệu|tỷ)\s+(?:đồng|vnđ|vnd|usd))?"
    r"(?:\s+và\s+|\s*[,?]\s*(?:và\s+)?)"
    r"(?:tăng|giảm|thay đổi)\s+bao nhiêu(?:\s*(?:phần trăm|%))?\s*$",
    re.I,
)
_PAGE_SCOPE = (r"(?:theo\s+(?:bảng\s+)?|trong\s+(?:bảng\s+)?|ở\s+|tại\s+)?"
               r"(?:(?:ở|tại)\s+)?trang\s+\d+(?:\s+hoặc\s+trang\s+\d+)*")
_LEADING_BASELINE = re.compile(r"^\s*so\s+với\s+(?:năm\s+)?((?:19|20)\d{2})\s*,\s*", re.I)
_SHARED_YEAR_LOOKUP = re.compile(
    r"\s*([^;?]+?)\s+năm\s+((?:19|20)\d{2})(?:\s+lần lượt)?\s+(?:là\s+)?bao nhiêu\s*[?.!]*", re.I,
)


def _without_page_scope(question):
    question = re.sub(rf"^\s*{_PAGE_SCOPE}\s*,\s*", "", question, flags=re.I)
    return re.sub(rf"(?:\s*[,;]\s*|\s+){_PAGE_SCOPE}\s*[?.!]*\s*$", "", question, flags=re.I)


def _financial_metric_label(text):
    label = _normalized_label(text).removeprefix("tong ").removesuffix(" cua tap doan")
    return "doanh thu thuan" if label == "doanh thu thuan ve ban hang va cung cap dich vu" else label


def _difference_operands(question):
    subject = _without_page_scope(question)
    match = re.fullmatch(
        r"\s*(?:chênh lệch\s+giữa\s+)?(?P<first>[^?;]+?)\s+năm\s+(?P<a>(?:19|20)\d{2})"
        r"\s+(?:so với|và)\s+(?:(?P<second>[^?;]+?)\s+)?(?:năm\s+)?(?P<b>(?:19|20)\d{2})\s+"
        r"(?:(?:chênh lệch|là)\s+)?bao nhiêu(?:\s+(?:tỷ|triệu|nghìn)\s+(?:đồng|vnđ|vnd|usd))?\s*[?.!]*",
        subject, re.I,
    )
    if not match or not re.search(r"\bchênh lệch\b", subject, re.I):
        return None
    labels = (_normalized_label(match["first"]), _normalized_label(match["second"] or match["first"]))
    if labels[1] == "nam":
        labels = (labels[0], labels[0])
    labels = tuple(_financial_metric_label(label) for label in labels)
    if labels[0] == labels[1] and match["a"] == match["b"]:
        return None
    return (match["a"], match["b"]), labels


def period_comparison(query: str) -> tuple[str, str] | None:
    """Recognize a comparison or a value lookup with change for one indicator."""
    if re.search(r"điểm phần trăm|percentage point|biểu đồ|đồ thị|\b(?:chart|graph)\b|giữa các tài liệu|across .*documents", query, re.I):
        return None
    if re.search(r"\b(?:increase|increased|grew)\b", query, re.I):
        return None
    difference = _difference_operands(query)
    if difference:
        return difference[0]
    if not re.search(r"\b(?:so sánh|so với|bao nhiêu|chênh lệch|thay đổi|tăng hay giảm)\b", query, re.I):
        return None
    query = _without_page_scope(query)
    separator = r"(?:so\s+sánh\s+(?:so\s+)?với|so\s+với|vs\.?)"
    if re.match(r"\s*so sánh\b", query, re.I):
        separator = r"(?:so\s+sánh\s+(?:so\s+)?với|so\s+với|với|và)"
    leading = _LEADING_BASELINE.match(query)
    if leading:
        subject = _without_page_scope(query[leading.end():]).rstrip(" ?.!")
        lookup = _LOOKUP_WITH_CHANGE.search(subject)
        years = requested_years(subject)
        if lookup and len(years) == 1 and years[0] != leading[1] and focus_tokens(subject[:lookup.start()]):
            return years[0], leading[1]
        return None
    query = re.split(r"[,;]\s+(?=(?:theo |ở |tại )(?:báo cáo |bảng |trang ))", query, maxsplit=1, flags=re.I)[0]
    match = re.search(
        rf"\b{separator}\s+(?:năm\s+)?((?:19|20)\d{{2}}|năm trước|trước)"
        r"\s*[?.!]*\s*$", query, re.I,
    )
    if not match:
        return None
    subject = query[:match.start()]
    if re.search(r"\btăng\s+bao nhiêu\b", subject, re.I):
        lookup = _LOOKUP_WITH_CHANGE.search(subject)
        if lookup and re.search(r"[?;]|\bbao nhiêu\b", subject[:lookup.start()], re.I):
            return None
        if not lookup and (not requires_consolidated_results(query)
                           or re.search(r"[?;]|\bbao nhiêu\b.*\bvà\b", subject, re.I)):
            return None
    years = requested_years(subject)
    if len(years) != 1 or not focus_tokens(subject):
        return None
    target = years[0]
    baseline = match[1] if match[1].isdigit() else str(int(target) - 1)
    return (target, baseline) if target != baseline else None


_INLINE_UNIT = re.compile(r"\s*\(([^()]+)\)\s*[*†]*\s*$")
_VN_CURRENCY = re.compile(r"(?:tỷ|triệu|nghìn)\s+(?:đồng|vnđ|vnd|usd)", re.I)
_KNOWN_UNIT = re.compile(
    r"(?:%|đồng|vnd|vnđ|usd|tấn\b.*|kg|km|m[²³23]?|gwh|mwh|kwh|xe|chiếc|người|"
    r"(?:tỷ|triệu|nghìn)\s+(?:đồng|vnđ|vnd|usd|xe|người)|"
    r"(?:million|billion|thousand)\s+(?:vnd|usd|dollars?))", re.I
)


def comparison_pages(query: str) -> set[int]:
    return {int(page) for page in re.findall(r"\b(?:trang|page)\s+(\d+)\b", query, re.I)}


_FINANCIAL_ISSUER = re.compile(
    r"\b(?:(?:tổng\s+)?doanh thu(?:\s+thuần)?|(?:tổng\s+)?tài sản|"
    r"lợi nhuận(?:\s+(?:trước|sau) thuế)?|vốn chủ sở hữu|giá trị vốn hóa)"
    r"\s+(?P<company>(?:(?:riêng(?:\s+lẻ)?|hợp nhất)\s+)*(?P<owned>của\s+)?"
    r"(?P<entity>(?:công ty\s+(?:cổ phần|cp|tnhh|trách nhiệm hữu hạn)|tập đoàn)\s+[^,;!?\r\n]+?|"
    r"[^\W\d_][\w-]*))"
    r"(?=\s+(?:(?:năm\s+)?(?:19|20)\d{2}\b|là bao nhiêu\b|như thế nào\b|"
    r"(?:tăng|giảm) bao nhiêu\b|so với\b)|\s*[,;.!?]|\s*$)",
    re.I,
)
_NON_ISSUER_WORDS = frozenset({
    "nam", "vao", "trong", "tai", "o", "la", "dat", "bao", "nhu", "thuan", "rong", "rieng",
    "le", "hop", "nhat", "tang", "giam", "tong", "cua", "giua", "voi", "tu",
    "tap doan", "tap doan nam", "cong ty", "cong ty me",
})


def _financial_company_matches(question: str):
    for match in _FINANCIAL_ISSUER.finditer(question):
        entity = match["entity"]
        if _normalized_label(entity) in _NON_ISSUER_WORDS:
            continue
        if match["owned"] or entity[0].isupper() or re.match(r"\s+(?:năm\s+)?(?:19|20)\d{2}\b",
                                                             question[match.end():], re.I):
            yield match


def financial_company_match(question: str):
    return next(_financial_company_matches(question), None)


def _issuer_key(value: str) -> str:
    return re.sub(r"^(?:tap doan|cong ty (?:co phan|cp|tnhh|trach nhiem huu han))\s+", "", _normalized_label(value))


def unmatched_financial_company(question: str, document: dict) -> str | None:
    """Prefer an issuer explicitly printed in the report over the upload label."""
    entities = [match["entity"] for match in _financial_company_matches(question)]
    if not entities:
        return None
    declared = set()
    for page in (document.get("pages") or [])[:3]:
        for index, line in enumerate((page.get("raw_text") or "").splitlines()):
            line = _normalized_label(line)
            header = re.fullmatch(r"(?:bao cao thuong nien|annual report) (.+?) (?:19|20)\d{2}", line)
            legal = re.fullmatch(r"(cong ty .+?) va cac cong ty con", line)
            if header and index < 24:
                issuer = header[1].removeprefix("cua ")
                if issuer not in {"nam", "nam tai chinh", "fy", "hop nhat"}:
                    declared.add(issuer)
            if legal:
                declared.add(legal[1])
    title = _normalized_label((document.get("title") or "").replace("_", " "))
    identities = declared or ({title} if title else set())
    return next((entity for entity in entities
                 if identities and not any(f" {_issuer_key(entity)} " in f" {identity} "
                                           for identity in identities)), None)


def shared_year_lookup_clauses(question: str, document_title: str = "") -> list[str]:
    subject = _without_page_scope(question)
    explicit = GroundedAnswerGenerator._compound_clauses(subject)
    if len(explicit) > 1 and all(direct_year_question(clause) for clause in explicit):
        return explicit
    match = _SHARED_YEAR_LOOKUP.fullmatch(subject)
    if not match or len(requested_years(subject)) != 1:
        return []
    labels = re.split(r"\s*,\s*(?:và\s+)?|\s+và\s+", match[1], flags=re.I)
    # A company after the last indicator can qualify the whole list. Only
    # remove it when the selected document title independently confirms it.
    entity = re.fullmatch(r"(.+?)\s+(?:của\s+)?([A-ZĐ][\w-]*)", labels[-1])
    if entity and _normalized_label(entity[2]) in _normalized_label(document_title.replace("_", " ")).split():
        labels[-1] = entity[1]
    clauses = [f"{label} năm {match[2]} là bao nhiêu?" for label in labels]
    return clauses if 2 <= len(clauses) <= 3 and all(direct_year_question(clause) for clause in clauses) else []


_CONSOLIDATED_RESULTS = re.compile(r"bao cao ket qua (?:hoat dong )?kinh doanh hop nhat")
_CONSOLIDATED_REVENUE_QUERY = re.compile(r"\bdoanh thu thuan hop nhat\b")


def requires_consolidated_results(query: str) -> bool:
    normalized = _normalized_label(query)
    return bool(_CONSOLIDATED_RESULTS.search(normalized) or _CONSOLIDATED_REVENUE_QUERY.search(normalized))


def comparison_source_matches(query, item, page_text=""):
    if not requires_consolidated_results(query):
        return True
    source = " ".join([str(item.get("caption") or ""), *item.get("context_path", []), page_text])
    return bool(_CONSOLIDATED_RESULTS.search(_normalized_label(source)))


def _comparison_number(cell: dict) -> Decimal | None:
    raw = cell["value"]
    if _VN_CURRENCY.fullmatch(cell["unit"]):
        return _vietnamese_report_number(raw)
    return _number(raw)


def _comparison_operands(query, evidence, document_id, periods, recover_pair=None):
    match_query = _normalized_label(query)
    wanted_unit = _unit_signature(query)
    difference = _difference_operands(query)
    pairs = []
    pages = comparison_pages(query)
    for item in evidence:
        if item.get("type") != "table" or not item.get("evidence_id") or not item.get("document_id"):
            continue
        if (document_id and item["document_id"] != document_id) or not _scope_matches(query, item):
            continue
        if pages and item.get("page") not in pages:
            continue
        if not comparison_source_matches(query, item):
            continue
        table_number = re.search(r"\b(?:bảng|table)\s*(\d+)\b", query, re.I)
        if table_number and not re.search(r"\b(?:bảng|table)\s*" + table_number[1] + r"\b", str(item.get("caption") or ""), re.I):
            continue
        rows = (item.get("metadata") or {}).get("rows") or []
        if len(rows) < 2:
            continue
        header = [str(value).strip() for value in rows[0]]
        if any(header.count(year) != 1 for year in periods):
            continue
        columns = [header.index(year) for year in periods]
        table_operands = {}
        for row_index, row in enumerate(rows[1:], 1):
            if len(row) <= max(columns):
                continue
            full_label = str(row[0]).strip()
            inline = _INLINE_UNIT.search(full_label)
            if inline and not _KNOWN_UNIT.fullmatch(inline[1].strip()):
                inline = None
            label = full_label[:inline.start()].strip() if inline else full_label
            normalized = _financial_metric_label(label)
            if not normalized or not re.search(r"\b" + re.escape(normalized) + r"\b", match_query):
                continue
            cells = [_cell(item, row_index, column, full_label, year) for year, column in zip(periods, columns)]
            declared = cells[0]["unit"]
            unit = inline[1].strip() if inline else declared
            if not unit or (declared and _unit(declared) != _unit(unit)):
                continue
            actual_unit = _unit_signature(unit)
            if wanted_unit and (not actual_unit or actual_unit[1] != wanted_unit[1]):
                continue
            for cell in cells:
                cell["unit"] = unit
                cell["display_label"] = label
            numbers = tuple(_comparison_number(cell) for cell in cells)
            if difference:
                for index, (cell, number) in enumerate(zip(cells, numbers)):
                    if normalized == difference[1][index] and number is not None:
                        table_operands.setdefault(index, []).append(cell)
                continue
            if None not in numbers:
                key = (item["document_id"], normalized, _unit(unit), numbers)
                pairs.append((key, [(item, cell) for cell in cells]))
        if difference:
            first_label, second_label = difference[1]
            first_rows = table_operands.get(0, [])
            second_rows = table_operands.get(1, [])
            if len(first_rows) == len(second_rows) == 1:
                first, second = first_rows[0], second_rows[0]
                if _unit(first["unit"]) == _unit(second["unit"]):
                    key = (item["document_id"], f"{first_label} / {second_label}", _unit(first["unit"]),
                           (_comparison_number(first), _comparison_number(second)))
                    pairs.append((key, [(item, first), (item, second)]))
    unique = {}
    specificity = max((len(key[1].split()) for key, _ in pairs), default=0)
    for key, pair in pairs:
        if len(key[1].split()) == specificity:
            unique.setdefault(key, pair)
    if len(unique) == 1:
        return next(iter(unique.values())), ""
    if not unique and recover_pair and not difference:
        recovered = recover_pair(query, evidence, periods)
        if recovered:
            return recovered, ""
    return None, "ambiguous_operands" if unique else "missing_or_incompatible_operands"


def _periods(query: str) -> tuple[str, str] | None:
    years = requested_years(query)
    target_match = re.search(r"\b(?:năm\s+)?((?:19|20)\d{2})\s+tăng\b", query, re.I)
    target = target_match[1] if target_match else (years[0] if years else None)
    if not target:
        return None
    match = re.search(r"\bso\s+với\s+(?:năm\s+)?((?:19|20)\d{2})\b", query, re.I)
    if match:
        baseline = match[1]
        if not target_match and len(years) == 2:
            target = next(year for year in years if year != baseline)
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


def _numeric_claim(query: str, evidence: list[dict], document_id: str | None, ordinal: int, recover_pair=None) -> tuple[dict | None, str]:
    comparison = period_comparison(query)
    difference = _difference_operands(query) if comparison else None
    is_growth = bool(re.search(r"\b(?:tăng|increase|increased|grew)\b", query, re.I))
    is_pp = "điểm phần trăm" in query.casefold() or "percentage point" in query.casefold()
    if comparison:
        operands, error = _comparison_operands(query, evidence, document_id, comparison, recover_pair)
        if operands is None:
            return None, error
    elif is_pp:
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
            if error == "missing_or_incompatible_operands":
                recovered, recovery_error = _narrative_growth_claim(query, evidence, document_id, ordinal)
                if recovered is not None:
                    return recovered, ""
                if recovery_error == "ambiguous_narrative_growth":
                    return None, recovery_error
            return None, error
        operation = "relative_growth"
    else:
        return None, "not_structured"

    (target_item, target_cell), (baseline_item, baseline_cell) = operands
    parse = _comparison_number if comparison else lambda cell: _number(cell["value"])
    values = [parse(target_cell), parse(baseline_cell)]
    if any(value is None for value in values):
        return None, "unparseable_value"
    target_value, baseline_value = values
    if not is_pp and (_unit(target_cell["unit"]) != _unit(baseline_cell["unit"])
                      or not difference and (baseline_value == 0 or comparison and baseline_value < 0)):
        return None, "unit_mismatch_or_zero_baseline"
    display_unit = target_cell["unit"]
    wanted_unit = _unit_signature(query) if comparison else None
    actual_unit = _unit_signature(display_unit)
    scale = Decimal(1)
    if wanted_unit and actual_unit and wanted_unit != actual_unit:
        if wanted_unit[1] != actual_unit[1]:
            return None, "unit_mismatch_or_zero_baseline"
        powers = {"thousand": 3, "million": 6, "billion": 9}
        scale = Decimal(10) ** (powers[actual_unit[0]] - powers[wanted_unit[0]])
        display_unit = re.search(r"\b(?:tỷ|triệu|nghìn|billion|million|thousand)\s+(?:vnđ|vnd|usd|đồng|dollars?)\b",
                                 query, re.I)[0]
        target_value *= scale
        baseline_value *= scale
    delta = target_value - baseline_value
    if is_growth and not comparison and delta < 0:
        return None, "negative_growth"
    if is_pp and legacy_calculation["result"] != _format_decimal(abs(delta)):
        return None, "calculation_mismatch"

    facts = []
    for index, (item, cell) in enumerate(operands, 1):
        raw = cell["value"]
        facts.append({
            "fact_id": f"f{ordinal}-{index}", "metric": cell.get("metric", cell["label"]),
            "entity": cell.get("entity", item.get("document_id")), "period": None if cell.get("entity") else cell["header"],
            "value": _format_decimal(parse(cell) * scale), "raw_value": raw,
            "unit": display_unit or ("percent" if is_pp else ""),
            "source_refs": [_source(item, cell)],
        })
    fact_ids = [fact["fact_id"] for fact in facts]
    percent_comparison = comparison and _unit(target_cell["unit"]) == "percent"
    delta_unit = "percentage_point" if is_pp or percent_comparison else display_unit
    calculations = [{
        "calculation_id": f"calc-{ordinal}" if is_pp else f"calc-{2 * ordinal - 1}",
        "operation": "subtract", "operand_fact_ids": fact_ids,
        "result": _format_decimal(abs(delta) if is_pp or difference else delta),
        "unit": delta_unit,
        "validation_status": "valid",
    }]
    if is_pp:
        text = answer
        legacy = legacy_calculation
    elif difference:
        def display(value):
            return ("-" if value < 0 else "") + _format_vietnamese_report_number(abs(value))
        text = (f"{target_cell['display_label']} năm {comparison[0]} là {display(target_value)} {display_unit}. "
                f"{baseline_cell['display_label']} năm {comparison[1]} là {display(baseline_value)} {display_unit}. "
                f"Chênh lệch {display(abs(delta))} {display_unit}.")
        legacy = None
    else:
        relative = (delta / baseline_value * Decimal("100")).quantize(
            Decimal("0.01") if comparison else Decimal("0.1"), rounding=ROUND_HALF_UP,
        )
        calculations.append({
            "calculation_id": f"calc-{2 * ordinal}",
            "operation": "relative_growth", "operand_fact_ids": fact_ids,
            "result": _format_decimal(relative), "unit": "percent", "validation_status": "valid",
        })
        suffix = f" {display_unit}" if display_unit else ""
        if comparison:
            # A Vietnamese report uses dots for grouped thousands and commas for decimals.
            def display(value):
                return ("-" if value < 0 else "") + _format_vietnamese_report_number(abs(value))
            target, baseline = comparison
            unit_suffix = "%" if percent_comparison else suffix
            delta_suffix = " điểm phần trăm" if percent_comparison else suffix
            label = target_cell["display_label"]
            source = f"Theo bảng ở trang {target_item['page']}, "
            if not label.split()[0].isupper():
                label = label[0].lower() + label[1:]
            prefix = f"{source}{label} năm {target} đạt {display(target_value)}{unit_suffix}"
            baseline_text = f"mức {display(baseline_value)}{unit_suffix} của năm {baseline}"
            if delta:
                direction = "tăng" if delta > 0 else "giảm"
                text = f"{prefix}, {direction} {display(abs(delta))}{delta_suffix} ({display(abs(relative))}%) so với {baseline_text}."
            else:
                text = f"{prefix}, không thay đổi so với {baseline_text}."
        else:
            text = f"Tăng {_format_decimal(delta)}{suffix}, tương ứng khoảng {_format_decimal(relative).replace('.', ',')}%."
        legacy = [
            {"operation": "subtract", "unit": delta_unit,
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


def _lookup_claim(query: str, evidence: list[dict], document_id: str | None, ordinal: int) -> tuple[dict | None, str]:
    metric, year = direct_year_question(query)
    label = _normalized_label(metric)
    candidates = {}
    for item, cell in _table_candidates(query, evidence, year, document_id):
        if not item.get('document_id') or item.get('page') is None:
            continue
        if _normalized_label(cell['label']) not in {label, 'tong ' + label}:
            continue
        key = (item['evidence_id'], cell['row_index'], cell['column_index'])
        candidates[key] = (item, cell)
    if len(candidates) != 1:
        return None, 'ambiguous_lookup' if candidates else 'missing_lookup_cell'
    item, cell = next(iter(candidates.values()))
    source = _source(item, cell)
    unit = cell['unit']
    suffix = f" {unit}" if unit and not cell['value'].endswith(unit) else ''
    text = f"{cell['label']} năm {year}: {cell['value']}{suffix}."
    fact = {'fact_id': f'f{ordinal}-1', 'metric': cell['label'],
            'entity': item['document_id'], 'period': year, 'value': cell['value'],
            'raw_value': cell['value'], 'unit': unit, 'source_refs': [source]}
    claim = {'claim_id': f's{ordinal}', 'requirement_id': f'r{ordinal}',
             'text': text, 'status': 'supported', 'evidence_ids': [item['evidence_id']],
             'source_refs': [source], 'calculation_ids': []}
    return {'claim': claim, 'facts': [fact], 'calculations': [],
            'selected_cells': [cell], 'legacy_calculation': None}, ''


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


def synthesize(question: str, evidence: list[dict], *, document_id: str | None = None,
               document_title: str = "", recover_pair=None) -> dict | None:
    """Return a complete proof or an explicit unsupported result.

    Non-structured requests return None so OCR, visual and other extractive
    handling keep their existing behavior.
    """
    comparison = period_comparison(question)
    shared_year_clauses = shared_year_lookup_clauses(question, document_title) if not comparison else []
    if shared_year_clauses:
        pages = comparison_pages(question)
        evidence = [item for item in evidence if (not pages or item.get("page") in pages)
                    and _table_matches(question, item, check_scope=False)]
        subject = _without_page_scope(question)
        same_year = _SHARED_YEAR_LOOKUP.fullmatch(subject)
        if same_year and "lần lượt" not in subject.casefold():
            metric, year = same_year.groups()
            if any(_normalized_label(_INLINE_UNIT.sub("", cell["label"])) == _normalized_label(metric)
                   for _, cell in _table_candidates(metric, evidence, year, document_id)):
                return None
    clauses = [question] if comparison else shared_year_clauses or GroundedAnswerGenerator._compound_clauses(question) or [question]
    direct_lookups = len(clauses) > 1 and all(direct_year_question(clause) for clause in clauses)
    if not comparison and not direct_lookups and not any(re.search(r"\b(?:tăng|increased?|grew)\b", clause, re.I) and requested_years(clause) or
               "điểm phần trăm" in clause.casefold() for clause in clauses):
        return None
    if not comparison and not direct_lookups and evidence and not any(item.get("type") == "table" for item in evidence):
        # Ordinary prose can state a growth rate directly without exposing
        # operands. Keep that on the extractive path. Only the report-specific
        # amount/delta form opts text evidence into strict numeric proof below;
        # malformed or contradictory instances still fail that proof.
        passage = " ".join(" ".join(str(item.get("content") or "").split())
                           for item in evidence)
        if not re.search(
            r"đạt\s+[\d.,]+\s+(?:tỷ|triệu|nghìn)\b.*?"
            r"\btăng\s+[\d.,]+\s+(?:tỷ|triệu|nghìn)\b", passage, re.I,
        ):
            return None
    requirements = []
    claims = []
    facts = []
    calculations = []
    selected_cells = []
    legacy_calculations = []
    failures = []
    for ordinal, clause in enumerate(clauses, 1):
        numeric = bool(comparison or re.search(r"\b(?:tăng|increased?|grew)\b", clause, re.I) and requested_years(clause)) or "điểm phần trăm" in clause.casefold()
        kind = ("direct_lookup" if direct_lookups else "percentage_point_difference" if "điểm phần trăm" in clause.casefold()
                else "growth" if numeric else "extractive")
        requirements.append({"requirement_id": f"r{ordinal}", "question_text": clause,
                             "kind": kind, "requested_years": list(comparison) if comparison else requested_years(clause),
                             "requested_unit": _unit_signature(clause), "document_scope": document_id})
        result, error = (_lookup_claim(clause, evidence, document_id, ordinal) if direct_lookups else _numeric_claim(clause, evidence, document_id, ordinal, recover_pair)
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
    if direct_lookups and len({fact['entity'] for fact in facts}) > 1:
        failures.append('document_mismatch')
    status = "unsupported" if failures else "supported"
    evidence_ids = list(dict.fromkeys(eid for claim in claims if claim["status"] == "supported" for eid in claim["evidence_ids"]))
    actual = {item["evidence_id"]: item for item in evidence}
    pages = sorted({actual[eid]["page"] for eid in evidence_ids if eid in actual and actual[eid].get("page") is not None})
    return {"version": 1, "status": status, "reason": ", ".join(failures) if failures else None,
            "answer": " ".join(claim["text"] for claim in claims if claim["status"] == "supported") if not failures else "",
            "requirements": requirements, "claims": claims, "facts": facts, "calculations": calculations,
            "selected_cells": selected_cells, "answer_evidence_ids": evidence_ids,
            "pages": pages, "legacy_calculation": legacy_calculations or None}
