"""Recover fiscal cells from cited native PDF rows when structured selection failed."""

import logging
import re
from decimal import Decimal, ROUND_HALF_UP, localcontext

import pymupdf

from app.ingestion.routing import text_quality

from .structured_synthesis import (
    _comparison_number, _INLINE_UNIT, _KNOWN_UNIT, _normalized_label, _source, _unit,
    _vietnamese_report_number, _without_page_scope, comparison_pages, comparison_source_matches,
    financial_company_match, requires_consolidated_results,
)
from .workspace_synthesis import _normalized, _numeric_value, _currency_scale

logger = logging.getLogger(__name__)
_UNIT_PREFIX = re.compile(r'^(?:đơn vị tính|units?)\s*:\s*')


def _label(text):
    text = re.sub(r'^\d+\.\s*', '', _normalized(text))
    text = re.sub(r'\s*\(\d+\s*=.*\)$', '', text)
    if text == 'doanh thu thuần về bán hàng và cung cấp dịch vụ':
        return 'doanh thu thuần'
    return text


def _request(question):
    normalized = _normalized(question)
    if len(re.findall(r'\b(?:19|20)\d{2}\b', normalized)) != 1:
        return None
    match = re.fullmatch(r'so sánh\s+(.+?)\s+năm\s+((?:19|20)\d{2})\s+giữa các tài liệu(?: đã chọn)?[?.]?', normalized)
    return (_label(match[1]), match[2]) if match else None


def _year_comparison_request(question):
    normalized = _normalized(question)
    match = re.fullmatch(r'so sánh\s+(.+?)\s+năm\s+((?:19|20)\d{2})\s+(?:và|với|so với)\s+(?:năm\s+)?((?:19|20)\d{2})[?.]?', normalized)
    if not match:
        match = re.fullmatch(r'(.+?)\s+năm\s+((?:19|20)\d{2})\s+(?:tăng|giảm|thay đổi|chênh lệch)\s+bao nhiêu(?:\s+phần trăm)?\s+so với\s+năm\s+((?:19|20)\d{2})[?.]?', normalized)
    if not match or len(re.findall(r'\b(?:19|20)\d{2}\b', normalized)) != 2:
        return None
    metric, target, baseline = match.groups()
    if target == baseline or re.search(r'[,;?]|\b(?:và|tăng|giảm|so với|chênh lệch)\b', metric):
        return None
    return _label(metric), target, baseline


def normalize_financial_comparison(question, documents):
    """Resolve two explicitly named companies against the two selected titles."""
    if len(documents) != 2:
        return question
    match = re.fullmatch(r'so sánh\s+(.+?)\s+năm\s+((?:19|20)\d{2})\s+của\s+(.+?)\s+và\s+(.+?)[?.]?', _normalized(question))
    if not match or len(re.findall(r'\b(?:19|20)\d{2}\b', _normalized(question))) != 1:
        return question
    metric, period, first, second = match.groups()
    if re.search(r'[,;?]|\b(?:và|tăng|giảm|so với|chênh lệch)\b', metric):
        return question
    titles = [_normalized(document.get('title')) for document in documents]
    matches = [[index for index, title in enumerate(titles)
                if re.search(r'(?<!\w)' + re.escape(name) + r'(?!\w)', title)]
               for name in (first, second)]
    if sorted(matches) != [[0], [1]]:
        return question
    return f'So sánh {metric} năm {period} giữa các tài liệu'


def _lines(page):
    return [(pymupdf.Rect(line['bbox']), ' '.join(span['text'] for span in line['spans']).strip())
            for block in page.get_text('dict', flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)['blocks']
            for line in block.get('lines', [])]


def _declared_unit(text):
    value = _UNIT_PREFIX.sub('', _normalized(text), count=1)
    match = re.fullmatch(r'((?:(?:triệu|tỷ|nghìn|million|billion|thousand)\s+)?(?:vnd|vnđ|đồng|usd))', value)
    if not match:
        return None
    unit = _unit(match[1])
    return 'vnd' if unit in {'vnđ', 'đồng'} else unit


def _contains(box, rect, padding=2):
    return box.x0 - padding <= rect.x0 and rect.x1 <= box.x1 + padding and box.y0 - padding <= rect.y0 and rect.y1 <= box.y1 + padding


def _cited_value(item, metric, raw):
    if item.get('type') == 'table':
        return any(any(_label(cell) == metric for cell in row) and
                   any(re.fullmatch(r'\s*' + re.escape(raw) + r'(?:\s+[-+]?\d+(?:[,.]\d+)?\s*%)?\s*', str(cell))
                       for cell in row)
                   for row in (item.get('metadata') or {}).get('rows', []))
    content = item.get('content') or ''
    return any(_label(line) == metric for line in content.splitlines()) and raw in content.split()


def _facts_on_page(item, lines, metric, period, *, report_numbers=False):
    bbox = item.get('bbox')
    if not bbox or item.get('type') not in {'table', 'text'}:
        return []
    box = pymupdf.Rect(*(bbox[key] for key in ('x0', 'y0', 'x1', 'y1')))
    facts = []
    for label_box, label in lines:
        if _label(label) != metric or not _contains(box, label_box):
            continue
        height = label_box.height
        # Use the cited row/table's horizontal extent to exclude adjacent tables.
        above = [(rect, text) for rect, text in lines if rect.x0 >= box.x0 - height
                 and rect.x1 <= box.x1 + height and rect.y1 <= label_box.y0 + 1
                 and (rect.y1 >= box.y0 - 7 * height if report_numbers else label_box.y0 - rect.y1 <= 20 * height)]
        headers = [(rect, match[1], _declared_unit(match[2] or '')) for rect, text in above
                   if (match := re.fullmatch(r'((?:19|20)\d{2}|năm nay|năm trước)(?:\s*\(([^)]+)\))?', _normalized(text)))]
        fiscal_years = {m[1] for _, text in above if (m := re.search(r'(?:năm tài chính kết thúc ngày|năm kết thúc ngày).*?\bnăm\s+((?:19|20)\d{2})\b', _normalized(text)))}
        for cell_box, raw in lines:
            if (cell_box.x0 <= label_box.x1 or abs(cell_box.y0 - label_box.y0) > height * .25
                    or not _contains(box, cell_box)
                    or (_numeric_value(raw) is None and not (report_numbers and re.fullmatch(r'[-+]?\d{1,3}(?:\.\d{3})+', raw)))
                    or not _cited_value(item, metric, raw)):
                continue
            aligned = [(rect, text, unit) for rect, text, unit in headers
                       if abs(rect.x1 - cell_box.x1) <= 1.5 * height
                       and rect.x0 <= cell_box.x1 + height and rect.x1 >= cell_box.x0 - height]
            if not aligned:
                continue
            nearest_y = max(rect.y0 for rect, _, _ in aligned)
            nearest = [(rect, text, unit) for rect, text, unit in aligned if abs(rect.y0 - nearest_y) <= height * .25]
            if len(nearest) != 1:
                continue
            header_box, header, header_unit = nearest[0]
            if header in {'năm nay', 'năm trước'}:
                if len(fiscal_years) != 1:
                    continue
                year = str(int(next(iter(fiscal_years))) - (header == 'năm trước'))
            else:
                year = header
            if year != period:
                continue
            column_units = {_declared_unit(text) for rect, text in above
                            if header_box.y0 <= rect.y0 <= header_box.y1 + height
                            and abs(rect.x1 - cell_box.x1) <= 1.5 * height
                            and not _UNIT_PREFIX.match(_normalized(text))}
            shared_units = {_declared_unit(text) for rect, text in above
                            if _UNIT_PREFIX.match(_normalized(text))
                            and 0 <= header_box.y0 - rect.y1 <= 3 * height}
            units = {header_unit} if header_unit else (column_units - {None}) or (shared_units - {None})
            if len(units) != 1:
                continue
            unit = next(iter(units))
            if _currency_scale(unit)[0] not in {'vnd', 'usd'}:
                continue
            facts.append({'metric': metric, 'period': period, 'unit': unit, 'value': raw,
                          'source_refs': [_source(item, {'bbox': dict(zip(('x0', 'y0', 'x1', 'y1'), cell_box)),
                                                        'header': period, 'label': label, 'value': raw})]})
    return facts


def consolidated_report_page_mismatch(query, document, page_number, evidence):
    """Reject a readable, explicitly selected page only when it lacks the requested report scope."""
    source = document.get("source_path")
    if not source or not requires_consolidated_results(query):
        return False
    if any(comparison_source_matches(query, item) for item in evidence):
        return False
    try:
        with pymupdf.open(source) as pdf:
            if not 1 <= page_number <= len(pdf):
                return False
            text = pdf[page_number - 1].get_text("text")
    except (OSError, ValueError, RuntimeError, TypeError):
        return False
    # A scan or suspect text layer needs the normal evidence recovery path.
    return (len(re.findall(r"\b[^\W\d_]+\b", text)) >= 8 and text_quality(text) >= 0.9
            and not comparison_source_matches(query, {}, text))


def recover_financial_pair(query, document, evidence, periods):
    """Confirm comparable values directly on the PDF, within a candidate table."""
    source = document.get("source_path")
    if not source:
        return None
    pages = comparison_pages(query)
    wanted = _normalized(query)
    pairs = {}
    units = {"billion:vnd": "tỷ đồng", "million:vnd": "triệu VND", "thousand:vnd": "nghìn VND", "vnd": "VND"}
    seen_pages = {}
    try:
        with pymupdf.open(source) as pdf:
            for item in evidence:
                page = item.get("page")
                if item.get("document_id") != document["document_id"] or item.get("type") != "table":
                    continue
                if not isinstance(page, int) or not 1 <= page <= len(pdf) or (pages and page not in pages):
                    continue
                labels = []
                for row in (item.get("metadata") or {}).get("rows", []):
                    for raw in row[:2]:
                        label = " ".join(str(raw).split())
                        inline = _INLINE_UNIT.search(label)
                        if inline and _KNOWN_UNIT.fullmatch(inline[1]):
                            label = label[:inline.start()]
                        metric = _label(label)
                        if any(char.isalpha() for char in metric) and re.search(r"\b" + re.escape(metric) + r"\b", wanted):
                            if (metric, label) not in labels:
                                labels.append((metric, label))
                if not labels:
                    continue
                if page not in seen_pages:
                    if len(seen_pages) == 3:
                        continue
                    lines = _lines(pdf[page - 1])
                    if not comparison_source_matches(query, item, " ".join(text for _, text in lines)):
                        continue
                    seen_pages[page] = lines
                for metric, label in labels:
                    results = []
                    for period in periods:
                        hits = _facts_on_page(item, seen_pages[page], metric, period, report_numbers=True)
                        if len(hits) != 1 or hits[0]["unit"] not in units:
                            break
                        hit = hits[0]
                        ref = hit["source_refs"][0]
                        display = re.sub(r"^\d+\.\s*", "", label)
                        results.append((item, {"evidence_id": item["evidence_id"], "page": page,
                                               "value": hit["value"], "header": period, "bbox": ref["bbox"],
                                               "unit": units[hit["unit"]], "label": display, "display_label": display}))
                    if len(results) == 2 and results[0][1]["unit"] == results[1][1]["unit"]:
                        key = (metric, results[0][1]["unit"], *(_comparison_number(cell) for _, cell in results))
                        if None not in key:
                            pairs.setdefault(key, results)
    except (OSError, ValueError, RuntimeError, TypeError):
        logger.exception("Unable to recover financial comparison")
        return None
    return next(iter(pairs.values())) if len(pairs) == 1 else None


def recover_unruled_financial_row(question, document, page_number, periods):
    """Prove one same-metric comparison on a selected financial statement page."""
    source = document.get("source_path")
    if not source or re.search(r"\b(?:chênh lệch|bảng\s*\d+)\b", question, re.I):
        return None
    subject = _without_page_scope(question)
    request = re.match(r"\s*(?:so sánh\s+)?([^,;?]+?)\s+năm\s+((?:19|20)\d{2})", subject, re.I)
    if not request or request[2] != periods[0]:
        return None
    company = financial_company_match(subject)
    label = request[1]
    if company and label.endswith(company["company"]):
        label = label[:-len(company["company"])].strip()
    metric = _label(label)
    units = {"billion:vnd": "tỷ VND", "million:vnd": "triệu VND", "thousand:vnd": "nghìn VND"}
    try:
        with pymupdf.open(source) as pdf:
            if not 1 <= page_number <= len(pdf):
                return None
            lines = _lines(pdf[page_number - 1])
    except (OSError, ValueError, RuntimeError, TypeError):
        return None
    page_text = " ".join(text for _, text in lines)
    normalized = _normalized_label(page_text)
    if ("hop nhat" not in normalized
            or not re.search(r"bao cao (?:tai chinh|tinh hinh tai chinh|ket qua (?:hoat dong )?kinh doanh)", normalized)
            or not comparison_source_matches(question, {}, page_text)):
        return None

    headers = [(box, year[1]) for box, text in lines
               if (year := re.fullmatch(r"(?:(?:\d{1,2}/){2})?((?:19|20)\d{2})", text))]
    matches = []
    for label_box, text in lines:
        if _label(text) != metric:
            continue
        tolerance = max(10, label_box.height)
        above = [(box, year) for box, year in headers if box.y1 < label_box.y0 and box.x1 > label_box.x1]
        if not above:
            continue
        nearest = max(box.y0 for box, _ in above)
        columns = sorted((entry for entry in above if abs(entry[0].y0 - nearest) < tolerance / 2),
                         key=lambda entry: entry[0].x1)[:2]
        if len(columns) != 2 or {year for _, year in columns} != set(periods):
            continue
        row = []
        for box, year in columns:
            column_units = {unit for rect, raw in lines
                            if abs(rect.x1 - box.x1) < tolerance and abs(rect.y0 - box.y1) < tolerance
                            and (unit := _declared_unit(raw)) in units}
            values = [(rect, raw) for rect, raw in lines if rect.x0 > label_box.x1
                      and abs(rect.x1 - box.x1) < tolerance
                      and abs(rect.y0 - label_box.y0) < tolerance * .4
                      and _vietnamese_report_number(raw) is not None]
            if len(column_units) != 1 or len(values) != 1:
                break
            row.append((year, *values[0], next(iter(column_units))))
        if len(row) != 2 or row[0][3] != row[1][3]:
            continue
        if any(label_box.x1 < rect.x0 < row[-1][1].x0
               and abs(rect.y0 - label_box.y0) < tolerance * .4
               and any(char.isalpha() for char in raw) for rect, raw in lines):
            continue
        matches.append((label_box, text, row))
    if len(matches) != 1:
        return None
    label_box, label, row = matches[0]
    box = label_box | row[0][1] | row[1][1]
    keys = ("x0", "y0", "x1", "y1")
    evidence_id = f"{document['document_id']}:page:{page_number}:native-financial:{round(label_box.x0)}:{round(label_box.y0)}"
    unit = units[row[0][3]]
    return {
        "evidence_id": evidence_id, "document_id": document["document_id"], "page": page_number,
        "type": "table", "bbox": dict(zip(keys, box)),
        "content": f"{label} ({unit}) " + " ".join(f"{year}: {value}" for year, _, value, _ in row),
        "caption": label, "provenance": ["native_financial_row"],
        "context_path": ["Báo cáo kết quả hoạt động kinh doanh hợp nhất"] if requires_consolidated_results(question) else [],
        "metadata": {"unit": unit, "rows": [["Chỉ tiêu", *(entry[0] for entry in row)],
                                            [label, *(entry[2] for entry in row)]],
                     "cell_bboxes": [[None, None, None],
                                     [dict(zip(keys, label_box)), *(dict(zip(keys, entry[1])) for entry in row)]]},
    }


def recover_report_revenue_total(document, elements, year):
    """Read the unrounded-billion value from a financial-results table, not an ESG table."""
    source = document.get("source_path")
    if not source:
        return None
    metric = "doanh thu thuần"
    matches = {}
    lines_by_page = {}
    try:
        with pymupdf.open(source) as pdf:
            for item in elements:
                if item.get("document_id") != document["document_id"] or item.get("type") != "table":
                    continue
                scope = _normalized(" ".join(item.get("context_path") or []))
                if not re.search(r"kết quả (?:hoạt động )?kinh doanh|kết quả tài chính", scope):
                    continue
                rows = (item.get("metadata") or {}).get("rows", [])
                if not any(any(_label(value) == metric for value in row[:2]) for row in rows):
                    continue
                page = item.get("page")
                if not isinstance(page, int) or not 1 <= page <= len(pdf):
                    continue
                if page not in lines_by_page:
                    if len(lines_by_page) == 3:
                        return None
                    lines_by_page[page] = _lines(pdf[page - 1])
                for fact in _facts_on_page(item, lines_by_page[page], metric, year, report_numbers=True):
                    if fact["unit"] == "billion:vnd":
                        box = fact["source_refs"][0]["bbox"]
                        matches[(page, fact["value"], tuple(box.values()))] = item, {"value": fact["value"], "bbox": box}
    except (OSError, ValueError, RuntimeError, TypeError):
        logger.exception("Unable to recover financial-results revenue")
        return None
    return next(iter(matches.values())) if len(matches) == 1 else None


def recover_financial_facts(question, path, evidence):
    request = _request(question)
    if request is None:
        return []
    facts = []
    try:
        with pymupdf.open(path) as pdf:
            pages = {}
            for item in evidence.values():
                page = item.get('page')
                if not isinstance(page, int) or not 1 <= page <= len(pdf):
                    continue
                if page not in pages:
                    pages[page] = _lines(pdf[page - 1])
                facts.extend(_facts_on_page(item, pages[page], *request))
    except (OSError, ValueError, RuntimeError, TypeError):
        logger.exception('Unable to recover cited fiscal rows')
        return []
    return facts


def exact_financial_answer(question, document, elements, *, allow_single_period=True, expected_unit=None):
    """Answer only an unambiguous indexed native row; otherwise defer to retrieval."""
    request = _year_comparison_request(question) or (_request(question) if allow_single_period else None)
    if request is None or not document.get('source_path'):
        return None
    metric, *periods = request
    identity = document['document_id']
    candidates = {}
    for item in elements:
        if item.get('document_id') != identity:
            continue
        if item.get('type') == 'table':
            labels = (cell for row in (item.get('metadata') or {}).get('rows', []) for cell in row)
        elif item.get('type') == 'text':
            labels = (item.get('content') or '').splitlines()
        else:
            continue
        if any(_label(label) == metric for label in labels):
            candidates[item['evidence_id']] = item
            if len(candidates) > 32:
                return None
    pages = {item.get('page') for item in candidates.values()}
    if len(pages) != 1:
        return None
    page = next(iter(pages))
    try:
        with pymupdf.open(document['source_path']) as pdf:
            if not isinstance(page, int) or not 1 <= page <= len(pdf):
                return None
            lines = _lines(pdf[page - 1])
            if sum(_label(label) == metric for _, label in lines) != 1:
                return None
            facts = [fact for period in periods for item in candidates.values()
                     for fact in _facts_on_page(item, lines, metric, period)]
    except (OSError, ValueError, RuntimeError, TypeError):
        logger.exception('Unable to verify exact financial row')
        return None
    # Overlapping indexed blocks may cite the same physical cell. Distinct cells
    # or units are ambiguous, even when their displayed values happen to agree.
    verified = []
    for period in periods:
        matching = [fact for fact in facts if fact['period'] == period]
        cells = {(fact['value'], fact['unit'], tuple(fact['source_refs'][0]['bbox'].values())) for fact in matching}
        if len(cells) != 1:
            return None
        fact = matching[0]
        raw = fact['value']
        number = _numeric_value(raw)
        if number is None:
            return None
        verified.append({**fact, 'fact_id': f'f{len(verified) + 1}', 'entity': identity,
                         'raw_value': raw, 'value': format(number, 'f')})
    refs = [fact['source_refs'][0] for fact in verified]
    unit = verified[0]['unit']
    if (expected_unit is not None and unit != expected_unit) or any(fact['unit'] != unit for fact in verified):
        return None
    display_unit = {'vnd': 'VND', 'million:vnd': 'triệu VND', 'billion:vnd': 'tỷ VND',
                    'thousand:vnd': 'nghìn VND', 'usd': 'USD', 'million:usd': 'triệu USD',
                    'billion:usd': 'tỷ USD', 'thousand:usd': 'nghìn USD'}[unit]
    calculations = []
    kind = 'extractive'
    answer = f"{metric.capitalize()} năm {periods[0]}: {verified[0]['raw_value']} {display_unit}"
    if len(verified) == 2:
        if refs[0]['bbox'] == refs[1]['bbox']:
            return None
        target, baseline = (Decimal(fact['value']) for fact in verified)
        if baseline <= 0:
            return None
        with localcontext() as context:
            context.prec = 60
            delta = target - baseline
            relative = (delta / baseline * 100).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)
        direction = 'Tăng' if delta > 0 else 'Giảm' if delta < 0 else 'Không đổi'
        answer += f"; năm {periods[1]}: {verified[1]['raw_value']} {display_unit}. {direction}"
        if delta:
            answer += f" {format(abs(delta), 'f').replace('.', ',')} {display_unit}, tương ứng khoảng {format(abs(relative), 'f').replace('.', ',')}%"
        kind = 'growth'
        calculations = [
            {'calculation_id': 'calc-1', 'operation': 'subtract', 'operand_fact_ids': ['f1', 'f2'],
             'result': format(delta, 'f'), 'unit': unit, 'validation_status': 'valid'},
            {'calculation_id': 'calc-2', 'operation': 'relative_growth', 'operand_fact_ids': ['f1', 'f2'],
             'result': format(relative, 'f'), 'unit': 'percent', 'validation_status': 'valid'},
        ]
    answer += f' (trang {page}).'
    ids = list(dict.fromkeys(ref['evidence_id'] for ref in refs))
    claim = {'claim_id': 's1', 'requirement_id': 'r1', 'text': answer, 'status': 'supported',
             'evidence_ids': ids, 'source_refs': refs, 'calculation_ids': [calc['calculation_id'] for calc in calculations]}
    synthesis = {'version': 1, 'status': 'supported', 'answer': answer,
                 'requirements': [{'requirement_id': 'r1', 'question_text': question, 'kind': kind,
                                   'requested_years': periods, 'document_scope': identity, 'status': 'supported'}],
                 'claims': [claim], 'facts': verified, 'calculations': calculations, 'selected_cells': [],
                 'answer_evidence_ids': ids, 'pages': [page]}
    return {'answer': answer, 'grounding_status': 'grounded', 'reasoning_type': kind,
            'pages': [page], 'evidence': [candidates[evidence_id] for evidence_id in ids],
            'metadata': {'answer_evidence_ids': ids, 'synthesis': synthesis, 'answer_route': 'exact_financial_row'}}
