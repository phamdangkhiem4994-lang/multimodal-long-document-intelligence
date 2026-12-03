"""Question-aware selection heuristics; never synthesize missing table cells."""
import re
import unicodedata
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP


STOPWORDS = set('ở trang page trong của là và với các một những cho từ theo về có hay không năm bao nhiêu nào gì ra đó khi được như thì the a an is are was what which who where how in on of and for to does do include'.split())


def tokens(text):
    return set(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))


def focus_tokens(query):
    return {word for word in tokens(query) - STOPWORDS if not word.isdigit()}


def locator_query(query):
    return bool(re.search(r'\b(?:số|câu(?:\s+hỏi)?|mục|bài)\s*\d{1,3}\b(?![-‑–‐]\s*hop)', query.casefold())) or any(phrase in query.casefold() for phrase in (
        'mục nào', 'câu nào', 'phần nào', 'đoạn nào', 'tiêu đề', 'heading',
        'which section', 'which item', 'which question', 'where in'))


def requested_years(query):
    # A table's date range identifies the table, not the requested value years.
    query = re.sub(r'(?:giai\s+đoạn|period)\s*(?:19|20)\d{2}\s*[-–—]\s*(?:19|20)\d{2}', '', query, flags=re.I)
    return list(dict.fromkeys(re.findall(r'\b(?:19|20)\d{2}\b', query)))


def explicit_comparison_baseline(query, *, ratio=False):
    match = re.search(r'\bso với\s+(?:cùng kỳ\s+)?(?:năm\s+)?((?:19|20)\d{2})\b', query, re.I)
    if ratio and not match:
        match = re.search(r'\b(?:bao nhiêu|mấy)\s+lần\s+(?:của\s+)?(?:năm\s+)?((?:19|20)\d{2})\b', query, re.I)
    return match[1] if match else None


def selection_bonus(query, item, *, retrieval=False):
    if locator_query(query):
        return 0.0
    kind = item.get('type', '').lower()
    if retrieval and ownership_request(query) and kind == 'table':
        # For ownership lookups, a complete legal-name match within a single
        # numeric row is more discriminating than table-level keyword overlap.
        # Legacy PDFs may not have column headers until the page is reopened.
        return 1.0 if entity_ownership_row_match(query, item) else 0.0
    # Captions remain useful retrieval seeds for linked visual evidence.
    if retrieval and kind == 'caption':
        return 0.0
    text = str(item.get('content', ''))
    table_number = re.search(r'\b(?:bảng|table)\s*(\d+)\b', query.casefold())
    caption = str(item.get('caption', ''))
    table_match = kind == 'table' and table_number and re.search(
        r'\b(?:bảng|table)\s*' + table_number[1] + r'\b', caption, re.I)
    if kind in {'heading', 'caption'} or (text.isupper() and len(text) < 220):
        return -.45
    years = requested_years(query)
    numeric = any(not re.fullmatch(r'(?:19|20)\d{2}', number)
                  for number in re.findall(r'\b\d[\d.,]*%?', text))
    if not focus_tokens(query) & tokens(text):
        return 0.0
    module_pattern = r'\b(?:modules?|components?|mô[- ]đun)\b'
    subject = focus_tokens(query) - {'module', 'modules', 'component', 'components',
        'system', 'hệ', 'thống', 'chính', 'trên', 'mô', 'đun'}
    scoped_text = text + ' ' + ' '.join(str(part) for part in item.get('context_path', []))
    if (re.search(module_pattern, query, re.I)
        and any(word in query.casefold() for word in ('những', 'nào', 'gồm', 'include', 'which', 'what modules'))
        and re.search(module_pattern, text, re.I)
        and re.search(r'\(\d+\)', text)
        and subject and subject <= tokens(scoped_text)):
        # An enumerated component list supplies the requested answer form.
        return 1.0
    rows = item.get('metadata', {}).get('rows', [])
    if kind == 'table' and rows and not any(sum(bool(str(cell or '').strip()) for cell in row) >= 2 for row in rows[1:]):
        return -.45
    if kind == 'table' and len(rows) >= 2 and numeric:
        headers = {str(cell).strip() for cell in rows[0]}
        if table_match:
            return .55
        return .35 if years and set(years) <= headers else .15
    return .12 if numeric or len(tokens(text)) >= 8 else 0.0


def _scope_matches(query, item):
    source = ' '.join([str(item.get('content', '')), str(item.get('caption', '')),
                       *[str(part) for part in item.get('context_path', [])]]).casefold()
    scopes = re.findall(
        r'(?:dịch vụ|khối|mảng|thị trường)\s+.+?(?=\s+(?:giai đoạn|năm|là|đạt|chiếm|đóng góp|cho biết)|[,.?;]|$)',
        query.casefold())
    return all(focus_tokens(scope) <= tokens(source) for scope in scopes)


def _unit_signature(text):
    match = re.search(r'\b(tỷ|triệu|nghìn|billion|million|thousand)\s+(vnđ|vnd|usd|đồng|dollars?)\b', text.casefold())
    if not match:
        return None
    scale = {'tỷ': 'billion', 'triệu': 'million', 'nghìn': 'thousand'}.get(match[1], match[1])
    currency = 'vnd' if match[2] in {'vnđ', 'vnd', 'đồng'} else 'usd'
    return scale, currency


def _normalized_label(text):
    """Normalize PDF cell line breaks and Vietnamese accents for exact labels."""
    decomposed = unicodedata.normalize('NFD', str(text)).casefold().replace('đ', 'd')
    plain = ''.join(char for char in decomposed if unicodedata.category(char) != 'Mn')
    plain = re.sub(r'\bcong ty cp\b', 'cong ty co phan', plain)
    return ' '.join(re.findall(r'\w+', plain))


def entity_percentage_request(query):
    normalized = _normalized_label(query)
    return (
        'ty le bieu quyet' in normalized
        and 'ty le loi ich' in normalized
        and ('cong ty' in normalized or 'company' in normalized)
    )


def _ownership_comparison_metric(query):
    normalized = _normalized_label(query)
    if 'diem phan tram' not in normalized:
        return None
    metrics = [metric for metric in ('bieu quyet', 'loi ich') if f'ty le {metric}' in normalized]
    return metrics[0] if len(metrics) == 1 else None


def ownership_request(query):
    return entity_percentage_request(query) or bool(_ownership_comparison_metric(query))


def _ownership_name(name):
    normalized = _normalized_label(name)
    return normalized.removeprefix('cong ty ') if len(normalized) >= 18 else ''


def _ownership_name_match(name, normalized_query):
    label = _ownership_name(name)
    return re.search(r'\b' + re.escape(label) + r'\b', normalized_query) if label else None


def entity_ownership_row_match(query, item):
    """Find the requested legal entity and two numeric rates in one table row.

    This is a retrieval hint, not proof of which rate belongs to which metric.
    Sufficiency and answer generation require actual column headers as well.
    """
    if (not ownership_request(query) or item.get('type') != 'table'
            or not _table_matches(query, item, check_scope=False)):
        return False
    metadata = item.get('metadata') or {}
    rows = metadata.get('rows') or []
    names = _ownership_name_columns(metadata.get('column_headers') or (rows[0] if rows else []))
    query_name = _normalized_label(query)
    for row in rows:
        matched_names = [
            index for index, value in enumerate(row)
            if (not names or index in names) and _ownership_name_match(value, query_name)
        ]
        if not matched_names:
            continue
        numeric_columns = [
            index for index, value in enumerate(row)
            if index not in matched_names
            and re.fullmatch(r'\d{1,3}(?:[.,]\d{1,2})?%?', str(value).strip())
        ]
        if len(numeric_columns) >= 2:
            return True
    return False


def _ownership_name_columns(headers):
    legal_names = {'ten cong ty', 'ten phap nhan', 'ten doanh nghiep', 'company name', 'legal name'}
    return {index for index, header in enumerate(headers) if _normalized_label(header) in legal_names}


def select_entity_percentage_cells(query, evidence):
    """Select two ownership rates only from the same, explicitly named entity row."""
    if not entity_percentage_request(query):
        return None
    normalized_query = _normalized_label(query)
    options = []
    for rank, item in enumerate(evidence):
        if item.get('type') != 'table' or not _table_matches(query, item, check_scope=False):
            continue
        metadata = item.get('metadata') or {}
        rows = metadata.get('rows') or []
        if not rows:
            continue
        # PyMuPDF may expose table headers outside the extracted rows. Prefer
        # the explicit column schema when present; don't assume rows[0] is it.
        declared = metadata.get('column_headers') or []
        headers = [_normalized_label(cell) for cell in (declared or rows[0])]
        if len(headers) != len(rows[0]):
            continue
        voting = next((i for i, cell in enumerate(headers) if 'bieu quyet' in cell), None)
        interest = next((i for i, cell in enumerate(headers) if 'loi ich' in cell), None)
        if voting is None or interest is None or voting == interest:
            continue
        name_columns = _ownership_name_columns(declared or rows[0])
        first_row_labels = [_normalized_label(cell) for cell in rows[0]]
        header_in_rows = (
            first_row_labels[voting] == headers[voting]
            and first_row_labels[interest] == headers[interest]
        )
        for row_index, row in enumerate(rows[1:] if header_in_rows else rows,
                                        start=1 if header_in_rows else 0):
            if len(row) <= max(voting, interest):
                continue
            names = [
                str(cell).strip() for i, cell in enumerate(row)
                if i not in {voting, interest} and (not name_columns or i in name_columns)
            ]
            matches = [name for name in names if _ownership_name_match(name, normalized_query)]
            if not matches:
                continue
            company_name = max(matches, key=lambda name: len(_normalized_label(name)))
            values = [str(row[col]).strip() for col in (voting, interest)]
            if not all(re.fullmatch(r'\d{1,3}(?:[.,]\d{1,2})?%?', value) for value in values):
                continue
            options.append((len(_normalized_label(company_name)), -rank, item,
                            row_index, company_name, (voting, interest), values))
    if not options:
        return None
    most_specific = max(option[0] for option in options)
    if len({tuple(map(_parse_decimal, option[-1])) for option in options if option[0] == most_specific}) != 1:
        return None
    _, _, item, row_index, company_name, columns, values = max(options, key=lambda result: result[:2])
    boxes = (item.get('metadata') or {}).get('cell_bboxes') or []
    cells = []
    for col, metric, value in zip(columns, ('Tỷ lệ biểu quyết', 'Tỷ lệ lợi ích'), values):
        box = boxes[row_index][col] if row_index < len(boxes) and col < len(boxes[row_index]) else None
        cells.append({
            'evidence_id': item['evidence_id'], 'page': item.get('page'),
            'row_index': row_index, 'column_index': col, 'header': metric,
            'label': company_name, 'value': value, 'unit': '%', 'bbox': box,
        })
    answer = (f'{company_name}: tỷ lệ biểu quyết {values[0].rstrip("%")}% '
              f'và tỷ lệ lợi ích {values[1].rstrip("%")}%.')
    return answer, item['evidence_id'], cells


def _table_matches(query, item, *, check_scope=True):
    if check_scope and not _scope_matches(query, item):
        return False
    requested = re.search(r'\b(?:bảng|table)\s*(\d+)\b', query.casefold())
    if requested and not re.search(r'\b(?:bảng|table)\s*' + requested[1] + r'\b', str(item.get('caption', '')), re.I):
        return False
    unit = _unit_signature(query)
    if unit:
        metadata = item.get('metadata', {})
        declared = str(metadata.get('unit', '')) + ' ' + ' '.join(str(value) for value in (metadata.get('rows') or [[]])[0])
        if unit != _unit_signature(declared):
            return False
    return True


def _hop_levels(text):
    mentions = re.findall(r'\b(?:(\d+)\s*[-‑–‐]\s*hop|suy luận\s+(\d+)\s+bước)\b', text, re.I)
    return list(dict.fromkeys(first or second for first, second in mentions))


def numbered_metric_table(query):
    match = re.search(r'\b(?:bảng|table)\s*(\d+)\b', query, re.I)
    metric = re.search(r'\b(?:f1|precision|recall|vram|thời gian|số token)\b', query, re.I)
    return match[1] if match and (_hop_levels(query) or metric) else None


def matching_table_evidence(query, evidence):
    return [item for item in evidence if item.get('type') == 'table' and _table_matches(query, item)]


def missing_numbered_hop_rows(query, tables):
    existing = {
        level for item in tables
        for row in (item.get('metadata') or {}).get('rows', [])[1:] if row
        for level in _hop_levels(str(row[0]))
    }
    return [level for level in _hop_levels(query) if level not in existing], bool(existing)


def missing_metric_fields(query, tables):
    # Explicit extra metrics must have a column before a partial row can be
    # described as a complete answer. Match these aliases as whole fields.
    patterns = {
        'F1': r'\bf1\b', 'Precision': r'\bprecision\b', 'Recall': r'\brecall\b',
        'VRAM': r'\bvram\b', 'số token': r'\b(?:số token|token count)\b',
        'thời gian': r'\b(?:thời gian|mili\s+giây|ms|milliseconds?)\b',
    }
    headers = ' '.join(str(field) for item in tables
                       for field in ((item.get('metadata') or {}).get('rows') or [[]])[0])
    return [field for field, pattern in patterns.items()
            if re.search(pattern, query, re.I) and not re.search(pattern, headers, re.I)]


def _row_matches(query, label, item, *, match_hops=True):
    hops = _hop_levels(query) if match_hops else []
    if hops and not set(hops) <= set(_hop_levels(label)):
        return False
    method = re.search(r'\b(?:phương pháp|method|model|mô hình)\s+(\w+)\b', query.casefold())
    if method and method[1] not in tokens(label):
        return False
    return True


def span_matches_constraints(query, span, item):
    if item.get('type') == 'table' and not _table_matches(query, item):
        return False
    years = set(requested_years(query))
    source_years = set(re.findall(r'\b(?:19|20)\d{2}\b', span))
    if years and source_years and not years & source_years:
        # "up 156% compared with 2023" is a 2024 result with 2023 as baseline.
        baselines = set(re.findall(r'(?:so với|compared (?:with|to))\s+(?:năm\s+|year\s+)?((?:19|20)\d{2})\b', span, re.I))
        if not (source_years <= baselines and all(str(int(year) + 1) in years for year in source_years)):
            contextual_years = set(re.findall(r'\b(?:19|20)\d{2}\b',
                ' '.join(str(part) for part in item.get('context_path', []) or [])))
            if not years & contextual_years:
                return False
    normalized_query = _normalized_label(query)
    normalized_span = _normalized_label(span)
    if ('loi nhuan sau thue' in normalized_query
        and 'loi nhuan sau thue chua phan phoi' not in normalized_query
        and 'loi nhuan sau thue chua phan phoi' in normalized_span):
        return False
    if entity_percentage_request(query) and item.get('type') != 'table':
        return False
    requested_unit = _unit_signature(query)
    declared_unit = _unit_signature(span)
    if requested_unit and declared_unit and requested_unit != declared_unit:
        return False
    return True


def select_year_cells(query, evidence):
    years = requested_years(query)
    if not years or locator_query(query):
        return None
    wanted = focus_tokens(query)
    candidates = []
    for rank, item in enumerate(evidence):
        if item.get('type') != 'table':
            continue
        if not _table_matches(query, item):
            continue
        metadata = item.get('metadata', {})
        rows = metadata.get('rows', [])
        if len(rows) < 2:
            continue
        header = [str(cell).strip() for cell in rows[0]]
        if not set(years) <= set(header) or any(header.count(year) != 1 for year in years):
            continue
        columns = [header.index(year) for year in years]
        for row_index, row in enumerate(rows[1:], 1):
            if not row or len(row) <= max(columns):
                continue
            label = str(row[0]).strip()
            if not _row_matches(query, label, item):
                continue
            label_tokens = focus_tokens(label)
            overlap = len(wanted & label_tokens)
            if not overlap or not label_tokens:
                continue
            if overlap / len(label_tokens) < .5:
                continue
            values = [str(row[col] or '').strip() for col in columns]
            if any(not re.fullmatch(r'[-+]?\d[\d.,]*%?', value) for value in values):
                continue
            score = overlap / len(label_tokens) + overlap / max(len(wanted), 1)
            candidates.append((score, -rank, item, label, row_index, columns, values))
    if not candidates:
        return None
    _, _, item, label, row_index, columns, values = max(candidates, key=lambda entry: entry[:2])
    unit = str(item.get('metadata', {}).get('unit', '')).strip()
    cells = []
    boxes = item.get('metadata', {}).get('cell_bboxes', [])
    for col, value, year in zip(columns, values, years):
        cell_box = boxes[row_index][col] if row_index < len(boxes) and col < len(boxes[row_index]) else None
        cells.append({'evidence_id': item['evidence_id'], 'page': item.get('page'),
            'row_index': row_index, 'column_index': col, 'header': year,
            'label': label, 'value': value, 'unit': unit, 'bbox': cell_box})
    answer = label + ': ' + '; '.join(f'{year}: {value}' + (f' {unit}' if unit else '')
                                   for year, value in zip(years, values)) + '.'
    return answer, item['evidence_id'], cells


def select_year_row(query, evidence):
    """Look up a single metric when years are the table's row labels."""
    years = requested_years(query)
    if len(years) != 1 or locator_query(query):
        return None
    year = years[0]
    normalized = _normalized_label(query)
    # Only simple lookups qualify; comparisons and scoped metrics need other selectors.
    subject = re.sub(r'\b(?:what|is|the|in|for|of|how|much|was|nam|la|bao|nhieu|year|cho|biet)\b', ' ', normalized)
    subject = ' '.join(word for word in subject.split() if word != year)
    aliases = {'revenue': 'doanh thu', 'doanh thu': 'doanh thu'}
    target = aliases.get(subject, subject)
    if not target:
        return None
    matches = []
    for item in evidence:
        if item.get('type') != 'table' or not _table_matches(query, item):
            continue
        metadata = item.get('metadata') or {}
        rows = metadata.get('rows') or []
        if len(rows) < 2:
            continue
        headers = [_normalized_label(cell) for cell in rows[0]]
        year_columns = [i for i, header in enumerate(headers) if header in {'year', 'nam'}]
        metric_columns = [i for i, header in enumerate(headers) if aliases.get(header, header) == target]
        if len(year_columns) != 1 or len(metric_columns) != 1:
            continue
        year_col, metric_col = year_columns[0], metric_columns[0]
        if year_col == metric_col:
            continue
        matching_rows = [(i, row) for i, row in enumerate(rows[1:], 1)
                         if len(row) > max(year_col, metric_col) and str(row[year_col]).strip() == year]
        if len(matching_rows) != 1:
            continue
        row_index, row = matching_rows[0]
        raw = str(row[metric_col] or '').strip()
        value_match = re.fullmatch(r'([-+]?\d[\d.,]*)(?:\s*(%|million(?: USD)?|billion(?: USD)?|thousand(?: USD)?|triệu(?: đồng| VNĐ)?|tỷ(?: đồng| VNĐ)?|nghìn(?: đồng| VNĐ)?))?', raw, re.I)
        if not value_match:
            continue
        value, inline_unit = value_match.groups()
        declared_unit = str(metadata.get('unit') or '').strip()
        if inline_unit and declared_unit and _normalized_label(inline_unit) != _normalized_label(declared_unit):
            continue
        unit = inline_unit or declared_unit
        boxes = metadata.get('cell_bboxes') or []
        bbox = boxes[row_index][metric_col] if row_index < len(boxes) and metric_col < len(boxes[row_index]) else None
        label = str(rows[0][metric_col]).strip()
        cell = {'evidence_id': item['evidence_id'], 'page': item.get('page'),
                'row_index': row_index, 'column_index': metric_col, 'header': label,
                'label': year, 'value': value, 'unit': unit, 'bbox': bbox}
        matches.append((item, label, value, unit, cell))
    if not matches or len({(match[2], match[3]) for match in matches}) != 1:
        return None
    item, label, value, unit, cell = matches[0]
    vietnamese = bool(re.search(r'\b(?:nam|la|bao nhieu|cho biet|doanh thu)\b', normalized))
    display_label = 'Doanh thu' if vietnamese and target == 'doanh thu' else label
    display_unit = {'million': 'triệu', 'billion': 'tỷ', 'thousand': 'nghìn'}.get(unit.casefold(), unit) if vietnamese else unit
    display_value = value + (display_unit if display_unit == '%' else f' {display_unit}' if display_unit else '')
    answer = f'{display_label} năm {year} là {display_value}.' if vietnamese else f'{label} in {year} was {display_value}.'
    return answer, item['evidence_id'], [cell]


def _matrix_field_matches(label, query):
    normalized = _normalized_label(label)
    # Units are printed in the label, but may be omitted from the question.
    field = _normalized_label(re.sub(r'\([^)]*\)', '', str(label)))
    aliases = {field, normalized}
    if 'di chuyen toi da' in normalized and 'lan sac' in normalized:
        aliases.update({'pham vi di chuyen toi da', 'kha nang di chuyen toi da',
                        'quang duong di chuyen toi da', 'quang duong moi lan sac', 'di xa hon',
                        'maximum range', 'driving range'})
    if 'ban giao' in normalized and 'khach hang' in normalized:
        aliases.update({'bat dau giao xe', 'thoi diem giao xe', 'thoi diem ban giao', 'delivery date'})
    return any(alias and re.search(r'\b' + re.escape(alias) + r'\b', query) for alias in aliases)


def table_footnote_request(query):
    return bool(re.match(
        r'^(?:(?:theo|according to) )?(?:chu thich (?:cua )?bang|(?:the )?table footnote)\b',
        _normalized_label(query),
    ))


def anonymous_table_label(query):
    if not re.search(r'\b(?:ten thuong hieu that|ten that|ten phap nhan|real name|actual name)\b',
                     _normalized_label(query)):
        return None
    if not re.search(r'\b(?:bang|table)\b', _normalized_label(query)):
        return None
    return re.search(r'\b(?i:hãng|thương hiệu|công ty|brand|company)\s+([A-Z])\b', query)


def select_anonymous_table_name(query, alias, evidence):
    code_headers = {'ky hieu', 'ma', 'ma hang', 'nhan', 'hang', 'thuong hieu', 'alias', 'code', 'label'}
    name_headers = {'ten thuong hieu', 'ten thuong hieu that', 'ten that', 'ten cong ty', 'ten phap nhan',
                    'actual name', 'real name', 'brand name', 'legal name'}
    labels = {_normalized_label(alias[0]), alias[1].casefold()}
    matches = {}
    for item in evidence:
        if item.get('type') != 'table' or not _table_matches(query, item):
            continue
        metadata = item.get('metadata') or {}
        rows = metadata.get('rows') or []
        headers = [_normalized_label(value) for value in (metadata.get('column_headers') or (rows[0] if rows else []))]
        codes = [index for index, header in enumerate(headers) if header in code_headers]
        names = [index for index, header in enumerate(headers) if header in name_headers]
        if len(codes) != 1 or len(names) != 1:
            continue
        code, name = codes[0], names[0]
        for row in rows:
            if len(row) <= max(code, name) or _normalized_label(row[code]) not in labels:
                continue
            value = ' '.join(str(row[name] or '').split())
            normalized = _normalized_label(value)
            if len(normalized) > 1 and normalized not in labels and any(char.isalpha() for char in value):
                matches.setdefault(normalized, (f'{alias[0][0].upper() + alias[0][1:]} là {value}.', item))
    return next(iter(matches.values())) if len(matches) == 1 else None


def table_footnote_markers(query, table):
    if not _table_matches(query, table):
        return set()
    metadata = table.get('metadata') or {}
    labels = [row[0] for row in metadata.get('rows', []) if row]
    labels.extend(metadata.get('column_headers') or [])
    markers = set()
    normalized = _normalized_label(query)
    for label in labels:
        marker = re.search(r'(?:\((\*+\d*)\)|(\*+\d*))\s*$', str(label))
        if marker and _matrix_field_matches(label, normalized):
            markers.add(marker[1] or marker[2])
    return markers


def table_footnote_texts(content, marker):
    notes = list(re.finditer(
        r'^[ \t]*(?:(?:chú thích|footnote|note)[ \t]+)?'
        r'(?:\((\*+\d*)\)|(\*+\d*))[ \t]*[.:]?[ \t]*',
        content, re.I | re.M,
    ))
    for index, note in enumerate(notes):
        if (note[1] or note[2]) == marker:
            stop = notes[index + 1].start() if index + 1 < len(notes) else len(content)
            text = ' '.join(content[note.end():stop].split())
            if text:
                yield text


def matrix_header_recovery_candidate(query, item):
    metadata = item.get('metadata') or {}
    rows = metadata.get('rows') or []
    if (item.get('type') != 'table' or 'matrix_column_headers' in metadata
            or not item.get('bbox') or len(rows) < 2 or len(rows[0]) < 3):
        return False
    headers = metadata.get('column_headers') or rows[0]
    return (not _normalized_label(headers[0]) or all(re.search(r'\d', str(v)) for v in rows[0][1:])) and any(
        row and _matrix_field_matches(row[0], _normalized_label(query)) for row in rows)


def _matrix_entity_pattern(label):
    normalized = _normalized_label(label)
    model = re.fullmatch(r"([a-z]{2,5})\s*([a-z]?\d+)", normalized)
    if model:
        return r"\b" + re.escape(model[1]) + r"\s*" + re.escape(model[2]) + r"\b"
    return r"\b" + re.escape(normalized) + r"\b"


def _matrix_difference(request, cells):
    if len(cells) != 2 or cells[0]['metric'] != cells[1]['metric']:
        return None
    operation, left_subject, right_subject, target_unit, smaller = request
    unit = cells[0]['unit']
    if not unit or _normalized_label(unit) != _normalized_label(cells[1]['unit']):
        return None

    left, right = [], []
    for cell in cells:
        entity = _matrix_entity_pattern(cell['entity'])
        if re.search(entity, left_subject):
            left.append(cell)
        if re.search(entity, right_subject):
            right.append(cell)
    if operation == "interval":
        left, right = cells[:1], cells[1:]
    if len(left) != 1 or len(right) != 1 or left[0] is right[0]:
        return None
    left, right = left[0], right[0]

    # Three trailing digits can be a decimal or a thousands separator.
    # Only a requested interval can use printed ranges as operands.
    number = r'[+-]?\d+(?:[.,]\d{1,2})?'
    if operation == "interval":
        ranges = []
        for cell in (left, right):
            bounds = re.fullmatch(rf'({number})(?:\s*[-–—]\s*({number}))?', cell['value'])
            if not bounds:
                return None
            lower, upper = _parse_decimal(bounds[1]), _parse_decimal(bounds[2] or bounds[1])
            if lower > upper:
                return None
            ranges.append((lower, upper))
        (a, b), (c, d) = ranges
        nearest, farthest = max(a - d, c - b, Decimal(0)), max(abs(a - d), abs(b - c))
        minimum, maximum = (_format_decimal(value).replace('.', ',') for value in (nearest, farthest))
        return (f"Khoảng chênh lệch giữa {left['entity']} ({left['value']} {unit}) và "
                f"{right['entity']} ({right['value']} {unit}) là {minimum}–{maximum} {unit}.")
    if any(not re.fullmatch(number, cell['value']) for cell in cells):
        return None
    a, b = _parse_decimal(left['value']), _parse_decimal(right['value'])
    if operation in {"ratio", "ratio_percent", "relative"}:
        if b <= 0 or a < 0:
            return None
        if operation == "relative":
            value = (a - b) * 100 / b
            if (smaller and value >= 0) or (not smaller and value <= 0):
                return None
            relation = "thấp hơn" if smaller else "cao hơn"
            detail = f"{relation} {right['entity']}"
        else:
            value = a / b * (100 if operation == "ratio_percent" else 1)
        rounded = _format_decimal(abs(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)).replace('.', ',')
        suffix = " lần" if operation == "ratio" else "%"
        if operation != "relative":
            detail = f"bằng {rounded}{suffix} giá trị của {right['entity']}"
        else:
            detail += f" {rounded}{suffix}"
        return (f"{left['entity']} {detail} "
                f"({left['value']} {unit} so với {right['value']} {unit}).")
    high, low = (right, left) if smaller else (left, right)
    delta = abs(a - b)
    if (a > b) == smaller:
        return None
    if delta <= 0:
        return None
    source_unit = _normalized_label(unit)
    requested_unit = {"met": "m"}.get(target_unit, target_unit) or source_unit
    scales = {"km": Decimal(1000), "m": Decimal(1), "cm": Decimal(".01"), "mm": Decimal(".001")}
    if requested_unit != source_unit and (requested_unit not in scales or source_unit not in scales):
        return None
    difference = _format_decimal(delta).replace('.', ',')
    if requested_unit != source_unit:
        converted = delta * scales[source_unit] / scales[requested_unit]
        converted_text = format(converted.normalize(), ",f").translate(str.maketrans(",.", ".,"))
        return (f"{high['entity']} lớn hơn {low['entity']} {converted_text} {requested_unit} "
                f"(chênh lệch {difference} {unit}).")
    return (f"{high['entity']} lớn hơn {low['entity']} {difference} {unit} "
            f"({high['value']} − {low['value']}).")


def _matrix_question(query):
    return re.sub(r'\s+(?:(?:o|tai|theo|trong)\s+)?(?:bang\s+(?:o\s+)?)?(?:trang|page)\s+\d+'
                  r'(?:\s+hoac\s+trang\s+\d+)*$', '', _normalized_label(query))


_MATRIX_PRICE = re.compile(r'\b(?:gia niem yet|gia ban|bao nhieu tien)\b')


def _matrix_difference_parts(normalized):
    subject = re.split(r'\s+va\s+chenh nhau bao nhieu tien\b', normalized, maxsplit=1)[0]
    if re.search(r'\bkhoang chenh lech\b', subject) and re.search(r'\b(?:nho nhat|lon nhat)\b', subject):
        return "interval", "", "", None, False
    ratio = re.search(r'\b(gap|bang) bao nhieu (lan|phan tram)\b', subject)
    if ratio:
        return ("ratio" if ratio[2] == "lan" else "ratio_percent", subject[:ratio.start()],
                subject[ratio.end():], None, False)
    comparison = re.search(r'\b(lon|cao|nhieu|nho|thap|it|xa) hon\b', subject)
    amount = re.search(r'\bbao nhieu(?: (phan tram|\w+))?(?: (?:trong mot|moi) lan sac)?$', subject)
    if comparison and amount and comparison.end() < amount.start():
        return ("relative" if amount[1] == "phan tram" else "subtract", subject[:comparison.start()],
                subject[comparison.end():amount.start()], amount[1], comparison[1] in {"nho", "thap", "it"})
    return None


def matrix_difference_request(query):
    return bool(_matrix_difference_parts(_matrix_question(query.replace("%", " phần trăm "))))


def matrix_missing_requests(query, cells):
    normalized = _normalized_label(query)
    missing = []
    names = {_normalized_label(cell["entity"]) for cell in cells}
    families = {match[1] for name in names if (match := re.fullmatch(r"([a-z]{2,5})\s+[a-z]?\d+", name))}
    for family in sorted(families):
        codes = re.findall(rf"\b{re.escape(family)}\s*([a-z]?\d+)\b", normalized)
        missing.extend(f"{family.upper()} {code}" for code in dict.fromkeys(codes)
                       if f"{family} {code}" not in names)
    if _MATRIX_PRICE.search(normalized) and not any(_MATRIX_PRICE.search(_normalized_label(c["metric"])) for c in cells):
        missing.append("dữ liệu giá")
    return missing


def matrix_lookup(query, evidence):
    """Resolve explicit entity/field intersections, retaining original grid coordinates.

    Return whether a matrix request was recognized, plus a complete answer or None.
    A partial or contradictory matrix must not be serialized as an answer.
    """
    normalized = _matrix_question(query.replace("%", " phần trăm "))
    difference = _matrix_difference_parts(normalized)
    if (locator_query(query) or entity_percentage_request(query)
            or re.search(r'\b(?:footnote|chu thich)\b', normalized)
            or (not difference and re.search(
                r'\b(?:so sanh|so voi|lon hon|nho hon|cao hon|thap hon|chenh lech|tang|giam|difference|compare)\b', normalized))):
        return False, None
    requested_entities = set()
    requested_fields = set()
    candidates = []
    for item in evidence:
        if item.get('type') != 'table' or not _table_matches(query, item):
            continue
        metadata = item.get('metadata') or {}
        rows = metadata.get('rows') or []
        headers = metadata.get('column_headers') or (rows[0] if rows else [])
        if len(rows) < 2 or len(headers) < 3 or any(len(row) != len(headers) for row in rows):
            continue
        external = [_normalized_label(h) for h in headers] != [_normalized_label(h) for h in rows[0]]
        data = list(enumerate(rows))[0 if external else 1:]
        transposed = bool(metadata.get('matrix_column_headers')) or not _normalized_label(headers[0])
        if transposed:
            entities = [(col, h) for col, h in enumerate(headers) if col]
            fields = [(row, cells[0]) for row, cells in data]
        else:
            # Do not intercept the existing year, ownership or experiment selectors.
            # A row-oriented matrix must explicitly identify its entity dimension.
            if _normalized_label(headers[0]) not in {
                    'model', 'model name', 'product', 'product name', 'device', 'device name',
                    'entity', 'ten san pham', 'san pham', 'mau xe', 'ten mau xe',
                    'mau', 'thiet bi', 'ten thiet bi', 'doi tuong'}:
                continue
            entities = [(row, cells[0]) for row, cells in data]
            fields = [(col, h) for col, h in enumerate(headers) if col]
        entities = [(index, str(label)) for index, label in entities
                    if len(_normalized_label(label)) >= 3
                    and not _normalized_label(label).isdigit()
                    and re.search(_matrix_entity_pattern(label), normalized)]
        fields = [(index, str(label)) for index, label in fields if _matrix_field_matches(label, normalized)]
        if not entities or not fields:
            continue
        entity_keys = {_normalized_label(label) for _, label in entities}
        field_keys = {_normalized_label(label) for _, label in fields}
        requested_entities.update(entity_keys)
        requested_fields.update(field_keys)
        if len(entity_keys) != len(entities) or len(field_keys) != len(fields):
            continue
        boxes = metadata.get('cell_bboxes') or []
        cells = []
        complete = True
        for entity_index, entity in entities:
            for field_index, field in fields:
                row, col = (field_index, entity_index) if transposed else (entity_index, field_index)
                value = ' '.join(str(rows[row][col] or '').split())
                bbox = boxes[row][col] if row < len(boxes) and col < len(boxes[row]) else None
                if not value or value in {'-', '–', '—', 'N/A'} or not bbox:
                    complete = False
                    continue
                unit_match = re.search(r'\((km|mm|cm|m|kg|kWh|kW|%|USD|VNĐ)\)', field, re.I)
                unit = unit_match[1] if unit_match else ''
                cells.append({'evidence_id': item['evidence_id'], 'page': item.get('page'),
                              'row_index': row, 'column_index': col, 'header': ' '.join(str(headers[col]).split()),
                              'label': ' '.join(str(rows[row][0]).split()), 'entity': ' '.join(entity.split()),
                              'metric': ' '.join(field.split()), 'value': value, 'unit': unit, 'bbox': bbox,
                              'provenance': item.get('provenance', [])})
        if complete:
            candidates.append((entity_keys, field_keys, item, cells))
    if not requested_entities or not requested_fields:
        return False, None
    complete = [entry for entry in candidates if entry[0] == requested_entities and entry[1] == requested_fields]
    signatures = {tuple(sorted((_normalized_label(c['entity']), _normalized_label(c['metric']), c['value'], c['unit'])
                               for c in entry[3])) for entry in complete}
    if len(signatures) != 1:
        return True, None
    _, _, item, cells = complete[0]
    if difference:
        answer = _matrix_difference(difference, cells)
        return True, (answer, item['evidence_id'], cells) if answer else None
    answers = []
    for entity in dict.fromkeys(cell['entity'] for cell in cells):
        values = []
        for cell in cells:
            if cell['entity'] != entity:
                continue
            unit = cell['unit']
            suffix = f' {unit}' if unit and not cell['value'].casefold().endswith(unit.casefold()) else ''
            values.append(f"{cell['metric']}: {cell['value']}{suffix}")
        answers.append(entity + ': ' + '; '.join(values) + '.')
    return True, (' '.join(answers), item['evidence_id'], cells)


def select_metric_row(query, evidence):
    if locator_query(query) or any(s in query.casefold() for s in ('cao hơn', 'thấp hơn', 'chênh lệch', 'so với', 'tăng', 'giảm', 'so sánh')):
        return None
    wanted = focus_tokens(query)
    hops = _hop_levels(query)
    requests_ms = bool(re.search(r'\b(?:ms|mili\s+giây|milliseconds?)\b', query, re.I))
    table_number = re.search(r'\b(?:bảng|table)\s*(\d+)\b', query.casefold())
    matches = []
    for rank, item in enumerate(evidence):
        if item.get('type') != 'table' or not _table_matches(query, item):
            continue
        caption = str(item.get('caption', ''))
        if table_number and caption and not re.search(r'\b(?:bảng|table)\s*' + table_number[1] + r'\b', caption, re.I):
            continue
        rows = item.get('metadata', {}).get('rows', [])
        if len(rows) < 2:
            continue
        header = rows[0]
        columns = []
        for col, field in enumerate(header[1:], 1):
            field_text = str(field).casefold()
            if 'số câu' in field_text:
                requested = 'số câu' in query.casefold() or 'bao nhiêu câu' in query.casefold()
            else:
                field_tokens = focus_tokens(field_text) - {'tb', 'ms', 'score'}
                requested = bool(field_tokens & wanted) or (requests_ms and 'ms' in tokens(field_text))
            if requested:
                columns.append(col)
        if not columns:
            continue
        selected_rows = []
        for row_index, row in enumerate(rows[1:], 1):
            if len(row) <= max(columns):
                continue
            label = str(row[0])
            if not _row_matches(query, label, item, match_hops=False):
                continue
            row_hops = _hop_levels(label)
            if hops and (len(row_hops) != 1 or row_hops[0] not in hops):
                continue
            label_tokens = focus_tokens(re.sub(r'\s*\([^()]*\)\s*$', '', label))
            if not hops and (not label_tokens or not label_tokens <= wanted):
                continue
            values = [str(row[col] or '').strip() for col in columns]
            if any(not re.fullmatch(r'[-+]?\d[\d.,]*%?', value) for value in values):
                continue
            selected_rows.append((row_hops[0] if row_hops else None, row_index, label, values))
        if hops:
            if len(selected_rows) != len(hops) or {row[0] for row in selected_rows} != set(hops):
                continue
            selected_rows.sort(key=lambda row: hops.index(row[0]))
        if selected_rows:
            matches.append((-rank, item, header, columns, selected_rows if hops else selected_rows[:1]))
    if not matches:
        return None
    _, item, header, columns, selected_rows = max(matches, key=lambda entry: entry[0])
    boxes = item.get('metadata', {}).get('cell_bboxes', [])
    cells = [{'evidence_id': item['evidence_id'], 'page': item.get('page'),
              'row_index': row_index, 'column_index': col, 'header': str(header[col]),
              'label': label, 'value': value,
              'bbox': boxes[row_index][col] if row_index < len(boxes) and col < len(boxes[row_index]) else None}
             for _, row_index, label, values in selected_rows for col, value in zip(columns, values)]
    answer = ' '.join(label + ': ' + '; '.join(f'{header[col]}: {value}' for col, value in zip(columns, values)) + '.'
                      for _, _, label, values in selected_rows)
    return answer, item['evidence_id'], cells


def _parse_decimal(value):
    text = str(value or '').strip().replace('%', '').replace(' ', '')
    if not text:
        return None
    if ',' in text and '.' not in text:
        text = text.replace(',', '.')
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _format_decimal(value):
    normalized = value.normalize()
    if normalized == normalized.to_integral():
        return str(normalized.quantize(Decimal('1')))
    return format(normalized, 'f').rstrip('0').rstrip('.')


def _select_ownership_difference(query, evidence, metric):
    normalized = _normalized_label(query)
    entities = {}
    for item in evidence:
        if not entity_ownership_row_match(query, item):
            continue
        metadata = item['metadata']
        rows = metadata['rows']
        headers = metadata.get('column_headers') or rows[0]
        columns = [index for index, header in enumerate(headers) if metric in _normalized_label(header)]
        name_columns = _ownership_name_columns(headers)
        if len(columns) != 1 or len(name_columns) != 1:
            continue
        col, name_col = columns[0], next(iter(name_columns))
        boxes = metadata.get('cell_bboxes') or []
        for row_index, row in enumerate(rows):
            if len(row) <= max(col, name_col):
                continue
            name = ' '.join(str(row[name_col]).split())
            match = _ownership_name_match(name, normalized)
            if not match:
                continue
            raw = str(row[col]).strip()
            bbox = boxes[row_index][col] if row_index < len(boxes) and col < len(boxes[row_index]) else None
            if not bbox or not re.fullmatch(r'\d{1,3}(?:[.,]\d{1,2})?%?', raw):
                continue
            value = _parse_decimal(raw)
            if not 0 <= value <= 100:
                continue
            cell = {'evidence_id': item['evidence_id'], 'page': item.get('page'),
                    'row_index': row_index, 'column_index': col, 'header': ' '.join(str(headers[col]).split()),
                    'label': name, 'entity': name, 'metric': 'Tỷ lệ biểu quyết' if metric == 'bieu quyet' else 'Tỷ lệ lợi ích',
                    'value': raw, 'unit': 'percent', 'bbox': bbox}
            entities.setdefault(_ownership_name(name), []).append((value, match.span(), item.get('document_id'), cell))
    if len(entities) != 2:
        return None
    groups = list(entities.values())
    if any(len({(entry[0], entry[2]) for entry in group}) != 1 for group in groups):
        return None
    first, second = sorted((group[0] for group in groups), key=lambda entry: entry[1])
    if first[2] != second[2] or first[1][1] > second[1][0]:
        return None
    high, low = sorted((first, second), key=lambda entry: entry[0], reverse=True)
    delta = _format_decimal(high[0] - low[0])
    def display(value):
        return _format_decimal(value).replace('.', ',') + '%'
    answer = f"{first[3]['label']}: {display(first[0])}. {second[3]['label']}: {display(second[0])}. "
    answer += (f"{high[3]['label']} cao hơn {delta.replace('.', ',')} điểm phần trăm."
               if high[0] != low[0] else 'Hai công ty có tỷ lệ bằng nhau, chênh lệch 0 điểm phần trăm.')
    cells = [high[3], low[3]]
    calculation = {'operation': 'subtract', 'unit': 'percentage_point', 'result': delta}
    for side, (value, _, _, cell) in zip(('left', 'right'), (high, low)):
        calculation[side] = {'evidence_id': cell['evidence_id'], 'page': cell['page'],
                             'value': _format_decimal(value)}
    return answer, cells[0]['evidence_id'], cells, calculation


def select_percentage_point_difference(query, evidence):
    ownership_metric = _ownership_comparison_metric(query)
    if ownership_metric:
        return _select_ownership_difference(query, evidence, ownership_metric)
    lowered = query.casefold()
    if not any(phrase in lowered for phrase in ('điểm phần trăm', 'percentage point')):
        return None
    if not any(phrase in lowered for phrase in ('cao hơn', 'thấp hơn', 'chênh lệch', 'difference')):
        return None

    hops = _hop_levels(query)
    if hops and len(hops) != 2:
        return None
    wanted = focus_tokens(query)
    candidates = []
    for rank, item in enumerate(evidence):
        if item.get('type') != 'table' or not _table_matches(query, item):
            continue
        rows = item.get('metadata', {}).get('rows', [])
        if len(rows) < 3:
            continue
        header = [str(cell or '').strip() for cell in rows[0]]
        metric_columns = []
        for col, field in enumerate(header[1:], 1):
            field_tokens = focus_tokens(field) - {'tb', 'score'}
            overlap = len(field_tokens & wanted)
            if overlap:
                metric_columns.append((overlap / max(len(field_tokens), 1), col))
        if not metric_columns:
            continue
        metric_columns.sort(reverse=True)

        for metric_score, col in metric_columns:
            row_matches = []
            for row_index, row in enumerate(rows[1:], 1):
                if len(row) <= col:
                    continue
                label = str(row[0] or '').strip()
                row_hops = _hop_levels(label)
                if hops and (len(row_hops) != 1 or row_hops[0] not in hops):
                    continue
                label_tokens = focus_tokens(label)
                overlap = len(label_tokens & wanted)
                if not hops and (not label_tokens or not overlap):
                    continue
                parsed = _parse_decimal(row[col])
                if parsed is None:
                    continue
                exact = int(label.casefold() in lowered)
                query_position = hops.index(row_hops[0]) if hops else (
                    lowered.find(label.casefold()) if exact else len(lowered) + row_index)
                row_matches.append((exact, overlap / max(len(label_tokens), 1), -query_position,
                                    -row_index, row_index, label, str(row[col]).strip(), parsed))
            if len(row_matches) < 2 or (hops and (len(row_matches) != 2 or row_matches[0][2] == row_matches[1][2])):
                continue
            row_matches.sort(reverse=True)
            chosen = row_matches[:2]
            chosen.sort(key=lambda entry: -entry[2])
            left, right = chosen
            left_value = left[7]
            right_value = right[7]
            delta = left_value - right_value
            if 'thấp hơn' in lowered:
                delta = right_value - left_value
            elif 'cao hơn' not in lowered:
                delta = abs(delta)
            if delta < 0:
                continue

            boxes = item.get('metadata', {}).get('cell_bboxes', [])
            selected_cells = []
            for row_match in (left, right):
                row_index, label, raw_value = row_match[4], row_match[5], row_match[6]
                bbox = (
                    boxes[row_index][col]
                    if row_index < len(boxes) and col < len(boxes[row_index])
                    else None
                )
                selected_cells.append({
                    'evidence_id': item['evidence_id'],
                    'page': item.get('page'),
                    'row_index': row_index,
                    'column_index': col,
                    'header': header[col],
                    'label': label,
                    'value': raw_value,
                    'unit': 'percent',
                    'bbox': bbox,
                })

            left_display = _format_decimal(left_value)
            right_display = _format_decimal(right_value)
            result_display = _format_decimal(delta)
            relation = 'thấp hơn' if 'thấp hơn' in lowered else 'cao hơn' if 'cao hơn' in lowered else 'chênh lệch'
            answer = (
                f'{left_display}% so với {right_display}%, '
                f'{relation} {result_display} điểm phần trăm.'
            )
            calculation = {
                'operation': 'subtract',
                'unit': 'percentage_point',
                'left': {
                    'evidence_id': item['evidence_id'],
                    'page': item.get('page'),
                    'value': left_display,
                },
                'right': {
                    'evidence_id': item['evidence_id'],
                    'page': item.get('page'),
                    'value': right_display,
                },
                'result': result_display,
            }
            score = metric_score + sum(entry[0] + entry[1] for entry in chosen) - 0.01 * rank
            candidates.append((score, answer, item['evidence_id'], selected_cells, calculation))
            break

    if not candidates:
        return None
    _, answer, evidence_id, selected_cells, calculation = max(candidates, key=lambda entry: entry[0])
    return answer, evidence_id, selected_cells, calculation


def select_table_growth(query, evidence):
    lowered = query.casefold()
    if any(phrase in lowered for phrase in ('điểm phần trăm', 'percentage point')):
        return None
    if not any(marker in lowered for marker in ('tăng', 'increase', 'increased', 'growth', 'grew')):
        return None
    years = requested_years(query)
    explicit_comparison = any(
        marker in lowered
        for marker in ('so với', 'compared with', 'compared to', 'versus', ' vs ')
    )
    inferred_baseline = False

    if len(years) == 2 and explicit_comparison:
        selected = select_year_cells(query, evidence)
    elif (
        len(years) == 1
        and any(marker in lowered for marker in ('phần trăm', 'percent', 'percentage', '%'))
    ):
        target_year = years[0]
        baseline_year = str(int(target_year) - 1)
        eligible_evidence = []
        for item in evidence:
            if item.get('type') != 'table' or not _table_matches(query, item):
                continue
            rows = item.get('metadata', {}).get('rows', [])
            if len(rows) < 2:
                continue
            header = [str(cell).strip() for cell in rows[0]]
            if header.count(target_year) != 1 or header.count(baseline_year) != 1:
                continue
            if abs(header.index(target_year) - header.index(baseline_year)) != 1:
                continue
            eligible_evidence.append(item)
        if not eligible_evidence:
            return None
        selected = select_year_cells(f'{query} {baseline_year}', eligible_evidence)
        inferred_baseline = True
    else:
        return None

    if selected is None:
        return None
    _, evidence_id, cells = selected
    cells_by_year = {str(cell.get('header')): cell for cell in cells}

    target_match = re.search(
        r'\b(?:năm\s+)?((?:19|20)\d{2})\s+(?:tăng|increase(?:d)?|grew)\b',
        query,
        flags=re.IGNORECASE,
    )
    baseline_match = re.search(
        r'\b(?:so\s+với|compared\s+(?:with|to)|versus|vs\.?)\s+(?:năm\s+)?((?:19|20)\d{2})\b',
        query,
        flags=re.IGNORECASE,
    )
    target_year = target_match.group(1) if target_match else years[0]
    if inferred_baseline:
        baseline_year = str(int(target_year) - 1)
    else:
        baseline_year = baseline_match.group(1) if baseline_match else next(
            (year for year in years if year != target_year),
            None,
        )
    if baseline_match and not target_match and len(years) == 2:
        target_year = next((year for year in years if year != baseline_year), target_year)
    if not baseline_year or target_year == baseline_year or target_year not in cells_by_year or baseline_year not in cells_by_year:
        return None

    target_cell = cells_by_year[target_year]
    baseline_cell = cells_by_year[baseline_year]
    target_value = _parse_decimal(target_cell.get('value'))
    baseline_value = _parse_decimal(baseline_cell.get('value'))
    if target_value is None or baseline_value is None or baseline_value == 0:
        return None

    delta = target_value - baseline_value
    if delta < 0:
        return None
    relative_growth = (delta / baseline_value * Decimal('100')).quantize(Decimal('0.1'))

    delta_display = _format_decimal(delta)
    growth_display = _format_decimal(relative_growth)
    localized_growth = growth_display.replace('.', ',')
    unit = str(target_cell.get('unit') or baseline_cell.get('unit') or '').strip()
    unit_suffix = f' {unit}' if unit else ''
    answer = f'Tăng {delta_display}{unit_suffix}, tương ứng khoảng {localized_growth}%.'

    operand_left = {
        'evidence_id': evidence_id,
        'page': target_cell.get('page'),
        'value': _format_decimal(target_value),
    }
    operand_right = {
        'evidence_id': evidence_id,
        'page': baseline_cell.get('page'),
        'value': _format_decimal(baseline_value),
    }
    calculations = [
        {
            'operation': 'subtract',
            'unit': unit,
            'left': operand_left,
            'right': operand_right,
            'result': delta_display,
        },
        {
            'operation': 'relative_growth',
            'unit': 'percent',
            'left': dict(operand_left),
            'right': dict(operand_right),
            'result': growth_display,
        },
    ]
    ordered_cells = [target_cell, baseline_cell]
    return answer, evidence_id, ordered_cells, calculations
