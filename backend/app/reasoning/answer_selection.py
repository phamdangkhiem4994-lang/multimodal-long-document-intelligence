"""Question-aware selection heuristics; never synthesize missing table cells."""
import re
import unicodedata
from decimal import Decimal, InvalidOperation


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


def selection_bonus(query, item, *, retrieval=False):
    if locator_query(query):
        return 0.0
    kind = item.get('type', '').lower()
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


def _table_matches(query, item):
    if not _scope_matches(query, item):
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


def _row_matches(query, label, item):
    hop = re.search(r'\b(\d+)\s*[-‑–‐]\s*hop\b', query.casefold())
    row_hop = re.search(r'\b(\d+)\s*[-‑–‐]\s*hop\b', label.casefold())
    if hop and (not row_hop or hop[1] != row_hop[1]):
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


def select_metric_row(query, evidence):
    if locator_query(query) or any(s in query.casefold() for s in ('cao hơn', 'so với', 'tăng', 'giảm', 'so sánh')):
        return None
    wanted = focus_tokens(query)
    hop = re.search(r'\b(\d+)\s*[-‑–‐]\s*hop\b', query.casefold())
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
                requested = bool(field_tokens & wanted)
            if requested:
                columns.append(col)
        if not columns:
            continue
        for row_index, row in enumerate(rows[1:], 1):
            if len(row) <= max(columns):
                continue
            label = str(row[0])
            if not _row_matches(query, label, item):
                continue
            row_hop = re.search(r'\b(\d+)\s*[-‑–‐]\s*hop\b', label.casefold())
            if hop:
                if not row_hop or hop[1] != row_hop[1]:
                    continue
            elif not focus_tokens(label) or not focus_tokens(label) <= wanted:
                continue
            values = [str(row[col] or '').strip() for col in columns]
            if any(not re.fullmatch(r'[-+]?\d[\d.,]*%?', value) for value in values):
                continue
            matches.append((-rank, item, row_index, label, header, columns, values))
    if not matches:
        return None
    _, item, row_index, label, header, columns, values = max(matches, key=lambda entry: entry[0])
    boxes = item.get('metadata', {}).get('cell_bboxes', [])
    cells = [{'evidence_id': item['evidence_id'], 'page': item.get('page'),
              'row_index': row_index, 'column_index': col, 'header': str(header[col]),
              'label': label, 'value': value,
              'bbox': boxes[row_index][col] if row_index < len(boxes) and col < len(boxes[row_index]) else None}
             for col, value in zip(columns, values)]
    answer = label + ': ' + '; '.join(f'{header[col]}: {value}' for col, value in zip(columns, values)) + '.'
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


def select_percentage_point_difference(query, evidence):
    lowered = query.casefold()
    if not any(phrase in lowered for phrase in ('điểm phần trăm', 'percentage point')):
        return None
    if not any(phrase in lowered for phrase in ('cao hơn', 'thấp hơn', 'chênh lệch', 'difference')):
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
                label_tokens = focus_tokens(label)
                overlap = len(label_tokens & wanted)
                if not label_tokens or not overlap:
                    continue
                parsed = _parse_decimal(row[col])
                if parsed is None:
                    continue
                exact = int(label.casefold() in lowered)
                query_position = lowered.find(label.casefold()) if exact else len(lowered) + row_index
                row_matches.append((exact, overlap / len(label_tokens), -query_position,
                                    -row_index, row_index, label, str(row[col]).strip(), parsed))
            if len(row_matches) < 2:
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
            relation = 'cao hơn' if 'thấp hơn' not in lowered else 'thấp hơn'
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
    if not baseline_year or target_year not in cells_by_year or baseline_year not in cells_by_year:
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
