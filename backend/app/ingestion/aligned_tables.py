"""Conservative reconstruction of aligned, borderless numeric tables."""
import re


def _box(words):
    return dict(zip(('x0', 'y0', 'x1', 'y1'), (
        min(w[0] for w in words), min(w[1] for w in words),
        max(w[2] for w in words), max(w[3] for w in words))))


def extract_aligned_tables(page):
    words = sorted(page.get_text('words'), key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines = []
    for word in words:
        center = (word[1] + word[3]) / 2
        if not lines or abs(center - lines[-1][0]) > 3:
            lines.append((center, [word]))
        else:
            lines[-1][1].append(word)
    tables = []
    for index, (center, line) in enumerate(lines):
        line = sorted(line, key=lambda w: w[0])
        columns = [(w[4], w) for w in line if re.fullmatch(r'(?:19|20)\d{2}', w[4])]
        year_header = len(columns) >= 2
        if len(columns) < 2:
            columns = []
            for i, word in enumerate(line):
                name = word[4].casefold()
                if name in {'precision', 'recall', 'f1-score', 'f1'}:
                    if i + 1 < len(line) and line[i + 1][4] == '(%)':
                        b = _box([word, line[i + 1]])
                        columns.append((word[4] + ' (%)', (b['x0'], b['y0'], b['x1'], b['y1'], word[4])))
                    else:
                        columns.append((word[4], word))
                elif name == 'số' and i + 1 < len(line) and line[i + 1][4].casefold() == 'câu':
                    phrase = [word, line[i + 1]]
                    b = _box(phrase)
                    columns.append(('Số câu', (b['x0'], b['y0'], b['x1'], b['y1'], 'Số câu')))
                elif ((name == 'thời' and i + 1 < len(line) and line[i + 1][4].casefold() == 'gian')
                      or name == 'time'):
                    phrase = line[i:]
                    b = _box(phrase)
                    columns.append((' '.join(w[4] for w in phrase),
                                    (b['x0'], b['y0'], b['x1'], b['y1'], 'time')))
            if len(columns) < 2:
                continue
        columns.sort(key=lambda pair: pair[1][0])
        centers = [(w[0] + w[2]) / 2 for _, w in columns]
        spacing = min(b - a for a, b in zip(centers, centers[1:]))
        if spacing < 25:
            continue
        label_words = [w for w in line if w[2] < columns[0][1][0] and w[4] not in {'STT', '+/-'}]
        known = [w for w in label_words if w[4].casefold() in {'indicator', 'metric', 'chỉ', 'chỉtiêu'}]
        label_left = known[-1][0] if known else (label_words[0][0] if label_words else min(w[0] for w in words))
        label_words = [w for w in label_words if w[0] >= label_left]
        header_aux = set()
        unit_words = [[] for _ in columns]
        if not year_header and not label_words:
            for offset, (aux_y, aux_words) in enumerate(lines[index + 1:index + 4], start=1):
                if aux_y - center > 18:
                    break
                ordered = sorted(aux_words, key=lambda w: w[0])
                left = [w for w in ordered if w[2] < columns[0][1][0]
                        and any(re.search(r'[^\W\d_]', ch, re.UNICODE) for ch in w[4])]
                if left:
                    label_words = left
                    label_left = left[0][0]
                    header_aux.add(index + offset)
                    break
        if not year_header:
            for offset, (aux_y, aux_words) in enumerate(lines[index + 1:index + 4], start=1):
                if aux_y - center > 18:
                    break
                matched = False
                for word in aux_words:
                    token = word[4]
                    if not re.fullmatch(r'\((?:%|[A-Za-z]{1,6})\)', token):
                        continue
                    word_center = (word[0] + word[2]) / 2
                    nearest = min(range(len(centers)), key=lambda i: abs(centers[i] - word_center))
                    if abs(centers[nearest] - word_center) <= min(spacing * .45, 45):
                        unit_words[nearest].append(word)
                        matched = True
                if matched:
                    header_aux.add(index + offset)
        column_names = []
        column_boxes = []
        for position, (name, word) in enumerate(columns):
            extra = unit_words[position]
            if extra and not re.search(r'\([^)]*\)', name):
                name = name + ' ' + ' '.join(w[4] for w in sorted(extra, key=lambda w: w[0]))
            column_names.append(name)
            column_boxes.append(_box([word] + extra))
        label = ' '.join(w[4] for w in sorted(label_words, key=lambda w: w[0])) or 'Chỉ tiêu'
        rows = [[label, *column_names]]
        boxes = [[_box(label_words) if label_words else None, *column_boxes]]
        last_y = center
        table_words = list(label_words) + [w for _, w in columns]
        for extra in unit_words:
            table_words.extend(extra)

        if year_header:
            for row_y, row_words in lines[index + 1:]:
                if row_y - last_y > 45:
                    break
                row_terms = {w[4].casefold() for w in row_words}
                repeated_label = ' '.join(w[4] for w in sorted(row_words, key=lambda w: w[0])
                    if w[0] >= label_left - 2 and w[2] < columns[0][1][0]).casefold()
                if (repeated_label == label.casefold()
                    and all(name in {w[4] for w in row_words} for name, _ in columns)):
                    break
                if (sum(bool(re.fullmatch(r'(?:19|20)\d{2}', w[4])) for w in row_words) >= 2
                    and row_terms & {'indicator', 'metric', 'chỉ', 'chỉtiêu'}):
                    break
                if len(row_terms & {'precision', 'recall', 'f1-score', 'f1'}) >= 2:
                    break
                numeric = [w for w in row_words if re.fullmatch(r'[-+]?\d[\d.,]*', w[4])]
                cells = []
                cell_boxes = []
                selected = []
                for col_x in centers:
                    nearby = [w for w in numeric if abs((w[0] + w[2]) / 2 - col_x) <= min(spacing * .35, 35)]
                    if len(nearby) != 1:
                        break
                    selected.append(nearby[0])
                    cells.append(nearby[0][4])
                    cell_boxes.append(_box(nearby))
                if len(cells) != len(columns):
                    continue
                row_label = sorted([w for w in row_words
                    if w[0] >= label_left - 2 and w[2] < min(w[0] for w in selected) - 3], key=lambda w: w[0])
                if not row_label or not any(re.search(r'[^\W\d_]', w[4]) for w in row_label):
                    continue
                rows.append([' '.join(w[4] for w in row_label), *cells])
                boxes.append([_box(row_label), *cell_boxes])
                table_words.extend(row_label + selected)
                last_y = row_y
            if len(rows) < 3:
                continue
            units = []
            for unit_y, unit_line in lines[max(0, index - 10):index]:
                text = ' '.join(w[4] for w in sorted(unit_line, key=lambda w: w[0]))
                match = re.search(r'(?:đơn\s+vị|unit)\s*:\s*(.+)', text, re.I)
                if match and center - unit_y < 80:
                    units.append(match[1].strip())
            tables.append({'type': 'table', 'bbox': _box(table_words),
                'content': '\n'.join(' | '.join(row) for row in rows),
                'metadata': {'rows': rows, 'cell_bboxes': boxes,
                             'unit': units[-1] if units else '', 'format': 'aligned_numeric_rows'},
                'provenance': ['pdf_native:aligned_table']})
            continue

        boundaries = [(centers[i] + centers[i + 1]) / 2 for i in range(len(centers) - 1)]

        def split_words(row_words):
            ordered = sorted(row_words, key=lambda w: w[0])
            row_label = [w for w in ordered if w[2] < columns[0][1][0]]
            cells = [[] for _ in columns]
            for word in ordered:
                word_center = (word[0] + word[2]) / 2
                if word_center < columns[0][1][0]:
                    continue
                cell_index = 0
                while cell_index < len(boundaries) and word_center >= boundaries[cell_index]:
                    cell_index += 1
                cells[cell_index].append(word)
            return row_label, cells

        def numeric_columns(row_words):
            found = set()
            for word in row_words:
                if not re.fullmatch(r'[-+]?\d[\d.,]*', word[4]):
                    continue
                word_center = (word[0] + word[2]) / 2
                nearest = min(range(len(centers)), key=lambda i: abs(centers[i] - word_center))
                if abs(centers[nearest] - word_center) <= min(spacing * .35, 35):
                    found.add(nearest)
            return found

        pending_words = []
        draft = None

        def finalize_draft():
            nonlocal draft, last_y
            if not draft:
                return
            row_label, cell_words = split_words(draft['words'])
            if (row_label and any(re.search(r'[^\W\d_]', w[4], re.UNICODE) for w in row_label)
                    and all(cell_words)):
                row = [' '.join(w[4] for w in sorted(row_label, key=lambda w: (w[1], w[0])))]
                cell_boxes = [_box(row_label)]
                for cell in cell_words:
                    ordered = sorted(cell, key=lambda w: (w[1], w[0]))
                    row.append(' '.join(w[4] for w in ordered))
                    cell_boxes.append(_box(cell))
                rows.append(row)
                boxes.append(cell_boxes)
                table_words.extend(draft['words'])
                last_y = draft['anchor_y']
            draft = None

        for absolute_index, (row_y, row_words) in enumerate(lines[index + 1:], start=index + 1):
            if absolute_index in header_aux:
                continue
            if row_y - last_y > 45:
                finalize_draft()
                break
            row_terms = {w[4].casefold() for w in row_words}
            repeated_label = ' '.join(w[4] for w in sorted(row_words, key=lambda w: w[0])
                if w[0] >= label_left - 2 and w[2] < columns[0][1][0]).casefold()
            if (repeated_label == label.casefold()
                and all(name in {w[4] for w in row_words} for name, _ in columns)):
                finalize_draft()
                break
            if (sum(bool(re.fullmatch(r'(?:19|20)\d{2}', w[4])) for w in row_words) >= 2
                and row_terms & {'indicator', 'metric', 'chỉ', 'chỉtiêu'}):
                finalize_draft()
                break
            if len(row_terms & {'precision', 'recall', 'f1-score', 'f1'}) >= 2:
                finalize_draft()
                break
            numeric = numeric_columns(row_words)
            needed = max(2, len(columns) - 1)
            if len(numeric) >= needed:
                finalize_draft()
                draft = {'anchor_y': row_y, 'words': pending_words + list(row_words)}
                pending_words = []
                last_y = row_y
                continue
            if draft and row_y - draft['anchor_y'] <= 9:
                draft['words'].extend(row_words)
                continue
            if draft:
                finalize_draft()
            candidate_label, candidate_cells = split_words(row_words)
            has_text = any(re.search(r'[^\W\d_]', w[4], re.UNICODE) for w in row_words)
            if has_text and (candidate_label or any(candidate_cells)):
                if pending_words and row_y - max((w[1] + w[3]) / 2 for w in pending_words) > 12:
                    pending_words = []
                pending_words.extend(row_words)
        else:
            finalize_draft()
        if len(rows) < 3:
            continue
        units = []
        for unit_y, unit_line in lines[max(0, index - 10):index]:
            text = ' '.join(w[4] for w in sorted(unit_line, key=lambda w: w[0]))
            match = re.search(r'(?:đơn\s+vị|unit)\s*:\s*(.+)', text, re.I)
            if match and center - unit_y < 80:
                units.append(match[1].strip())
        tables.append({'type': 'table', 'bbox': _box(table_words),
            'content': '\n'.join(' | '.join(row) for row in rows),
            'metadata': {'rows': rows, 'cell_bboxes': boxes,
                         'unit': units[-1] if units else '', 'format': 'aligned_numeric_rows'},
            'provenance': ['pdf_native:aligned_table']})
    return tables
