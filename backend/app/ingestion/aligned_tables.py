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
                elif name == 'thời' and i + 1 < len(line) and line[i + 1][4].casefold() == 'gian':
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
        label = ' '.join(w[4] for w in label_words) or 'Chỉ tiêu'
        rows = [[label, *[name for name, _ in columns]]]
        boxes = [[_box(label_words) if label_words else None, *[_box([w]) for _, w in columns]]]
        last_y = center
        table_words = list(label_words) + [w for _, w in columns]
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
                # Side navigation and wrapped row labels can lie between rows.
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
    return tables
