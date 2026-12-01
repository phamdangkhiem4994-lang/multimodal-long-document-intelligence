"""Native PDF layout baseline. Coordinates are PDF points, not image pixels."""

import math
import re
import statistics
from .aligned_tables import extract_aligned_tables

import pymupdf


def box(rect):
    return dict(zip(("x0", "y0", "x1", "y1"), rect))


def table_rows_match(pdf_rows, stored_rows):
    """Compare table grids while ignoring PDF line-wrap differences."""
    if len(pdf_rows) != len(stored_rows):
        return False
    return all(
        len(pdf_row) == len(saved_row) and all(
            " ".join(str(a or "").split()) == " ".join(str(b or "").split())
            for a, b in zip(pdf_row, saved_row)
        )
        for pdf_row, saved_row in zip(pdf_rows, stored_rows)
    )


def table_cell_bboxes(table, rows):
    """Return PDF cell rectangles indexed by extracted row and column.

    PyMuPDF ``table.cells`` is column-major; ``table.rows`` is row-major.
    Only attach coordinates if the entire extracted grid matches the stored
    values, so an old index cannot highlight cells from a changed PDF.
    """
    try:
        pdf_rows = table.extract()
        pdf_grid = table.rows
        if (len(pdf_rows) != len(rows) or len(pdf_grid) != len(rows) or
                not rows or any(len(row) != table.col_count for row in rows)):
            return None
        if not table_rows_match(pdf_rows, rows):
            return None
        result = []
        for table_row in pdf_grid:
            if len(table_row.cells) != table.col_count:
                return None
            result.append([box(rect) if rect is not None else None
                           for rect in table_row.cells])
        return result
    except (AttributeError, TypeError, ValueError):
        return None


def extract_native(page):
    blocks = page.get_text("dict")["blocks"]

    sizes = [
        span["size"]
        for block in blocks
        if block["type"] == 0
        for line in block["lines"]
        for span in line["spans"]
        for _ in span["text"]
    ]

    body_size = statistics.median(sizes) if sizes else 11
    elements = []

    for block in blocks:
        if block["type"] == 1:
            x0, y0, x1, y1 = block["bbox"]
            # MuPDF may report an empty/inverted rectangle for a clipped-out
            # image. It has no visible region to cite or render.
            if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
                continue
            elements.append({
                "type": "figure",
                "content": "",
                "bbox": box(block["bbox"]),
                "provenance": ["pdf_native:image_region"],
            })
            continue

        text = "\n".join(
            "".join(span["text"] for span in line["spans"])
            for line in block["lines"]
        ).strip()

        if not text:
            continue

        maximum = max(
            span["size"]
            for line in block["lines"]
            for span in line["spans"]
        )

        kind = "text"
        if re.match(r"^(?:table|figure|fig\.|chart|plot|bảng|hình|biểu\s+đồ)\s*\d", text, re.I):
            kind = "caption"

        elif maximum >= body_size * 1.3 and len(text) < 200:
            kind = "heading"

        elements.append({
            "type": kind,
            "content": text,
            "bbox": box(block["bbox"]),
            "provenance": [
                "pdf_native:block",
                "layout:font_heuristic",
            ],
        })

    return elements


def extract_vector_formulas(page):
    """Locate equation drawings omitted from a PDF's searchable text layer.

    Numbered equation labels and at least two vector marks are required. The
    text is *only* an anchor, never a transcription of the missing equation.
    Coordinates remain in the source PDF coordinate system.
    """
    words = page.get_text("words")
    labels = []
    numbers = []
    for x0, y0, x1, y1, word, *_ in words:
        word = str(word).strip()
        rect = (float(x0), float(y0), float(x1), float(y1))
        if re.fullmatch(r"\(\d{1,3}\)", word):
            numbers.append((word, rect))
        elif re.fullmatch(r"[\w][\w.\-]{0,35}:", word, re.UNICODE):
            labels.append((word, rect))
    if not labels or not numbers:
        return []

    matches = []
    for number, num_box in numbers:
        nearby = []
        for label, label_box in labels:
            line_height = max(label_box[3] - label_box[1], num_box[3] - num_box[1])
            vertical_gap = abs((label_box[1] + label_box[3]) / 2 -
                               (num_box[1] + num_box[3]) / 2)
            label_center = (label_box[1] + label_box[3]) / 2
            number_center = (num_box[1] + num_box[3]) / 2
            if (num_box[0] > label_box[2] + 40
                    and label_center <= number_center + line_height * 0.35
                    and vertical_gap <= line_height * 2.5):
                nearby.append((vertical_gap, -label_box[2], label, label_box))
        if nearby:
            _, _, label, label_box = min(nearby)
            matches.append((label, label_box, number, num_box))
    if not matches:
        return []

    drawings = page.get_drawings()
    result = []
    for label, label_box, number, num_box in matches:
        height = max(label_box[3] - label_box[1], num_box[3] - num_box[1])
        band = (
            label_box[2] + 2, min(label_box[1], num_box[1]) - height * 2.5,
            num_box[0] - 2, max(label_box[3], num_box[3]) + height * 2.5,
        )
        vector_rects = []
        for path in drawings:
            rect = path.get("rect")
            if rect is None:
                continue
            if (rect.x1 <= band[0] or rect.x0 >= band[2]
                    or rect.y1 < band[1] or rect.y0 > band[3]):
                continue
            if rect.width >= (band[2] - band[0]) * 0.9:
                continue
            vector_rects.append(rect)
        # Many native scientific PDFs render equation glyphs as text outlines
        # that are omitted from get_text(). Only the fraction rule appears in
        # get_drawings(), so a single short horizontal rule is sufficient when
        # it lies between a nearby label and equation number.
        horizontal_span = num_box[0] - label_box[2]
        fraction_bars = [
            rect for rect in vector_rects
            if max(12.0, height) <= rect.width <= horizontal_span * 0.7
            and rect.height <= max(2.5, height * 0.25)
            and rect.x0 > label_box[2] + horizontal_span * 0.08
            and rect.x1 < num_box[0] - 8
            and label_box[1] - height <= rect.y0 <= num_box[3] + height
        ]
        if len(vector_rects) < 2 and not fraction_bars:
            continue
        if fraction_bars:
            # Match the fraction rule to the equation number, not every rule
            # inside the broad label-to-number search band. Consecutive
            # equations can be less than one formula height apart.
            number_center = (num_box[1] + num_box[3]) / 2
            closest_bar = min(
                fraction_bars,
                key=lambda rect: abs((rect.y0 + rect.y1) / 2 - number_center),
            )
            bar_center = (closest_bar.y0 + closest_bar.y1) / 2
            local_rects = [
                rect for rect in vector_rects
                if abs((rect.y0 + rect.y1) / 2 - bar_center) <= height * 2.0
            ]
            # The label often sits above the equation baseline. Center the
            # math crop on the selected bar, leaving room for both numerator
            # and denominator when native math glyphs have no text boxes.
            y0 = min(label_box[1] + height * 0.4,
                     bar_center - height * 1.7,
                     *(rect.y0 - 2 for rect in local_rects))
            y1 = max(num_box[3] + 2, bar_center + height * 0.9,
                     *(rect.y1 + 2 for rect in local_rects))

            # Adjacent labels/body paragraphs start below the equation. Their
            # text-layer boxes give a real crop boundary even when the math
            # glyphs themselves are only vector drawings.
            following = [
                float(word[1]) for word in words
                if float(word[1]) > num_box[3]
                and float(word[1]) < y1 + height * 2
                and float(word[0]) < label_box[2] + 40
            ]
            if following:
                y1 = min(y1, min(following) - 0.5)
        else:
            y0 = min(label_box[1], num_box[1], *(r.y0 for r in vector_rects)) - height * 0.7
            y1 = max(label_box[3], num_box[3], *(r.y1 for r in vector_rects)) + height * 1.1
        y0 = max(0.0, y0)
        y1 = min(float(page.rect.height), y1)
        transcription = None
        if fraction_bars:
            from .math_glyphs import transcribe_embedded_fraction
            transcription = transcribe_embedded_fraction(
                page, label_box, num_box, closest_bar,
            )
        result.append({
            "type": "formula",
            "content": f"{label} {number}" + (f"\n{transcription}" if transcription else ""),
            "bbox": {"x0": max(0.0, label_box[0] - 4), "y0": y0,
                     "x1": min(float(page.rect.width), num_box[2] + 4), "y1": y1},
            "metadata": {"equation_number": number.strip("()"),
                         "transcription_status": "native_math_glyphs" if transcription else "visual_only",
                         **({"transcription": transcription} if transcription else {})},
            "provenance": ["pdf_native:equation_label", "visual:vector_formula_region",
                           *(["pdf_native:embedded_math_glyphs"] if transcription else [])],
        })
    return result


def _native_table_unit(page, bbox):
    """Read an explicit unit declaration immediately above a native table."""
    lines = ((line['bbox'], ''.join(span['text'] for span in line['spans']))
             for block in page.get_text('dict').get('blocks', [])
             for line in block.get('lines', []))
    return declared_table_unit(bbox, lines)


def declared_table_unit(bbox, lines):
    """Resolve a nearby, unambiguous unit from text with PDF coordinates."""
    x0, y0, x1, _ = bbox
    preceding = []
    for (left, top, right, bottom), content in lines:
        if bottom <= y0 and y0 - bottom <= 80 and left < x1 and right > x0:
            if content.strip():
                preceding.append((bottom, content.strip()))
    if not preceding:
        return ''
    # A nearby note about original currencies conflicts with a single table-wide unit.
    if any(re.search(r'\btheo\s+nguyên\s+tệ\b', content, re.I)
           for _, content in preceding):
        return ''
    nearest = max(preceding, key=lambda entry: entry[0])[0]
    # Some financial PDFs place column labels outside the detected table bbox.
    # Skip only a compact band consisting entirely of recognized header labels.
    header_labels = re.compile(
        r'(?:mã số|tài sản|chức danh|thuyết minh|năm nay|năm trước|'
        r'số cuối năm|số đầu năm)', re.I
    )
    nearest_band = [content for bottom, content in preceding if nearest - bottom <= 2]
    if y0 - nearest <= 12 and all(
        header_labels.fullmatch(line.strip())
        for content in nearest_band for line in content.splitlines() if line.strip()
    ):
        preceding = [(bottom, content) for bottom, content in preceding if nearest - bottom > 2]
        if not preceding:
            return ''
        next_nearest = max(bottom for bottom, _ in preceding)
        if nearest - next_nearest > 25:
            return ''
        nearest = next_nearest
    units = set()
    for bottom, content in preceding:
        if nearest - bottom > 2:
            continue
        match = re.fullmatch(r'(?:đơn\s+vị(?:\s+tính)?|unit)\s*:\s*([^\r\n]+)', content, re.I)
        if not match:
            return ''
        units.add(match[1].strip())
    return next(iter(units)) if len(units) == 1 else ''


def normalize_table_rows(rows):
    """Remove wholly empty columns, preserving gaps in populated columns."""
    if not rows:
        return []

    normalized = [
        [str(cell) if cell is not None else "" for cell in row]
        for row in rows
    ]

    column_count = max(len(row) for row in normalized)

    for row in normalized:
        row.extend([""] * (column_count - len(row)))

    populated_columns = [
        index
        for index in range(column_count)
        if any(row[index].strip() for row in normalized)
    ]

    if not populated_columns:
        return normalized

    return [
        [row[index] for index in populated_columns]
        for row in normalized
    ]


def _extract_table_rows_by_cell(page, table, page_words=None):
    """Use detected table geometry but read native text directly in each cell.

    `table.extract()` sometimes breaks words in Vietnamese / English PDFs,
    even though `page.get_text(..., clip=cell)` reads them correctly.
    """
    table_rows = getattr(table, "rows", None)
    if table_rows is None:
        # Keep compatibility with table-like objects exposing only extract().
        return table.extract()

    rows = []
    for row in table_rows:
        cells = getattr(row, "cells", None)
        if cells is None:
            return table.extract()

        values = []
        for cell in cells:
            if cell is None:
                # Merged/absent cells have no independent text box.
                values.append("")
                continue
            if page_words is not None:
                x0, y0, x1, y1 = cell
                hits = [word for word in page_words
                        if word[0] < x1 and word[2] > x0
                        and word[1] < y1 and word[3] > y0]
                if not hits:
                    values.append("")
                    continue
                if len(hits) == 1:
                    word = hits[0]
                    if x0 <= word[0] and word[2] <= x1 and y0 <= word[1] and word[3] <= y1:
                        values.append(word[4].strip())
                        continue
            text = page.get_text(
                "text", clip=pymupdf.Rect(cell), sort=True
            )
            values.append(text.strip())
        rows.append(values)

    return rows


def _matrix_column_headers(table, rows, headers, page_words):
    """Recover a detached, centered header line immediately above a native grid."""
    if not rows or len(rows[0]) < 3 or len(headers) != len(rows[0]):
        return None
    if not str(headers[0] or '').strip() and all(str(h or '').strip() for h in headers[1:]):
        return headers
    if not page_words or not all(re.search(r'\d', str(v)) for v in rows[0][1:]):
        return None
    first_cells = table.rows[0].cells
    if len(first_cells) != len(headers) or any(cell is None for cell in first_cells):
        return None
    top = table.bbox[1]
    words = [w for w in page_words if top - 25 <= w[1] and w[3] <= top + .5
             and table.bbox[0] <= w[0] and w[2] <= table.bbox[2]]
    for baseline in sorted({w[3] for w in words}, reverse=True):
        line = [w for w in words if abs(w[3] - baseline) <= 2]
        groups = [[w for w in line if cell[0] <= w[0] and w[2] <= cell[2]]
                  for cell in first_cells]
        if groups[0] or any(not group for group in groups[1:]):
            continue
        if sum(map(len, groups)) != len(line):
            continue
        labels = ['']
        for cell, group in zip(first_cells[1:], groups[1:]):
            group.sort(key=lambda w: w[0])
            label = ' '.join(w[4] for w in group)
            center = (group[0][0] + group[-1][2]) / 2
            if (len(group) > 4 or len(label) > 35 or not re.search(r'[^\W\d_]', label)
                    or abs(center - (cell[0] + cell[2]) / 2) > (cell[2] - cell[0]) * .18):
                break
            labels.append(label)
        if len(labels) == len(headers) and len(set(labels[1:])) == len(labels) - 1:
            return labels
    return None


def extract_tables(page):
    elements = []

    tables = page.find_tables().tables
    # Reuse native words for empty and single-word cells. Keep the clipped
    # extraction for multi-word or boundary-crossing cells so text order and
    # partial-word handling stay unchanged.
    page_words = None
    if tables and isinstance(page, pymupdf.Page) and page.rotation == 0:
        page_words = page.get_text("words", flags=pymupdf.TEXTFLAGS_TEXT)
        if any(w[0] >= w[2] or w[1] >= w[3] for w in page_words):
            page_words = None
    for table in tables:
        raw_rows = _extract_table_rows_by_cell(page, table, page_words)
        rows = normalize_table_rows(raw_rows)
        columns = [i for i in range(max(map(len, raw_rows), default=0))
                   if any(i < len(row) and str(row[i] or "").strip() for row in raw_rows)]
        if not columns and rows:
            columns = list(range(len(rows[0])))
        headers = list(getattr(getattr(table, "header", None), "names", []) or [])
        matrix_headers = _matrix_column_headers(table, raw_rows, headers, page_words)
        if matrix_headers:
            headers = matrix_headers
        grid = getattr(table, "rows", None)
        cells = None
        if grid is not None and len(grid) == len(rows) and all(
                all(i < len(row.cells) for i in columns) for row in grid):
            cells = [[box(row.cells[i]) if row.cells[i] is not None else None
                      for i in columns] for row in grid]
        elements.append({"type": "table", "bbox": box(table.bbox),
                         "content": "\n".join(" | ".join(row) for row in rows),
                         "metadata": {"rows": rows,
                                      "column_headers": [headers[i] for i in columns] if all(i < len(headers) for i in columns) else [],
                                      "matrix_column_headers": bool(matrix_headers),
                                      "cell_bboxes": cells,
                                      "unit": _native_table_unit(page, table.bbox),
                                      "format": "row_serialization"},
                         "provenance": ["pdf_native:table"]})
    for aligned in extract_aligned_tables(page):
        if not any(aligned['content'] == item['content'] for item in elements):
            elements.append(aligned)
    return elements
