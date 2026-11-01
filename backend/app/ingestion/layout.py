"""Native PDF layout baseline. Coordinates are PDF points, not image pixels."""

import re
import statistics

import pymupdf


def box(rect):
    return dict(zip(("x0", "y0", "x1", "y1"), rect))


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

        if re.match(
            r"^(?:table|figure|fig\.|bảng|hình)\s*\d",
            text,
            re.I,
        ):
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


def _extract_table_rows_by_cell(page, table):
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
            text = page.get_text(
                "text", clip=pymupdf.Rect(cell), sort=True
            )
            values.append(text.strip())
        rows.append(values)

    return rows


def extract_tables(page):
    elements = []

    for table in page.find_tables().tables:
        raw_rows = _extract_table_rows_by_cell(page, table)
        rows = normalize_table_rows(raw_rows)

        elements.append({
            "type": "table",
            "bbox": box(table.bbox),
            "content": "\n".join(
                " | ".join(row)
                for row in rows
            ),
            "metadata": {
                "rows": rows,
                "format": "row_serialization",
            },
            "provenance": ["pdf_native:table"],
        })

    return elements
