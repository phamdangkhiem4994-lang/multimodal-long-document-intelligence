"""Native PDF layout baseline. Coordinates are PDF points, not image pixels."""
import re
import statistics
from .aligned_tables import extract_aligned_tables


def box(rect):
    return dict(zip(("x0", "y0", "x1", "y1"), rect))


def extract_native(page):
    blocks = page.get_text("dict")["blocks"]
    sizes = [span["size"] for block in blocks if block["type"] == 0
             for line in block["lines"] for span in line["spans"]
             for _ in span["text"]]
    body_size = statistics.median(sizes) if sizes else 11
    elements = []
    for block in blocks:
        if block["type"] == 1:
            elements.append({"type": "figure", "content": "", "bbox": box(block["bbox"]),
                             "provenance": ["pdf_native:image_region"]})
            continue
        text = "\n".join("".join(s["text"] for s in line["spans"])
                         for line in block["lines"]).strip()
        if not text:
            continue
        maximum = max(s["size"] for line in block["lines"] for s in line["spans"])
        kind = "text"
        if re.match(r"^(?:table|figure|fig\.|chart|plot|bảng|hình|biểu\s+đồ)\s*\d", text, re.I):
            kind = "caption"
        elif maximum >= body_size * 1.3 and len(text) < 200:
            kind = "heading"
        elements.append({"type": kind, "content": text, "bbox": box(block["bbox"]),
                         "provenance": ["pdf_native:block", "layout:font_heuristic"]})
    return elements


def extract_tables(page):
    elements = []
    for table in page.find_tables().tables:
        rows = [[str(cell or "") for cell in row] for row in table.extract()]
        elements.append({"type": "table", "bbox": box(table.bbox),
                         "content": "\n".join(" | ".join(row) for row in rows),
                         "metadata": {"rows": rows, "format": "row_serialization"},
                         "provenance": ["pdf_native:table"]})
    for aligned in extract_aligned_tables(page):
        if not any(aligned['content'] == item['content'] for item in elements):
            elements.append(aligned)
    return elements
