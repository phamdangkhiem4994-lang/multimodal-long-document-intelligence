"""Lightweight post-OCR layout heuristics for scanned PDF pages.

This is a baseline, not a trained table / figure / layout detection model.
Coordinates remain in PDF points, with top-left origin.
"""
from __future__ import annotations

import re
from statistics import median

_CAPTION = re.compile(r"^(?:table|figure|fig\.|bảng|hình)\s*\d+(?:[.\-]\d+)*\b", re.I)
_NUMBERED_HEADING = re.compile(r"^(?:(?:chương|chapter)\s+\d+|\d+(?:\.\d+){0,3}\.)\s+\S", re.I)


def _reading_order(elements: list[dict], page_width: float) -> list[dict]:
    """Order clear two-column text pages; otherwise use top-to-bottom order.

    Only apply column ordering when most boxes are wholly in one half and
    both halves have enough evidence. Avoid moving wide title/table regions.
    """
    if len(elements) < 4 or page_width <= 0:
        return sorted(elements, key=lambda e: (e["bbox"]["y0"], e["bbox"]["x0"]))
    mid = page_width / 2
    margin = page_width * 0.03
    left = [e for e in elements if e["bbox"]["x1"] < mid - margin]
    right = [e for e in elements if e["bbox"]["x0"] > mid + margin]
    if len(left) < 2 or len(right) < 2 or len(left) + len(right) < len(elements) * 0.8:
        return sorted(elements, key=lambda e: (e["bbox"]["y0"], e["bbox"]["x0"]))
    spanning = [e for e in elements if e not in left and e not in right]
    # Apply column ordering only when no region crosses the column gutter.
    # A spanning title, table, or illustration requires more advanced zoning.
    if spanning:
        return sorted(elements, key=lambda e: (e["bbox"]["y0"], e["bbox"]["x0"]))
    return sorted(left, key=lambda e: (e["bbox"]["y0"], e["bbox"]["x0"])) + sorted(
        right, key=lambda e: (e["bbox"]["y0"], e["bbox"]["x0"])
    )


def analyze_scan_layout(elements: list[dict], page_width: float) -> list[dict]:
    """Classify OCR text elements and assign reading_order metadata.

    The returned elements are copies; original inputs are not mutated.
    Existing non-text types such as figure or table are preserved.
    """
    copied = [
        {**e, "metadata": dict(e.get("metadata") or {}),
         "provenance": list(e.get("provenance") or [])}
        for e in elements
    ]
    text_items = [e for e in copied if e.get("type") in {"text", "paragraph"} and e.get("content", "").strip()]
    lengths = [len(e["content"].strip()) for e in text_items]
    typical_length = median(lengths) if lengths else 0
    for element in text_items:
        value = element["content"].strip()
        if _CAPTION.match(value):
            element["type"] = "caption"
            element["provenance"].append("scan_layout:caption_rule")
        elif _NUMBERED_HEADING.match(value) and len(value) <= 110:
            element["type"] = "heading"
            element["provenance"].append("scan_layout:numbered_heading_rule")
        elif (5 <= len(value) <= 90 and typical_length >= 30
              and value.isupper() and any(c.isalpha() for c in value)):
            element["type"] = "heading"
            element["provenance"].append("scan_layout:uppercase_heading_rule")
    ordered = _reading_order(copied, page_width)
    for order, element in enumerate(ordered):
        element["metadata"]["reading_order"] = order
        element["metadata"]["layout_provider"] = "heuristic_v1"
    return ordered
