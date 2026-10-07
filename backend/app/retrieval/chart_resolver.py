from __future__ import annotations

from collections import defaultdict
import math
import re
from typing import Any

import pymupdf


_PERCENT_RE = re.compile(r"(?<!\d)(\d{1,3}(?:[.,]\d+)?)\s*%")


def _normalized_text(value: str) -> str:
    return " ".join(re.findall(r"\w+", str(value).casefold(), flags=re.UNICODE))


def _bbox_dict(rect: tuple[float, float, float, float] | list[float]) -> dict[str, float]:
    return {
        "x0": float(rect[0]),
        "y0": float(rect[1]),
        "x1": float(rect[2]),
        "y1": float(rect[3]),
    }


def _rgb_from_pdf_color(value: int) -> tuple[float, float, float]:
    return (
        ((value >> 16) & 0xFF) / 255.0,
        ((value >> 8) & 0xFF) / 255.0,
        (value & 0xFF) / 255.0,
    )


def _color_score(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> float:
    distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))
    return max(0.0, 1.0 - distance / math.sqrt(3.0))


def _marker_color(page, bbox: dict[str, Any]) -> tuple[float, float, float] | None:
    label = pymupdf.Rect(
        float(bbox.get("x0", 0.0)),
        float(bbox.get("y0", 0.0)),
        float(bbox.get("x1", 0.0)),
        float(bbox.get("y1", 0.0)),
    ) & page.rect
    if label.is_empty:
        return None

    height = max(label.height, 8.0)
    sample = pymupdf.Rect(
        max(page.rect.x0, label.x0 - height * 1.75),
        max(page.rect.y0, label.y0 - height * 0.25),
        min(page.rect.x1, label.x0 + min(label.width * 0.35, height * 1.5)),
        min(page.rect.y1, label.y1 + height * 0.25),
    )
    if sample.is_empty:
        return None

    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(2.0, 2.0),
        clip=sample,
        alpha=False,
    )
    if pix.n < 3:
        return None

    clusters: dict[tuple[int, int, int], list[int]] = defaultdict(
        lambda: [0, 0, 0, 0]
    )
    samples = pix.samples
    stride = pix.n
    for offset in range(0, len(samples), stride):
        r, g, b = samples[offset], samples[offset + 1], samples[offset + 2]
        high = max(r, g, b)
        low = min(r, g, b)
        if high < 70 or high - low < 45 or (r + g + b) > 700:
            continue
        key = (r // 32, g // 32, b // 32)
        cluster = clusters[key]
        cluster[0] += 1
        cluster[1] += r
        cluster[2] += g
        cluster[3] += b

    if not clusters:
        return None
    count, red, green, blue = max(clusters.values(), key=lambda item: item[0])
    return (red / count / 255.0, green / count / 255.0, blue / count / 255.0)


def _percentage_spans(page, region_bbox: dict[str, Any]) -> list[dict[str, Any]]:
    region = pymupdf.Rect(
        float(region_bbox.get("x0", 0.0)),
        float(region_bbox.get("y0", 0.0)),
        float(region_bbox.get("x1", 0.0)),
        float(region_bbox.get("y1", 0.0)),
    ) & page.rect
    if region.is_empty:
        return []

    candidates: list[dict[str, Any]] = []
    for block in page.get_text("dict", clip=region).get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = str(span.get("text", ""))
                match = _PERCENT_RE.search(text)
                bbox = span.get("bbox")
                color = span.get("color")
                if not match or not bbox or color is None:
                    continue
                candidates.append(
                    {
                        "value_text": f"{match.group(1)}%",
                        "value_bbox": _bbox_dict(bbox),
                        "value_color": _rgb_from_pdf_color(int(color)),
                    }
                )
    return candidates


def resolve_percentage_from_legend(
    page,
    query: str,
    label_elements: list[dict[str, Any]],
    region_bbox: dict[str, Any],
) -> dict[str, Any] | None:
    normalized_query = _normalized_text(query)
    query_tokens = set(normalized_query.split())
    labels = []
    for element in label_elements:
        content = str(element.get("content", "")).strip()
        bbox = element.get("bbox")
        element_type = str(element.get("type", "")).lower()
        if element_type in {"chart", "figure", "table", "formula", "image", "page_image"}:
            continue
        normalized = _normalized_text(content)
        if not content or not bbox or not normalized:
            continue
        meaningful_tokens = [token for token in normalized.split() if len(token) >= 3]
        matched_tokens = [token for token in meaningful_tokens if token in query_tokens]
        exact_phrase = bool(
            re.search(rf"(?<!\w){re.escape(normalized)}(?!\w)", normalized_query)
        )
        coverage = (
            len(matched_tokens) / len(meaningful_tokens)
            if meaningful_tokens
            else 0.0
        )
        if exact_phrase or (matched_tokens and coverage >= 0.5):
            labels.append(
                (
                    int(exact_phrase),
                    coverage,
                    len(matched_tokens),
                    len(normalized),
                    content,
                    element,
                )
            )
    if not labels:
        return None

    target_text = ""
    target = None
    marker_color = None
    for candidate in sorted(labels, key=lambda item: item[:4], reverse=True):
        *_, candidate_text, candidate_element = candidate
        candidate_color = _marker_color(page, candidate_element["bbox"])
        if candidate_color is None:
            continue
        target_text = candidate_text
        target = candidate_element
        marker_color = candidate_color
        break
    if target is None or marker_color is None:
        return None

    values = _percentage_spans(page, region_bbox)
    if not values:
        return None

    ranked = sorted(
        (
            (_color_score(marker_color, candidate["value_color"]), candidate)
            for candidate in values
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    best_score, best = ranked[0]
    second_score = ranked[1][0] if len(ranked) > 1 else 0.0
    if best_score < 0.75 or (len(ranked) > 1 and best_score - second_score < 0.08):
        return None

    return {
        "target_text": target_text,
        "value_text": best["value_text"],
        "target_label_bbox": dict(target["bbox"]),
        "value_bbox": best["value_bbox"],
        "marker_color": marker_color,
        "value_color": best["value_color"],
        "color_match_score": best_score,
    }
