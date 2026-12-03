from __future__ import annotations

from collections import defaultdict
import math
import re
from typing import Any

import pymupdf

from app.reasoning.answer_selection import explicit_comparison_baseline, requested_years as query_years


_PERCENT_RE = re.compile(r"(?<!\d)(\d{1,3}(?:[.,]\d+)?)\s*%")
_COUNT_LABEL_RE = re.compile(r"(?:\d{1,3}(?:\.\d{3})+|\d+)")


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
                        "source": "native_pdf_text",
                    }
                )
    return candidates


def resolve_labeled_horizontal_value(page, region_bbox, year: str, series: str) -> dict | None:
    """Verify a printed label through the year row, bar fill and legend swatch."""
    region = _rect_from_bbox(region_bbox)
    words = _region_words(page, region_bbox)
    axes = [word for word in words if _YEAR_WORD_RE.fullmatch(word["text"])]
    prefixes = [word for word in words if word["text"].casefold() == "trước"]
    plain_year = year.rsplit(" ", 1)[-1]
    before = year != plain_year
    matching_years = []
    for axis in axes:
        if axis["text"] != plain_year:
            continue
        height = axis["bbox"]["y1"] - axis["bbox"]["y0"]
        is_before = any(abs(prefix["x"] - axis["x"]) < 8 and 0 < axis["y"] - prefix["y"] <= 1.2 * height
                        for prefix in prefixes)
        if is_before == before:
            matching_years.append(axis)
    if len(matching_years) != 1:
        return None
    axis = matching_years[0]
    if not any(other["text"] != plain_year and abs(other["x"] - axis["x"]) < 8 for other in axes):
        return None
    shapes = [(drawing["rect"], drawing["fill"]) for drawing in page.get_drawings()
              if region.contains(drawing["rect"]) and len(drawing.get("fill") or ()) == 3]
    colors = set()
    legend_boxes = []
    for block in page.get_text("dict", clip=region, flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", []):
            label = "".join(span["text"] for span in line["spans"])
            # Some Vietnamese PDFs encode the initial đ of "điện" as a control character.
            label = re.sub(r"[\x00-\x1f](?=iện\b)", "đ", label)
            if _normalized_text(label) != _normalized_text(series):
                continue
            box = pymupdf.Rect(line["bbox"])
            if box.y0 <= max(other["y"] for other in axes):
                continue
            swatches = [(rect, color) for rect, color in shapes if 3 <= rect.width <= 16
                        and .7 <= rect.width / max(rect.height, 1) <= 1.4
                        and 0 <= box.x0 - rect.x1 <= 18 and box.y0 <= (rect.y0 + rect.y1) / 2 <= box.y1]
            if len(swatches) == 1:
                colors.add(swatches[0][1])
                legend_boxes.append(_bbox_dict(box))
    if len(colors) != 1 or len(legend_boxes) != 1:
        return None
    color = next(iter(colors))
    bars = [rect for rect, fill in shapes if fill == color and rect.width >= rect.height * 2
            and rect.y0 <= axis["y"] <= rect.y1 and rect.x0 > axis["x"]]
    if len(bars) != 1:
        return None
    bar = bars[0]
    values = [word for word in words if _COUNT_LABEL_RE.fullmatch(word["text"])
              and bar.contains(pymupdf.Point(word["x"], word["y"]))]
    if len(values) != 1:
        return None
    value = values[0]
    return {"value": value["text"], "bbox": value["bbox"], "axis_bbox": axis["bbox"],
            "legend_bbox": legend_boxes[0], "bar_bbox": _bbox_dict(bar)}


def resolve_horizontal_year_labels(page, bbox, years, *, stacked_total=False):
    """Read labels on horizontal year rows within one already identified chart."""
    words = _region_words(page, bbox)
    axes = [word for word in words if _YEAR_WORD_RE.fullmatch(word["text"])]
    matches = {}
    for year in years:
        candidates = [axis for axis in axes if axis["text"] == year
                      and any(other["text"] != year and abs(other["x"] - axis["x"]) < 8 for other in axes)]
        if len(candidates) != 1:
            return None
        axis = candidates[0]
        values = sorted(
            (word for word in words if word["x"] > axis["x"] + 12 and abs(word["y"] - axis["y"]) < 4
             and _number_from_label(word["text"]) is not None and not _YEAR_WORD_RE.fullmatch(word["text"])),
            key=lambda word: word["x"],
        )
        if stacked_total:
            if len(values) != 3 or abs(sum(_number_from_label(w["text"]) for w in values[:2])
                                       - _number_from_label(values[-1]["text"])) > .11:
                return None
        elif len(values) != 1:
            return None
        value = values[-1]
        matches[year] = {"value": value["text"], "bbox": value["bbox"], "axis_bbox": axis["bbox"]}
    return matches


def resolve_percentage_from_legend(
    page,
    query: str,
    label_elements: list[dict[str, Any]],
    region_bbox: dict[str, Any],
) -> dict[str, Any] | None:
    series = _resolve_year_series(page, query, region_bbox)
    if series is not None:
        return series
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
    target_text = ""
    target = None
    marker_color = None
    label_source = "native_pdf_text"
    for candidate in sorted(labels, key=lambda item: item[:4], reverse=True):
        *_, candidate_text, candidate_element = candidate
        candidate_color = _marker_color(page, candidate_element["bbox"])
        if candidate_color is None:
            continue
        target_text = candidate_text
        target = candidate_element
        marker_color = candidate_color
        break

    if target is None:
        # Native headings often match the query without being chart labels.
        # Only skip raster OCR when a native label has a usable color swatch.
        generic_words = {
            "biểu", "đồ", "doanh", "thu", "theo", "ngành", "trong", "của",
            "bảng", "phần", "trăm", "trọng", "chiếm", "nhiêu", "được", "như",
            "dịch", "vụ", "thị", "trường", "ngoài", "nước", "cho", "tỷ",
            "figure", "chart", "revenue", "share", "from", "with", "what",
            "which", "percentage", "percent", "the", "and",
        }
        raster_labels = []
        for word in _ocr_words(page, region_bbox):
            normalized = _normalized_text(word["text"])
            if (len(normalized) < 4 or normalized not in query_tokens
                    or normalized in generic_words):
                continue
            element = {
                "type": "paragraph", "content": word["text"],
                "bbox": word["bbox"],
            }
            raster_labels.append((1, 1.0, 1, len(normalized), word["text"], element))
        for candidate in sorted(raster_labels, key=lambda item: item[:4], reverse=True):
            *_, candidate_text, candidate_element = candidate
            candidate_color = _marker_color(page, candidate_element["bbox"])
            if candidate_color is None:
                continue
            target_text = candidate_text
            target = candidate_element
            marker_color = candidate_color
            label_source = "raster_ocr_legend_label"
            break
    if target is None or marker_color is None:
        return None

    # Prefer the chart panel containing the legend when retrieval crops only
    # part of a chart or when multiple charts share one PDF page.
    effective_region = _panel_for_point(page, target["bbox"]) or region_bbox
    values = _percentage_spans(page, effective_region)
    if _asks_for_amount_and_percentage(query):
        result = _resolve_amount_and_percentage(
            page, query, target_text, target["bbox"], marker_color,
            values, effective_region,
        )
        if result is not None and label_source == "raster_ocr_legend_label":
            result["provenance"].append(label_source)
        return result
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

    result = {
        "target_text": target_text,
        "value_text": best["value_text"],
        "target_label_bbox": dict(target["bbox"]),
        "value_bbox": best["value_bbox"],
        "marker_color": marker_color,
        "value_color": best["value_color"],
        "color_match_score": best_score,
    }
    if label_source == "raster_ocr_legend_label":
        result["provenance"] = ["native_pdf_text", label_source, "raster_legend_marker", "legend_color_match"]
    return result


_YEAR_WORD_RE = re.compile(r"(?:19|20)\d{2}\Z")
_CHART_NUMBER_RE = re.compile(r"\d+(?:[.,]\d{3})+(?:[.,]\d+)?\Z|\d+(?:[.,]\d+)?\Z")


def _number_from_label(text: str) -> float | None:
    if not _CHART_NUMBER_RE.fullmatch(text):
        return None
    value = text
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", value):
        value = value.replace(".", "").replace(",", "")
    else:
        value = value.replace(",", ".")
    try:
        return float(value)
    except ValueError:
        return None


def _region_words(page, region_bbox: dict[str, Any]) -> list[dict[str, Any]]:
    region = pymupdf.Rect(
        float(region_bbox.get("x0", 0.0)), float(region_bbox.get("y0", 0.0)),
        float(region_bbox.get("x1", 0.0)), float(region_bbox.get("y1", 0.0)),
    ) & page.rect
    if region.is_empty:
        return []
    return [
        {"text": str(word[4]), "bbox": _bbox_dict(word[:4]),
         "x": (word[0] + word[2]) / 2, "y": (word[1] + word[3]) / 2}
        for word in page.get_text("words", clip=region)
    ]


def _union_boxes(boxes: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "x0": min(float(box["x0"]) for box in boxes),
        "y0": min(float(box["y0"]) for box in boxes),
        "x1": max(float(box["x1"]) for box in boxes),
        "y1": max(float(box["y1"]) for box in boxes),
    }


def _rect_from_bbox(bbox: dict[str, Any]) -> pymupdf.Rect:
    return pymupdf.Rect(*(float(bbox[k]) for k in ("x0", "y0", "x1", "y1")))


def _panel_for_point(page, bbox: dict[str, Any]) -> dict[str, float] | None:
    """Use colored PDF chart cards to separate adjacent charts."""
    rect = _rect_from_bbox(bbox)
    point = pymupdf.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
    panels = []
    for drawing in page.get_drawings():
        region, fill = drawing.get("rect"), drawing.get("fill")
        if not region or not fill or not region.contains(point):
            continue
        if not (page.rect.get_area() * .055 < region.get_area() < page.rect.get_area() * .65):
            continue
        if region.width < 160 or region.height < 120:
            continue
        if min(fill[:3]) < .76 or max(fill[:3]) - min(fill[:3]) > .25:
            continue
        panels.append(region)
    return _bbox_dict(min(panels, key=lambda r: r.get_area())) if panels else None


def _asks_for_amount_and_percentage(query: str) -> bool:
    return bool(
        re.search(r"percentage|percent|phần trăm|tỷ trọng|%", query, re.I)
        and re.search(r"how many|amount|bao nhiêu\s+tỷ|tỷ\s+vnđ|tỷ\s+vnd|usd|\bvnd\b", query, re.I)
    )


def _ocr_words(page, region_bbox: dict[str, Any]) -> list[dict[str, Any]]:
    """OCR raster chart labels only when required by a reasoning task."""
    try:
        from PIL import Image
        import pytesseract

        region = _rect_from_bbox(region_bbox) & page.rect
        if region.is_empty:
            return []
        scale = 2.0 if region.get_area() < page.rect.get_area() * .5 else 1.5
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=region, alpha=False)
        picture = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        data = pytesseract.image_to_data(picture, config="--psm 11", output_type=pytesseract.Output.DICT)
    except (ImportError, OSError, RuntimeError, ValueError):
        return []
    words = []
    for index, text in enumerate(data["text"]):
        text = str(text).strip()
        try:
            confidence = float(data["conf"][index])
        except (TypeError, ValueError):
            continue
        if not text or confidence < 55:
            continue
        x0 = region.x0 + float(data["left"][index]) / scale
        y0 = region.y0 + float(data["top"][index]) / scale
        x1 = x0 + float(data["width"][index]) / scale
        y1 = y0 + float(data["height"][index]) / scale
        words.append({
            "text": text, "bbox": {"x0": x0, "y0": y0, "x1": x1, "y1": y1},
            "x": (x0 + x1) / 2, "y": (y0 + y1) / 2, "source": "raster_ocr",
        })
    return words


def _saturated_ink_color(page, bbox: dict[str, Any]) -> tuple[float, float, float] | None:
    """Estimate a raster number's ink color without sampling its leader line."""
    region = _rect_from_bbox(bbox) & page.rect
    if region.is_empty:
        return None
    pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=region, alpha=False)
    clusters: dict[tuple[int, int, int], list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for i in range(0, len(pix.samples), pix.n):
        r, g, b = pix.samples[i:i + 3]
        if max(r, g, b) - min(r, g, b) < 45 or max(r, g, b) < 70:
            continue
        key = (r // 32, g // 32, b // 32)
        cluster = clusters[key]
        cluster[0] += 1
        cluster[1] += r
        cluster[2] += g
        cluster[3] += b
    if not clusters:
        return None
    count, r, g, b = max(clusters.values(), key=lambda item: item[0])
    return r / count / 255, g / count / 255, b / count / 255


def _native_amount_spans(page, region_bbox: dict[str, Any]) -> list[dict[str, Any]]:
    amounts = []
    for block in page.get_text("dict", clip=_rect_from_bbox(region_bbox)).get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                raw = str(span.get("text", "")).strip()
                numeric = _number_from_label(raw)
                if numeric is None or _YEAR_WORD_RE.fullmatch(raw):
                    continue
                amounts.append({
                    "text": raw, "bbox": _bbox_dict(span["bbox"]),
                    "color": _rgb_from_pdf_color(int(span["color"])),
                    "source": "native_pdf_text",
                })
    return amounts


def _resolve_amount_and_percentage(
    page, query: str, target_text: str, target_bbox: dict[str, Any],
    marker_color: tuple[float, float, float], percentages: list[dict[str, Any]],
    region_bbox: dict[str, Any],
) -> dict[str, Any] | None:
    amounts = _native_amount_spans(page, region_bbox)

    def possible_pairs():
        pairs = []
        for amount in amounts:
            color = amount.get("color")
            if color is None:
                continue
            score = _color_score(marker_color, color)
            if score < .73:
                continue
            a = _rect_from_bbox(amount["bbox"])
            for percent in percentages:
                p = _rect_from_bbox(percent["value_bbox"])
                dy = p.y0 - a.y1
                dx = abs(p.x0 - a.x0)
                if -5 <= dy <= max(35, a.height * 2.4) and dx <= max(45, a.width * .8):
                    pairs.append((score - .001 * (abs(dy) + dx), amount, percent))
        return sorted(pairs, key=lambda pair: pair[0], reverse=True)

    pairs = possible_pairs()
    if not pairs:
        for word in _ocr_words(page, region_bbox):
            raw = word["text"]
            numeric = _number_from_label(raw)
            if numeric is not None and not _YEAR_WORD_RE.fullmatch(raw):
                ink = _saturated_ink_color(page, word["bbox"])
                if ink is not None and not any(
                    item["text"] == raw and _rect_from_bbox(item["bbox"]).intersects(_rect_from_bbox(word["bbox"]))
                    for item in amounts
                ):
                    amounts.append({"text": raw, "bbox": word["bbox"], "color": ink, "source": "raster_ocr"})
            if _PERCENT_RE.fullmatch(raw) and not any(
                item["value_text"] == raw and _rect_from_bbox(item["value_bbox"]).intersects(_rect_from_bbox(word["bbox"]))
                for item in percentages
            ):
                percentages.append({"value_text": raw, "value_bbox": word["bbox"], "source": "raster_ocr"})
        pairs = possible_pairs()

    if not pairs or (len(pairs) > 1 and pairs[0][0] - pairs[1][0] < .045):
        return None
    score, amount, percent = pairs[0]
    sources = list(dict.fromkeys([amount["source"], percent["source"]]))
    unit = (" tỷ VNĐ" if re.search(r"tỷ\s*vnđ|tỷ\s*vnd", query, re.I)
            else " USD" if re.search(r"\busd\b", query, re.I) else "")
    return {
        "target_text": target_text,
        "value_text": f"{amount['text']}{unit}, chiếm {percent['value_text']}.",
        "target_label_bbox": dict(target_bbox),
        "value_bbox": _union_boxes([amount["bbox"], percent["value_bbox"]]),
        "amount_bbox": amount["bbox"], "percentage_bbox": percent["value_bbox"],
        "amount_text": amount["text"], "percentage_text": percent["value_text"],
        "marker_color": marker_color, "color_match_score": score,
        "provenance": sources + ["legend_color_match", "spatial_label_pair"],
    }


def _resolve_year_series(page, query: str, region_bbox: dict[str, Any]) -> dict[str, Any] | None:
    """Pair chart value labels to the year labels directly below them."""
    explicit_years = query_years(query)
    year_labels = explicit_years or re.findall(r"\b(?:19|20)\d{2}\b", query)
    requested_years = sorted({int(year) for year in year_labels})
    if len(requested_years) < 2 or not re.search(
        r"\b(chart|graph|plot|times|grow|ratio)\b|biểu đồ|lần|tăng", query, re.I
    ):
        return None

    words = _region_words(page, region_bbox)
    axes = [item for item in words if _YEAR_WORD_RE.fullmatch(item["text"])]
    # Some report builders rasterize only the axis tick labels, even while
    # exporting the values above the columns as selectable PDF text.
    if len({item["text"] for item in axes} & {str(y) for y in requested_years}) < len(requested_years):
        axes.extend(item for item in _ocr_words(page, region_bbox)
                    if _YEAR_WORD_RE.fullmatch(item["text"]))
    if len(axes) < 2:
        return None
    groups: list[list[dict[str, Any]]] = []
    for axis in sorted(axes, key=lambda item: item["y"]):
        matching = next((group for group in groups if abs(group[0]["y"] - axis["y"]) < 10), None)
        if matching is None:
            groups.append([axis])
        else:
            matching.append(axis)

    # A common baseline distinguishes axis labels from dates in prose.
    groups = [group for group in groups if len({item["text"] for item in group}) >= 2]
    groups.sort(key=lambda group: (
        len({int(item["text"]) for item in group} & set(requested_years)),
        len(group),
    ), reverse=True)
    matching_groups = [group for group in groups
                       if set(requested_years) <= {int(item["text"]) for item in group}]
    selected_region = None
    if len(matching_groups) > 1:
        # Identical years alone do not identify a chart. In a full-page crop,
        # require an unambiguous metric/title match before certifying values.
        generic = set((
            "chart graph plot times grow growth ratio compare values value year years "
            "what were was are is the in and from to how many much did it of "
            "biểu đồ giai đoạn năm tăng trưởng bao nhiêu lần từ đến và là của "
            "cho thấy tương ứng khoảng so với"
        ).split())
        metric_terms = {word for word in _normalized_text(query).split()
                        if not word.isdigit() and word not in generic}
        candidates = []
        for group in matching_groups:
            baseline = group[0]["y"]
            earlier = [other[0]["y"] for other in groups
                       if other[0]["y"] < baseline - 10]
            band = _rect_from_bbox(region_bbox)
            band.y0 = max(band.y0, max(earlier) + 10) if earlier else band.y0
            band.y1 = min(band.y1, baseline + 10)
            panel = _panel_for_point(page, group[0]["bbox"])
            if panel:
                band &= _rect_from_bbox(panel)
            local_terms = {word for item in words
                           if band.contains(pymupdf.Point(item["x"], item["y"]))
                           for word in _normalized_text(item["text"]).split()}
            candidates.append((len(metric_terms & local_terms), group, band))
        candidates.sort(key=lambda item: item[0], reverse=True)
        if not candidates[0][0] or candidates[0][0] == candidates[1][0]:
            return None
        _, selected, selected_region = candidates[0]
        groups = [selected]
    for group in groups:
        years = {int(item["text"]): item for item in group}
        if any(year not in years for year in requested_years):
            continue
        ordered = sorted(group, key=lambda item: item["x"])
        gaps = [b["x"] - a["x"] for a, b in zip(ordered, ordered[1:]) if b["x"] > a["x"]]
        if not gaps:
            continue
        allowance = max(18.0, min(gaps) * 0.4)
        panel = _panel_for_point(page, years[requested_years[0]]["bbox"])
        region = selected_region if selected_region is not None else (
            _rect_from_bbox(panel) if panel else _rect_from_bbox(region_bbox)
        )
        matches: dict[int, dict[str, Any]] = {}
        for year in requested_years:
            axis = years[year]
            candidates = [
                word for word in words
                if _number_from_label(word["text"]) is not None
                and not _YEAR_WORD_RE.fullmatch(word["text"])
                and region.contains(pymupdf.Point(word["x"], word["y"]))
                and 16 < axis["y"] - word["y"] < region.height * .95
                and abs(axis["x"] - word["x"]) <= allowance
            ]
            if not candidates:
                break
            matches[year] = min(candidates, key=lambda item: (
                abs(axis["x"] - item["x"]), axis["y"] - item["y"]
            ))
        if len(matches) != len(requested_years):
            continue
        start, end = requested_years[0], requested_years[-1]
        baseline = explicit_comparison_baseline(query, ratio=True)
        if baseline and len(requested_years) == 2 and int(baseline) == end:
            start, end = end, start
        denominator = _number_from_label(matches[start]["text"])
        numerator = _number_from_label(matches[end]["text"])
        if not denominator or numerator is None or numerator <= 0:
            continue
        ratio = numerator / denominator
        region_text = page.get_text("text", clip=pymupdf.Rect(
            float(region_bbox["x0"]), float(region_bbox["y0"]),
            float(region_bbox["x1"]), float(region_bbox["y1"]),
        ))
        vn_units = bool(re.search(r"tỷ\s*vnđ|tỷ\s*vnd", query + " " + region_text, re.I))
        vietnamese = bool(re.search(r"biểu đồ|giai đoạn|bao nhiêu|lần", query, re.I))
        lowered = query.casefold()
        percent_change = ("điểm phần trăm" not in lowered
                          and bool(re.search(r"\b(?:tăng|giảm|thay đổi)\b.*(?:%|phần trăm)", lowered)))
        unit = " tỷ VNĐ" if vn_units else ""
        if percent_change:
            change = f"{abs(numerator - denominator) * 100 / denominator:.2f}".replace(".", ",")
            change_text = ("không đổi" if numerator == denominator else
                           f"{'tăng' if numerator > denominator else 'giảm'} {change}%")
            value_text = (f"Năm {end} đạt {matches[end]['text']}{unit}, {change_text} "
                          f"so với mức {matches[start]['text']}{unit} năm {start}.")
        elif vietnamese and baseline:
            multiple = f"{ratio:.2f}".replace(".", ",")
            value_text = (f"Năm {end} đạt {matches[end]['text']}{unit}, bằng khoảng {multiple} lần "
                          f"mức {matches[start]['text']}{unit} năm {start}.")
        elif vietnamese:
            multiple = f"{ratio:.2f}".replace(".", ",")
            direction = "lên" if numerator >= denominator else "xuống"
            value_text = f"Từ {matches[start]['text']} {direction} {matches[end]['text']}{unit}, tương ứng khoảng {multiple} lần."
        else:
            value_text = (f"{start}: {matches[start]['text']}; {end}: {matches[end]['text']}; "
                          f"{ratio:.2f} times")
        return {
            "target_text": f"{start}-{end}",
            "value_text": value_text,
            "target_label_bbox": _union_boxes([years[start]["bbox"], years[end]["bbox"]]),
            "value_bbox": _union_boxes([matches[start]["bbox"], matches[end]["bbox"]]),
            "value_pairs": {year: matches[year]["text"] for year in requested_years},
            "value_bboxes": {year: matches[year]["bbox"] for year in requested_years},
            "axis_bboxes": {year: years[year]["bbox"] for year in requested_years},
            "calculated_ratio": ratio,
            "provenance": (["native_pdf_text"] +
                           (["raster_ocr_year_axis"] if any(
                               years[year].get("source") == "raster_ocr"
                               for year in requested_years
                           ) else []) + ["year_axis_alignment", "arithmetic_growth" if percent_change else "arithmetic_ratio"]),
        }
    return None
