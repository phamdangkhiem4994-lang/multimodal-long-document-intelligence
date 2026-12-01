"""Conservative native vector bar-chart regions and their visible text."""

import re
from statistics import median

import pymupdf


def _bar_paths(drawings):
    bars = []
    for path in drawings:
        rect = path["rect"]
        items = path["items"]
        if (path["type"] in {"f", "fs"} and len(items) == 1
                and items[0][0] == "re" and min(rect.width, rect.height) >= 4
                and max(rect.width, rect.height) >= 1.5 * min(rect.width, rect.height)):
            bars.append(path)
    return bars


def _has_labeled_series(rects, words, horizontal):
    """Require repeated, similarly thick bars on a common baseline."""
    if horizontal:
        bars = [(r.x0, (r.y0 + r.y1) / 2, r.height, r.width)
                for r in rects if r.width >= 1.5 * r.height]
        number_centers = [(w[1] + w[3]) / 2 for w in words
                          if re.fullmatch(r"[+-]?\d[\d.,%]*", w[4])]
    else:
        bars = [(r.y1, (r.x0 + r.x1) / 2, r.width, r.height)
                for r in rects if r.height >= 1.5 * r.width]
        number_centers = [(w[0] + w[2]) / 2 for w in words
                          if re.fullmatch(r"[+-]?\d[\d.,%]*", w[4])]

    for baseline, _, thickness, _ in bars:
        aligned = sorted((center, length) for base, center, thick, length in bars
                         if abs(base - baseline) <= 2
                         and abs(thick - thickness) <= max(2, thickness * 0.2))
        distinct = []
        for center, length in aligned:
            if not distinct or center - distinct[-1][0] >= thickness * 0.6:
                distinct.append((center, length))
        if len(distinct) < 3:
            continue
        lengths = [length for _, length in distinct]
        if max(lengths) - min(lengths) < thickness * 0.5:
            continue  # Uniform filled rows are often table backgrounds.
        labeled = sum(any(abs(center - n) <= max(5, thickness / 2)
                          for n in number_centers) for center, _ in distinct)
        if labeled >= 3:
            return True
    return False


def _region_text(words, line_height):
    """Join spatially aligned native words without inferring data mappings."""
    rows = []
    for word in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        center = (word[1] + word[3]) / 2
        if not rows or center - rows[-1][0] > line_height * 0.45:
            rows.append((center, []))
        rows[-1][1].append(word)
    return "\n".join(" ".join(w[4] for w in sorted(row, key=lambda w: w[0]))
                     for _, row in rows)


def extract_vector_charts(page):
    """Find labeled horizontal/vertical bar charts without raster images.

    Only explicit filled rectangles and native text are used. Bounded geometry
    heuristics deliberately skip ambiguous or very complex drawing pages.
    """
    if page.rotation or not hasattr(page, "cluster_drawings"):
        return []
    drawings = page.get_drawings()
    if len(drawings) > 2000:
        return []
    bars = _bar_paths(drawings)
    if not 3 <= len(bars) <= 300:
        return []
    words = page.get_text("words")
    heights = [w[3] - w[1] for w in words if w[3] > w[1]]
    if not heights:
        return []
    line_height = min(18, max(8, median(heights)))
    plots = page.cluster_drawings(drawings=bars, x_tolerance=24, y_tolerance=24)
    elements = []
    for plot in sorted(plots, key=lambda r: (r.y0, r.x0)):
        if min(plot.width, plot.height) < 25:
            continue
        rects = [path["rect"] for path in bars if plot.contains(path["rect"])]
        region = pymupdf.Rect(plot.x0 - 4 * line_height, plot.y0 - 6 * line_height,
                              plot.x1 + 4 * line_height, plot.y1 + 3 * line_height)
        # Limit label margins at the midpoint between neighboring plots.
        for other in plots:
            if other == plot:
                continue
            if min(plot.y1, other.y1) > max(plot.y0, other.y0):
                if other.x1 <= plot.x0:
                    region.x0 = max(region.x0, (other.x1 + plot.x0) / 2)
                elif other.x0 >= plot.x1:
                    region.x1 = min(region.x1, (plot.x1 + other.x0) / 2)
            if min(plot.x1, other.x1) > max(plot.x0, other.x0):
                if other.y1 <= plot.y0:
                    region.y0 = max(region.y0, (other.y1 + plot.y0) / 2)
                elif other.y0 >= plot.y1:
                    region.y1 = min(region.y1, (plot.y1 + other.y0) / 2)
        region &= page.rect
        nearby = [w for w in words if region.contains(pymupdf.Rect(w[:4]))]
        if not any(w[3] <= plot.y0 and any(c.isalpha() for c in w[4]) for w in nearby):
            continue
        if not any(_has_labeled_series(rects, nearby, horizontal) for horizontal in (True, False)):
            continue
        elements.append({
            "type": "chart",
            "content": _region_text(nearby, line_height),
            "bbox": dict(zip(("x0", "y0", "x1", "y1"), region)),
            "provenance": ["pdf_native:chart_region_text", "visual:vector_bar_chart_region"],
            "metadata": {"chart_detection": "aligned_vector_bars"},
        })
    return elements
