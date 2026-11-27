"""Conservative reconstruction of clearly ruled tables in rasterized PDF pages.

Uses OpenCV for ruling-line geometry and the project's configured OCR provider
for each cell. All coordinates in the result are PDF points (top-left origin).
Not intended for borderless tables, merged cells, or irregular grids.
"""
from __future__ import annotations

from statistics import median


def _cluster(values: list[int], tolerance: int) -> list[int]:
    groups: list[list[int]] = []
    for value in sorted(values):
        if not groups or value - groups[-1][-1] > tolerance:
            groups.append([value])
        else:
            groups[-1].append(value)
    return [int(round(median(group))) for group in groups]


def _grid_lines(image, dpi: int):
    import cv2
    import numpy as np

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 12)
    h, w = gray.shape
    unit = max(12, int(dpi / 3))
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (unit, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, unit))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
    horizontal = cv2.dilate(horizontal, np.ones((3, 3), dtype=np.uint8))
    vertical = cv2.dilate(vertical, np.ones((3, 3), dtype=np.uint8))
    return horizontal, vertical, w, h


def _segments(mask, horizontal: bool, minimum_length: int):
    import cv2
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segments = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if horizontal and w >= minimum_length and w >= 4 * h:
            segments.append((x, y + h // 2, x + w, y + h // 2))
        if not horizontal and h >= minimum_length and h >= 4 * w:
            segments.append((x + w // 2, y, x + w // 2, y + h))
    return segments


def _text_in_cell(ocr, page, rect):
    """Use the same OCR engine as the rest of Ingestion; preserve blank cells."""
    results = ocr.extract(page, clip=rect)
    return " ".join(e.get("content", "").strip() for e in results if e.get("content", "").strip()).strip()


def reconstruct_ruled_tables(page, ocr, dpi: int = 180) -> list[dict]:
    """Return table elements for complete rectangular grids; [] if none detected.

    This strict baseline deliberately avoids guessing from isolated chart lines.
    """
    if ocr is None:
        return []
    import cv2
    import numpy as np

    pix = page.get_pixmap(dpi=dpi, alpha=False)
    channels = pix.n
    array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, channels)
    if channels == 4:
        image = cv2.cvtColor(array, cv2.COLOR_RGBA2RGB)
    elif channels == 1:
        image = cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
    else:
        image = array
    hmask, vmask, width, height = _grid_lines(image, dpi)
    hs = _segments(hmask, True, max(50, int(width * .12)))
    vs = _segments(vmask, False, max(45, int(height * .055)))
    tolerance = max(3, round(dpi / 40))
    xs = _cluster([s[0] for s in vs], tolerance)
    ys = _cluster([s[1] for s in hs], tolerance)
    if not 3 <= len(xs) <= 40 or not 3 <= len(ys) <= 60:
        return []
    # Only accept complete, clean rectangular grids (conservative baseline).
    grids = []
    for left in range(len(xs) - 2):
        for right in range(left + 2, len(xs)):
            x0, x1 = xs[left], xs[right]
            hlines = sorted({y for y in ys if all(
                any(abs(seg[1] - y) <= tolerance and seg[0] <= x0 + tolerance
                    and seg[2] >= x1 - tolerance for seg in hs) for _ in [0]
            )})
            if len(hlines) < 3:
                continue
            y0, y1 = hlines[0], hlines[-1]
            columns = [x for x in xs if x0 <= x <= x1 and any(
                abs(seg[0] - x) <= tolerance and seg[1] <= y0 + tolerance
                and seg[3] >= y1 - tolerance for seg in vs)]
            if len(columns) < 3:
                continue
            if min(b - a for a, b in zip(columns, columns[1:])) < 25:
                continue
            if min(b - a for a, b in zip(hlines, hlines[1:])) < 18:
                continue
            grids.append((x0, y0, x1, y1, columns, hlines))
    if not grids:
        return []
    # Prefer the largest grid; suppress overlapping duplicates.
    grids.sort(key=lambda g: (g[2] - g[0]) * (g[3] - g[1]), reverse=True)
    chosen = []
    for grid in grids:
        a, b, c, d = grid[:4]
        if any(max(0, min(c, item[2]) - max(a, item[0])) *
               max(0, min(d, item[3]) - max(b, item[1])) >
               0.3 * min((c-a)*(d-b), (item[2]-item[0])*(item[3]-item[1]))
               for item in chosen):
            continue
        chosen.append(grid)
    scale = 72.0 / dpi
    page_x, page_y = page.rect.x0, page.rect.y0
    output = []
    remaining_cells = 60
    for x0, y0, x1, y1, columns, rows_y in chosen:
        cell_count = (len(columns) - 1) * (len(rows_y) - 1)
        if cell_count > remaining_cells:
            continue
        remaining_cells -= cell_count
        rows = []
        for top, bottom in zip(rows_y, rows_y[1:]):
            row = []
            for left, right in zip(columns, columns[1:]):
                inset = max(2, tolerance)
                clip = (page_x + (left + inset)*scale, page_y + (top + inset)*scale,
                        page_x + (right - inset)*scale, page_y + (bottom - inset)*scale)
                row.append(_text_in_cell(ocr, page, clip))
            rows.append(row)
        if not any(any(value for value in row) for row in rows):
            continue
        output.append({
            "type": "table",
            "content": "\n".join(" | ".join(row) for row in rows),
            "bbox": {"x0": page_x + x0*scale, "y0": page_y + y0*scale,
                     "x1": page_x + x1*scale, "y1": page_y + y1*scale},
            "metadata": {"rows": rows, "format": "row_serialization",
                         "table_provider": "opencv_ruled_grid_v1",
                         "row_count": len(rows), "column_count": len(columns)-1},
            "provenance": ["ocr:tesseract", "table:opencv_ruled_grid_v1"],
        })
    return output
