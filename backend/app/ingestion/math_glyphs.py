"""Recover native math glyphs when a PDF's ToUnicode table is broken.

Only embedded font glyphs are decoded. The fraction bar and glyph positions
come from the original PDF; no language model prediction is used as evidence.
"""

from __future__ import annotations

from io import BytesIO
import re
import unicodedata


def _glyph_maps(page) -> dict[str, dict[int, str]]:
    try:
        from fontTools.ttLib import TTFont
    except ImportError:
        return {}

    recovered = {}
    for xref, _, _, name, *_ in page.get_fonts():
        if "math" not in name.casefold():
            continue
        try:
            _, extension, _, payload = page.parent.extract_font(xref)
            if extension not in {"ttf", "otf"} or not payload:
                continue
            font = TTFont(BytesIO(payload))
            names = font.getGlyphOrder()
            cmap = font.getBestCmap() or {}
            reverse = {glyph: chr(codepoint) for codepoint, glyph in cmap.items()}
            mapping = {}
            for gid, glyph in enumerate(names):
                character = reverse.get(glyph)
                if character:
                    normalized = unicodedata.normalize("NFKC", character)
                    if len(normalized) == 1 and normalized.isprintable():
                        mapping[gid] = normalized
            font.close()
            # Text traces omit the arbitrary subset prefix present in PDF fonts.
            recovered[name.split("+")[-1]] = mapping
        except (KeyError, IndexError, ValueError, OSError):
            continue
    return recovered


def transcribe_embedded_fraction(page, label_box, number_box, bar) -> str | None:
    """Reconstruct one fraction using font glyph IDs and the source line geometry.

    The caller has already matched the equation label, number, and fraction
    rule. For uncertain or image-only PDFs, return None and keep visual_only.
    """
    fonts = _glyph_maps(page)
    if not fonts:
        return None
    height = max(label_box[3] - label_box[1], number_box[3] - number_box[1])
    bar_y = (bar.y0 + bar.y1) / 2
    traces = page.get_texttrace()
    anchors = [
        (origin, box, span["size"])
        for span in traces
        for _, gid, origin, box in span.get("chars", [])
        if fonts.get(span.get("font"), {}).get(gid, "").strip()
        and label_box[2] < (box[0] + box[2]) / 2 < number_box[0]
        and abs((box[1] + box[3]) / 2 - bar_y) <= height * 1.75
    ]
    if not anchors:
        return None
    # The label-to-equation-number envelope can also contain nearby prose.
    # Validate unknown fonts against the actual formula, not that whole band.
    size = max(anchor[2] for anchor in anchors)
    left = min(bar.x0, *(box[0] for _, box, _ in anchors)) - size
    right = max(bar.x1, *(box[2] for _, box, _ in anchors)) + size
    top = min(origin[1] for origin, _, _ in anchors) - size * .8
    bottom = max(origin[1] for origin, _, _ in anchors) + size * .5
    characters = []
    for span in traces:
        mapping = fonts.get(span.get("font"), {})
        for code, gid, origin, box in span.get("chars", []):
            cx = (box[0] + box[2]) / 2
            cy = (box[1] + box[3]) / 2
            if not (label_box[2] < cx < number_box[0]):
                continue
            if abs(cy - bar_y) > height * 1.75:
                continue
            char = mapping.get(gid)
            if char is None and (0 <= code <= 0x10FFFF and chr(code).isspace()):
                continue
            if char is None and not (left <= cx <= right and top <= origin[1] <= bottom):
                continue
            # Even a single missing operator changes the expression. Do not
            # certify the remaining glyphs when a font or glyph is unknown.
            if char is None:
                return None
            if char.strip():
                characters.append((cx, origin[1], span["size"], box, char))

    above, below, outside = [], [], []
    for item in characters:
        cx, _, _, box, _ = item
        # A tolerance handles font glyph boxes that touch the fraction rule.
        within_bar = bar.x0 - 0.3 <= cx <= bar.x1 + 0.3
        if within_bar and box[3] <= bar.y0 + 0.1:
            above.append(item)
        elif within_bar and box[1] >= bar.y1 - 0.1:
            below.append(item)
        elif not within_bar:
            outside.append(item)
        else:
            # Glyphs crossing the rule cannot be assigned to either row.
            return None

    if not above or not below or not outside:
        return None

    for row in (above, below, outside):
        # Bounding-box heights vary by symbol; text origins retain the actual
        # baseline. Flattening multiple baselines would turn x² into x2.
        baselines = [item[1] for item in row]
        tolerance = max(0.5, min(item[2] for item in row) * 0.1)
        if max(baselines) - min(baselines) > tolerance:
            return None

    def joined(items):
        value = "".join(item[4] for item in sorted(items, key=lambda item: item[0]))
        return re.sub(r"(?<=[A-Za-z])\.(?=[A-Za-z])", "·", value)

    numerator, denominator = joined(above), joined(below)
    before = joined([item for item in outside if item[0] < bar.x0])
    after = joined([item for item in outside if item[0] > bar.x1])
    if before.endswith("."):
        before = before[:-1] + "·"
    if not before or not numerator or not denominator:
        return None
    # The output preserves the exact source symbols and fraction ordering.
    return f"{before}({numerator})/({denominator}){after}"
