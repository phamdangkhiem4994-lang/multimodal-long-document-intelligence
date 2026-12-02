"""Resolve navigable PDF contents without changing the document index."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import pymupdf


_CONTENTS = re.compile(r"^(?:mục\s+lục|(?:table of )?contents)$", re.I)
_CHAPTER = re.compile(r"^(?:chương|chapter|phần|part)(?:\s+(\d+))?$", re.I)
_INLINE = re.compile(r"^(.+?)(?:[.·…]{2,}|\s{2,}|\t+)\s*(\d{1,4})$")


@dataclass(frozen=True)
class Line:
    text: str
    box: pymupdf.Rect
    size: float
    block: int

    @property
    def center_y(self):
        return (self.box.y0 + self.box.y1) / 2


def _lines(page):
    result = []
    for block_index, block in enumerate(page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]):
        for line in block.get("lines", []):
            spans = line["spans"]
            text = "".join(span["text"] for span in spans).strip()
            if text:
                result.append(Line(text, pymupdf.Rect(line["bbox"]), max(span["size"] for span in spans), block_index))
    return result


def _printed_page_numbers(pdf):
    destinations = {}
    duplicate_labels = set()
    if pdf.get_page_labels():
        for index, page in enumerate(pdf, 1):
            label = page.get_label()
            if label.isdecimal():
                number = int(label)
                if number in destinations:
                    duplicate_labels.add(number)
                destinations[number] = index
        for number in duplicate_labels:
            destinations.pop(number)

    offsets = Counter()
    for index, page in enumerate(pdf, 1):
        width, height = page.rect.width, page.rect.height
        references = set()
        for x0, y0, x1, y1, text, *_ in page.get_text("words"):
            if not re.fullmatch(r"\d{1,4}", text) or not (y1 <= height * .07 or y0 >= height * .93):
                continue
            x = (x0 + x1) / 2 / width
            if x <= .13 or x >= .87 or .44 <= x <= .56:
                number = int(text)
                references.add((1, number - index))
                if width >= height * 1.2 and (x <= .13 or x >= .87):
                    references.add((2, number - 2 * index - int(x >= .87)))
        offsets.update(references)
    if offsets:
        (step, offset), count = offsets.most_common(1)[0]
        if count >= min(3, len(pdf)) and (len(offsets) == 1 or count > offsets.most_common(2)[1][1]):
            for index in range(1, len(pdf) + 1):
                for side in range(step):
                    destinations.setdefault(step * index + offset + side, index)
    return destinations


def _chapter_labels(lines):
    chapters = []
    for line in lines:
        marker = _CHAPTER.fullmatch(line.text)
        if not marker:
            continue
        neighboring_number = next((candidate for candidate in lines
                                   if candidate.text.isdecimal()
                                   and 0 <= candidate.box.x0 - line.box.x1 <= 24
                                   and abs(candidate.center_y - line.center_y) <= 3), None)
        number = marker[1] or (neighboring_number.text if neighboring_number else "")
        headings = sorted((candidate for candidate in lines
                           if abs(candidate.box.x0 - line.box.x0) <= 14
                           and line.box.y1 < candidate.box.y0 <= line.box.y1 + 35
                           and any(char.isalpha() for char in candidate.text)), key=lambda candidate: candidate.box.y0)
        if not headings:
            continue
        first = headings[0]
        heading = " ".join(candidate.text for candidate in lines
                           if candidate.block == first.block and abs(candidate.box.x0 - first.box.x0) <= 8
                           and abs(candidate.size - first.size) <= 1 and candidate.box.y0 >= first.box.y0)
        title = f"Chương {int(number)}. {heading}" if number else heading
        chapters.append((line, title))
    return chapters


def _printed_entries(pdf, page, lines, heading, pages):
    labels = [line for line in lines if line.box.y0 >= heading.box.y1
              and any(char.isalpha() for char in line.text) and not _CHAPTER.fullmatch(line.text)]
    found = {}
    for label in labels:
        joined = _INLINE.match(label.text)
        if joined and int(joined[2]) in pages:
            found[label] = (joined[1].strip(" .·…\t"), pages[int(joined[2])])

    for number in lines:
        if (number.box.y0 < heading.box.y1 or not re.fullmatch(r"\d{1,4}", number.text)
                or int(number.text) not in pages):
            continue
        available = []
        for label in labels:
            if abs(label.center_y - number.center_y) > 3 or abs(label.size - number.size) > 1.5:
                continue
            gap = max(label.box.x0 - number.box.x1, number.box.x0 - label.box.x1)
            if 0 <= gap <= page.rect.width * .25:
                available.append((gap, label))
        if available:
            _, label = min(available, key=lambda entry: entry[0])
            found.setdefault(label, (label.text, pages[int(number.text)]))

    for link in page.get_links():
        if link.get("kind") != pymupdf.LINK_GOTO or link.get("page", -1) < 0:
            continue
        overlapping = [label for label in labels if (label.box & link["from"]).get_area() > label.box.get_area() * .5]
        if len(overlapping) == 1:
            label = overlapping[0]
            found[label] = (found.get(label, (label.text, 0))[0], link["page"] + 1)

    chapters = _chapter_labels(lines)
    groups = {}
    for line, (title, target) in found.items():
        if target <= page.number + 1:
            continue
        if title == line.text:
            end = line.box.y1
            for continuation in lines:
                if (continuation.block == line.block and continuation not in found
                        and abs(continuation.box.x0 - line.box.x0) <= 6
                        and abs(continuation.size - line.size) <= 1
                        and -1 <= continuation.box.y0 - end <= 4):
                    title += " " + continuation.text
                    end = continuation.box.y1
        eligible = [index for index, (marker, _) in enumerate(chapters)
                    if marker.box.x0 < line.box.x0 and marker.box.y0 < line.box.y0]
        group = max(eligible, key=lambda index: (round(chapters[index][0].box.x0 / 20), chapters[index][0].box.y0),
                    default=None)
        groups.setdefault(group, []).append((title, target))

    entries = []
    for group, children in sorted(groups.items(), key=lambda item: min(page for _, page in item[1])):
        children = sorted(dict.fromkeys(children), key=lambda entry: entry[1])
        if group is not None:
            title = chapters[group][1]
            target = children[0][1]
            chapter = re.match(r"Chương (\d+)\. (.+)", title)
            if chapter and target - 1 > page.number + 1:
                previous = " ".join(pdf[target - 2].get_text().casefold().split())
                marker = r"\b(?:chương|chapter|phần|part)\s+0*" + chapter[1] + r"\b"
                if chapter[2].casefold() in previous and re.search(marker, previous):
                    target -= 1
            entries.append({"title": title, "page": target, "level": 1})
        for title, target in children:
            hierarchy = re.match(r"^\d+(?:\.\d+)+\b", title)
            level = 2 if group is not None else 1 + (hierarchy[0].count(".") if hierarchy else 0)
            entries.append({"title": title, "page": target, "level": level})
    return entries


def read_pdf_outline(path: Path):
    info = path.stat()
    return _read_pdf_outline(str(path), info.st_mtime_ns, info.st_size)


@lru_cache(maxsize=24)
def _read_pdf_outline(path, _modified, _size):
    with pymupdf.open(path) as pdf:
        bookmarks = [{"title": title.strip(), "page": target, "level": level}
                     for level, title, target in pdf.get_toc() if title.strip() and 1 <= target <= len(pdf)]
        if bookmarks:
            return {"source": "bookmarks", "entries": bookmarks}
        contents = []
        for index in range(min(len(pdf), 12)):
            page = pdf[index]
            lines = _lines(page)
            heading = next((line for line in lines if _CONTENTS.fullmatch(line.text)
                            and line.box.y0 <= page.rect.height * .4), None)
            if heading:
                contents.append((index, lines, heading))
        if contents:
            pages = _printed_page_numbers(pdf)
            entries = [entry for index, lines, heading in contents
                       for entry in _printed_entries(pdf, pdf[index], lines, heading, pages)]
            if len(entries) >= 2:
                return {"source": "printed", "entries": entries}
    return {"source": None, "entries": []}
