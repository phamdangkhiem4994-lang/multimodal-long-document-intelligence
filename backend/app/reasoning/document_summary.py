"""Evidence-linked, document-level overview for offline PDF questions.

This path reads the indexed DocumentIR hierarchy directly. Short-query search
hits cannot reliably represent the subject of an entire long document.
"""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Any


_DOCUMENT_REFERENCES = r"(?:tài\s*liệu|file|pdf|văn\s*bản|document|paper|report)"
_DOCUMENT_SUBJECT = rf"(?:(?:cái|bản|this|the|that)\s+)?{_DOCUMENT_REFERENCES}(?:\s+pdf)?(?:\s+(?:này|đó))?"
_DOCUMENT_OVERVIEW = re.compile(
    rf"(?:"
    rf"(?:(?:hãy|vui lòng|please)\s+)?"
    rf"(?:tóm\s*tắt|tổng\s*quan|khái\s*quát|nội\s*dung\s*chính|chủ\s*đề\s*chính|ý\s*chính|"
    rf"summari[sz]e|overview|main\s*(?:topics|ideas))\s+"
    rf"(?:(?:toàn bộ|ngắn gọn|nội dung chính|nội dung|của|về|of|the|entire|whole)\s+)*{_DOCUMENT_SUBJECT}"
    rf"|{_DOCUMENT_SUBJECT}\s+(?:chủ\s*yếu\s+)?(?:nói\s*về\s*(?:nội\s*dung\s*)?gì|đề\s*cập\s*gì|trình\s*bày\s*gì|nội\s*dung\s*chính|tóm\s*tắt|tổng\s*quan)"
    rf"|(?:what\s+is|what's)\s+{_DOCUMENT_SUBJECT}\s+(?:mainly\s+)?about"
    rf")",
    flags=re.IGNORECASE,
)
_SPECIFIC_SCOPE = re.compile(
    r"(?:\b(?:trang|page|tr\.)\s*\d+\b|\b(?:hình|figure|bảng|table)\s*\d+\b|"
    r"\b(?:chương|chapter|mục|section)\s*[\divxlc]+\b)",
    flags=re.IGNORECASE,
)
_INTRO_MARKERS = (
    "mục tiêu bài học", "mục tiêu học tập", "mục tiêu của", "mục đích",
    "giới thiệu", "tổng quan", "tóm tắt", "lời mở đầu", "abstract",
    "introduction", "executive summary", "this paper", "this report",
    "tài liệu này", "trình bày", "nghiên cứu", "tập trung",
)
_EMPTY_HEADINGS = re.compile(
    r"^(?:preamble|mục lục|table of contents|references?|bibliography|tham khảo|tài liệu tham khảo|"
    r"mục tiêu bài học|mục tiêu học tập|giới thiệu|tổng quan|"
    r"danh sách|câu hỏi(?: tư duy)?(?:\s*(?:tình huống|số))?|"
    r"bài tập(?: thực hành)?|đáp án|phụ lục|appendix|\d+[.)\s]*)$",
    flags=re.IGNORECASE,
)
_EXERCISE_HEADINGS = re.compile(
    r"^câu hỏi(?: tư duy)?(?:(?: cho)? tình huống(?: số)? \d+)?$",
    flags=re.IGNORECASE,
)


def _normalize(text: str) -> str:
    return re.sub(r"\W+", " ", text.casefold(), flags=re.UNICODE).strip()


def _compact(text: str, limit: int) -> str:
    value = re.sub(r"\s+", " ", text).strip(" ·•\n\t ;:")
    if len(value) <= limit:
        return value.rstrip(" .")
    sentences = re.split(r"(?<=[.!?])\s+|\s*[•●]\s*", value)
    result = ""
    for sentence in sentences:
        if len(result) + len(sentence) + 1 > limit:
            break
        result = f"{result} {sentence}".strip()
    excerpt = (result.rstrip(" .") if result and len(result) >= 50
               else value[:limit].rsplit(" ", 1)[0].rstrip(" .,:;"))
    # PDF line boxes often end partway through an aside. Keep the original
    # extractive wording, but never quote a half-open parenthetical as a fact.
    for opening, closing in (("(", ")"), ("[", "]")):
        if excerpt.count(opening) > excerpt.count(closing):
            preceding = excerpt.rsplit(opening, 1)[0].rstrip(" .,:;- ")
            if preceding:
                excerpt = preceding
    return f"{excerpt}…" if excerpt and excerpt != value.rstrip(" .") else excerpt


def is_document_summary_query(question: str) -> bool:
    """Route only requests for the whole document, leaving focused QA intact."""
    query = " ".join(question.casefold().split())
    if _SPECIFIC_SCOPE.search(query):
        return False
    if query in {"tóm tắt", "tóm tắt tài liệu", "tóm tắt pdf", "summarize", "summary"}:
        return True
    return bool(_DOCUMENT_OVERVIEW.fullmatch(query.rstrip(" .?!")))


def _unsupported(question: str, reason: str) -> dict:
    return {
        "answer": reason,
        "grounding_status": "unsupported",
        "pages": [], "evidence": [], "claims": [],
        "metadata": {"query": question, "generator": "document-summary",
                     "answer_evidence_ids": [], "retrieval": {"mode": "document-summary"}},
    }


def _entry(element: dict, page: int, document_id: str) -> dict | None:
    evidence_id = element.get("element_id")
    if not evidence_id:
        return None
    provenance = list(element.get("provenance") or [])
    if "document_ir:representative_section" not in provenance:
        provenance.append("document_ir:representative_section")
    return {
        **element, "evidence_id": evidence_id, "document_id": document_id,
        "page": page, "level": "element", "score": 1.0,
        "provenance": provenance,
    }


def _intro_candidate(document: dict) -> dict | None:
    pages = sorted(document.get("pages") or [], key=lambda p: int(p.get("number") or 0))
    page_limit = min(max(3, int(len(pages) * 0.15)), 12)
    candidates = []
    for page in pages[:page_limit]:
        introductory_heading = False
        for element in page.get("elements") or []:
            if element.get("type") in {"heading", "title"}:
                introductory_heading = _normalize(str(element.get("content") or "")) in {
                    "mục tiêu bài học", "mục tiêu học tập", "giới thiệu",
                    "lời mở đầu", "abstract", "introduction", "executive summary",
                }
                continue
            if element.get("type") not in {"text", "paragraph"}:
                continue
            content = re.sub(r"\s+", " ", str(element.get("content") or "")).strip()
            if len(content) < 45:
                continue
            lowered = content.casefold()
            # A specific dialogue line or table cell is not a document abstract.
            if re.match(r"^(?:[A-ZÀ-Ỹ]{2,20}\s+){1,2}(?:anh|chị|em|tôi)\b", content, flags=re.IGNORECASE):
                continue
            # A mention of "research" deep in a paragraph is not sufficient to
            # call it the document introduction or objectives.
            explicit_intro = bool(re.match(
                r"^(?:abstract|executive summary|introduction|this (?:paper|report)|"
                r"mục tiêu(?: bài học| học tập| của)?|mục đích|giới thiệu|"
                r"tổng quan|tóm tắt|lời mở đầu|tài liệu này)\b",
                lowered,
            ))
            if not explicit_intro and not introductory_heading:
                continue
            marker_count = sum(1 for marker in _INTRO_MARKERS if marker in lowered)
            score = marker_count * 8 + min(len(content), 350) / 100 - page.get("number", 1) / 20
            if marker_count:
                score += 7
            if introductory_heading:
                score += 12
            candidates.append((score, page["number"], element))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    score, page_number, element = candidates[0]
    if score < 2:
        return None
    return _entry(element, page_number, document["document_id"])


def _intro_evidence(document: dict, intro: dict | None) -> list[dict]:
    """Preserve all adjacent objective bullets when the intro is a list."""
    if intro is None:
        return []
    for page in document.get("pages") or []:
        if int(page.get("number") or 0) != int(intro["page"]):
            continue
        inside_objectives = False
        bullets: list[dict] = []
        for element in page.get("elements") or []:
            content = str(element.get("content") or "").strip()
            if element.get("type") in {"heading", "title"}:
                if inside_objectives:
                    break
                inside_objectives = _normalize(content) in {
                    "mục tiêu bài học", "mục tiêu học tập", "learning objectives",
                }
                continue
            if not inside_objectives or element.get("type") not in {"text", "paragraph"}:
                continue
            if re.match(r"^[•●]\s*\S", content) and element.get("element_id"):
                evidence = _entry(element, int(intro["page"]), document["document_id"])
                if evidence:
                    bullets.append(evidence)
                if len(bullets) == 5:
                    break
            elif bullets:
                break
        if len(bullets) >= 2 and intro["evidence_id"] in {
            item["evidence_id"] for item in bullets
        }:
            return bullets
        break
    return [intro]


def _meaningful_heading(text: str, document_title: str) -> bool:
    value = _normalize(text)
    if not (6 <= len(value) <= 110) or value == _normalize(document_title):
        return False
    value = re.sub(r"^\d+(?:\s+\d+)*\s*", "", value).strip()
    return (len(value) >= 6 and not _EMPTY_HEADINGS.fullmatch(value)
            and not _EXERCISE_HEADINGS.fullmatch(value))


def _heading_fragment(text: str) -> bool:
    """Reject incomplete labels without document-specific topic dictionaries."""
    value = re.sub(r"^\s*\d+(?:\.\d+)*[.)]?\s*", "", text).strip()
    if ":" not in value:
        return False
    suffix = value.split(":", 1)[1].strip()
    tokens = _normalize(suffix).split()
    filler = {"đây", "là", "này", "kia", "this", "is", "a", "an", "the", "here"}
    return not tokens or all(token in filler for token in tokens)


def _heading_continues(previous: str, following: str) -> bool:
    """Recognize short layout fragments without joining independent titles."""
    previous = previous.strip()
    following = following.strip()
    if not following or len(following) > 40 or len(previous) > 170:
        return False
    # OCR/layout often splits the last word or phrase into a new heading.
    # A lower-case continuation must not follow sentence-final punctuation.
    if following[0].islower() and not previous.endswith((".", "!", "?")):
        return True
    # Upper-case continuations need an explicit dangling connector/mark.
    return bool(re.search(
        r"(?:\b(?:là|và|của|the|of|and|or)|[&—:/-])\s*$",
        previous, flags=re.IGNORECASE,
    ))


def _complete_heading_blocks(
    pages: list[dict], page_number: int, initial: list[dict],
) -> list[dict]:
    """Extend a matched heading using adjacent actual source blocks only."""
    if not initial or initial[-1].get("type") not in {"heading", "title"}:
        return initial
    page = next((page for page in pages if int(page.get("number") or 0) == page_number), None)
    if not page:
        return initial
    elements = page.get("elements") or []
    position = next((index for index, element in enumerate(elements)
                     if element.get("element_id") == initial[-1].get("element_id")), None)
    if position is None:
        return initial
    combined = list(initial)
    label = " ".join(str(element.get("content") or "").strip() for element in combined)
    for element in elements[position + 1:position + 3]:
        if element.get("type") not in {"heading", "title"} or not element.get("element_id"):
            break
        suffix = re.sub(r"\s+", " ", str(element.get("content") or "")).strip()
        if not _heading_continues(label, suffix):
            break
        combined.append(element)
        label += " " + suffix
    return combined


def _is_exercise_prompt(content: str) -> bool:
    """Keep learner instructions and stand-alone questions out of overviews."""
    normalized = _normalize(content)
    if content.rstrip().endswith("?"):
        return True
    if re.match(r"^(?:hãy|please|exercise|bài tập|câu hỏi)\b", normalized):
        return True
    learner = re.search(
        r"\b(?:mỗi cá nhân|sinh viên|học viên|người học|học sinh|"
        r"each student|students?|learners?|participants?)\b", normalized,
    )
    instruction = re.search(
        r"\b(?:tự viết|viết|trả lời|thảo luận|làm bài|đánh giá|"
        r"write|answer|discuss|complete|submit|fill in)\b", normalized,
    )
    return bool(learner and instruction)


def _is_table_fragment(content: str, page: dict) -> bool:
    """PDF parsers may emit table cells twice, as text and a full table."""
    fragment = _normalize(content)
    if not fragment or len(content) > 160:
        return False
    terms = set(fragment.split())
    for element in page.get("elements") or []:
        if element.get("type") != "table":
            continue
        table_content = _normalize(str(element.get("content") or ""))
        if fragment in table_content:
            return True
        table_terms = set(table_content.split())
        if len(terms) >= 5 and len(terms & table_terms) / len(terms) >= 0.90:
            return True
    return False


def _section_table(document: dict, section: dict) -> dict | None:
    """Cite the actual table instead of making a random extracted cell a claim."""
    start = int(section.get("start_page") or 0)
    end = int(section.get("end_page") or start)
    section_id = section.get("section_id") or section.get("id")
    for page in document.get("pages") or []:
        page_number = int(page.get("number") or 0)
        if not start <= page_number <= end:
            continue
        for element in page.get("elements") or []:
            if (element.get("type") == "table" and element.get("element_id")
                    and (not section_id or not element.get("section_id")
                         or element.get("section_id") == section_id)):
                return _entry(element, page_number, document["document_id"])
    return None


def _body_evidence(document: dict, section: dict, heading_ids: set[str]) -> dict | None:
    """Find a substantial source paragraph within this section's pages."""
    start = int(section.get("start_page") or 0)
    end = int(section.get("end_page") or start)
    section_id = section.get("section_id") or section.get("id")
    label = _normalize(str(section.get("title") or ""))
    candidates: list[tuple[float, int, int, int, dict]] = []
    for page in document.get("pages") or []:
        page_number = int(page.get("number") or 0)
        if not start <= page_number <= end:
            continue
        for position, element in enumerate(page.get("elements") or []):
            content = re.sub(r"\s+", " ", str(element.get("content") or "")).strip()
            if (element.get("type") not in {"text", "paragraph"}
                    or not element.get("element_id")
                    or element["element_id"] in heading_ids
                    or len(content) < 48
                    or len(content.split()) < 8
                    or _normalize(content) == label):
                continue
            if section_id and element.get("section_id") and element.get("section_id") != section_id:
                continue
            # A spoken dialogue is a detail, not a section description.
            if re.match(r"^(?:[A-ZÀ-Ỹ]{2,20}\s+){1,2}(?:anh|chị|em|tôi)\b", content, flags=re.IGNORECASE):
                continue
            if re.match(r"^[A-ZÀ-Ỹ]{2,20}\s*\([^)]{1,60}\)\s+", content):
                continue
            if _is_exercise_prompt(content) or _is_table_fragment(content, page):
                continue
            title_words = {word for word in label.split() if len(word) > 2}
            overlap = len(title_words & set(_normalize(content).split()))
            # Length is a weak signal: long boilerplate may appear under an
            # otherwise useful heading. Prefer passages that actually discuss
            # the section's subject, with early paragraphs winning ties.
            score = min(len(content), 240) / 160 + min(overlap, 5) * 1.2
            if re.match(r"^(?:bối cảnh|context|overview|tổng quan)\s*:", content, re.IGNORECASE):
                score += 3
            candidates.append((score, -page_number, -position, page_number, element))
    if not candidates:
        return None
    _, _, _, page_number, element = max(candidates)
    return _entry(element, page_number, document["document_id"])


def _following_body(document: dict, page_number: int, heading_id: str) -> dict | None:
    """Support an unsectioned heading with the paragraph that follows it."""
    for page in document.get("pages") or []:
        if int(page.get("number") or 0) != page_number:
            continue
        elements = page.get("elements") or []
        found_heading = False
        for element in elements:
            if element.get("element_id") == heading_id:
                found_heading = True
                continue
            if not found_heading:
                continue
            if element.get("type") in {"heading", "title"}:
                break
            content = re.sub(r"\s+", " ", str(element.get("content") or "")).strip()
            if (element.get("type") in {"text", "paragraph"}
                    and element.get("element_id")
                    and len(content) >= 48 and len(content.split()) >= 8
                    and not _is_exercise_prompt(content)
                    and not _is_table_fragment(content, page)
                    and not re.match(r"^(?:[A-ZÀ-Ỹ]{2,20}\s+){1,2}(?:anh|chị|em|tôi)\b",
                                     content, flags=re.IGNORECASE)):
                return _entry(element, page_number, document["document_id"])
        break
    return None


def _heading_candidates(document: dict) -> list[tuple[str, list[dict]]]:
    pages = sorted(document.get("pages") or [], key=lambda p: int(p.get("number") or 0))
    labels = [
        (page["number"], element)
        for page in pages for element in page.get("elements") or []
        if element.get("type") in {"heading", "title", "text"}
        and element.get("element_id")
        and 6 <= len(str(element.get("content") or "")) <= 165
    ]
    headings = [(page, element) for page, element in labels
                if element.get("type") in {"heading", "title"}]
    # Layout parsers may create a section for every line of a wrapped title.
    # Identify continuation lines from the original page order *before*
    # consulting section metadata, so a trailing line cannot be promoted to a
    # separate document-level topic even when its section is listed first.
    continuation_ids: set[str] = set()
    for page_number, heading in headings:
        if heading["element_id"] in continuation_ids:
            continue
        blocks = _complete_heading_blocks(pages, page_number, [heading])
        continuation_ids.update(block["element_id"] for block in blocks[1:])
    title = str(document.get("title") or "")
    choices: list[tuple[str, list[dict]]] = []
    seen: set[str] = set()
    used_heading_ids: set[str] = set()

    for section in sorted(document.get("sections") or [], key=lambda s: int(s.get("start_page") or 0)):
        label = re.sub(r"\s+", " ", str(section.get("title") or "")).strip()
        if not _meaningful_heading(label, title) or _heading_fragment(label):
            continue
        normalized = _normalize(label)
        if normalized in seen:
            continue
        start = int(section.get("start_page") or 0)
        end = int(section.get("end_page") or start)
        matching: list[tuple[int, list[dict]]] = []
        for page in pages:
            page_number = int(page.get("number") or 0)
            if not start <= page_number <= min(end, start + 2):
                continue
            elements = [item for item in page.get("elements") or []
                        if item.get("type") in {"text", "heading", "title"}
                        and item.get("element_id")
                        and 3 <= len(str(item.get("content") or "")) <= 165]
            for index in range(len(elements)):
                if elements[index]["element_id"] in continuation_ids:
                    continue
                for width in (1, 2, 3):
                    block = elements[index:index + width]
                    if len(block) != width:
                        continue
                    combined = _normalize(" ".join(str(item.get("content") or "") for item in block))
                    if (combined == normalized
                            or SequenceMatcher(None, normalized, combined).ratio() >= 0.90):
                        matching.append((page_number, block))
        if not matching:
            # Section metadata is not itself a PDF bounding box. Do not cite a
            # guessed position or synthesize evidence for an unlocated heading.
            continue
        page_number, matching_elements = min(matching, key=lambda row: len(row[1]))
        matching_elements = _complete_heading_blocks(pages, page_number, matching_elements)
        if len(matching_elements) > 1:
            label = re.sub(r"\s+", " ", " ".join(
                str(item.get("content") or "") for item in matching_elements
            )).strip()
        normalized = _normalize(label)
        if (normalized in seen or not _meaningful_heading(label, title)
                or _heading_fragment(label)):
            continue
        evidence = [_entry(element, page_number, document["document_id"])
                    for element in matching_elements]
        evidence = [item for item in evidence if item]
        body = _body_evidence(document, section, {item["evidence_id"] for item in evidence})
        # Compound titles can contain an unfinished trailing clause. Require
        # an actual paragraph before quoting them as a document-wide topic.
        if ":" in label and "—" in label and body is None:
            continue
        if body:
            evidence.append(body)
        else:
            table = _section_table(document, section)
            if table:
                evidence.append(table)
        if evidence:
            choices.append((label, evidence))
            seen.add(normalized)
            used_heading_ids.update(item["element_id"] for item in matching_elements
                                    if item.get("type") in {"heading", "title"})

    for page_number, element in headings:
        if element["element_id"] in used_heading_ids or element["element_id"] in continuation_ids:
            continue
        heading_blocks = _complete_heading_blocks(pages, page_number, [element])
        label = re.sub(r"\s+", " ", " ".join(
            str(item.get("content") or "") for item in heading_blocks
        )).strip()
        normalized = _normalize(label)
        if (not _meaningful_heading(label, title) or _heading_fragment(label)
                or normalized in seen):
            continue
        entries = [_entry(item, page_number, document["document_id"])
                   for item in heading_blocks]
        entries = [item for item in entries if item]
        if entries:
            body = _following_body(document, page_number, entries[-1]["evidence_id"])
            if ":" in label and "—" in label and body is None:
                continue
            choices.append((label, [*entries, body] if body else entries))
            seen.add(normalized)
            used_heading_ids.update(item["element_id"] for item in heading_blocks)
    return sorted(choices, key=lambda item: (item[1][0]["page"], item[0]))


def _body_topics(document: dict, excluded_ids: set[str]) -> list[tuple[str, list[dict]]]:
    """Extract representative paragraphs for reports with no usable headings."""
    result = []
    for page in sorted(document.get("pages") or [], key=lambda p: int(p.get("number") or 0)):
        for element in page.get("elements") or []:
            content = re.sub(r"\s+", " ", str(element.get("content") or "")).strip()
            if (element.get("type") not in {"text", "paragraph"}
                    or not element.get("element_id")
                    or element["element_id"] in excluded_ids
                    or len(content) < 55 or len(content.split()) < 9):
                continue
            if re.match(r"^(?:[A-ZÀ-Ỹ]{2,20}\s+){1,2}(?:anh|chị|em|tôi)\b", content, flags=re.IGNORECASE):
                continue
            if _is_exercise_prompt(content) or _is_table_fragment(content, page):
                continue
            item = _entry(element, int(page["number"]), document["document_id"])
            if item:
                result.append((content, [item]))
                break  # max one representative paragraph per page
    return result


def _spread_topics(topics: list[tuple[str, list[dict]]], count: int) -> list[tuple[str, list[dict]]]:
    if len(topics) <= count:
        return topics

    def quality(topic: tuple[str, list[dict]]) -> float:
        label, evidence = topic
        title_terms = {word for word in _normalize(label).split() if len(word) > 2}
        body = [
            item for item in evidence
            if item.get("type") in {"text", "paragraph"}
            and _normalize(str(item.get("content") or "")) not in _normalize(label)
        ]
        if not body:
            return 0.0
        passage_terms = set(_normalize(str(body[-1].get("content") or "")).split())
        return 2.0 + min(len(title_terms & passage_terms), 5)

    # Sample throughout the document, but prefer a topic supported by actual
    # explanatory content within each slice. Fixed-position sampling can
    # consistently omit those topics in slide decks with many empty headings.
    selected = []
    for index in range(count):
        start = index * len(topics) // count
        end = (index + 1) * len(topics) // count
        selected.append(max(topics[start:end], key=quality))
    return selected


def summarize_document(question: str, retriever: Any, document_id: str | None) -> dict:
    indexer = getattr(retriever, "indexer", None)
    documents = getattr(indexer, "documents", None) or {}
    if not document_id:
        if len(documents) != 1:
            return _unsupported(question, "Hãy chọn một tài liệu cụ thể để tôi tóm tắt toàn bộ PDF.")
        document_id = next(iter(documents))
    document = documents.get(document_id)
    if not document:
        return _unsupported(question, "Không có dữ liệu tài liệu để tóm tắt.")

    intro = _intro_candidate(document)
    intro_items = _intro_evidence(document, intro)
    # A medium-length document with seven actual section themes needs all
    # seven; aggressive four-point sampling silently drops entire scenarios.
    # Cap long documents to keep the evidence-linked overview readable.
    topics = _spread_topics(_heading_candidates(document), 8 if intro is None else 7)
    if not topics:
        topics = _spread_topics(_body_topics(
            document, {intro["evidence_id"]} if intro else set()
        ), 4)
    if not topics and intro is None:
        return _unsupported(question, "Tài liệu chưa có đủ nội dung văn bản có thể kiểm chứng để tóm tắt.")
    if not intro and len(topics) < 2:
        return _unsupported(question, "Chưa đủ nội dung từ nhiều phần để xác định chủ đề chính của tài liệu.")

    selected = intro_items + [item for _, items in topics for item in items]
    selected = list({evidence["evidence_id"]: evidence for evidence in selected}.values())
    if not selected:
        return _unsupported(question, "Chưa tìm thấy bằng chứng đại diện cho nội dung tài liệu.")

    title = str(document.get("title") or "PDF").strip()
    lines = [f'Tài liệu "{title}"']
    verified_excerpts: list[dict] = []
    if intro:
        excerpt = ("; ".join(_compact(str(item.get("content") or "").lstrip("•● "), 120)
                             for item in intro_items)
                   if len(intro_items) > 1
                   else _compact(str(intro.get("content") or ""), 315))
        lines[0] += f" có phần mở đầu/mục tiêu nêu: {excerpt}."
        verified_excerpts.append({
            "claim_id": "summary:intro", "text": excerpt, "status": "supported",
            "evidence_ids": [item["evidence_id"] for item in intro_items],
            "metadata": {"verification": "extractive_source_span"},
        })
    else:
        lines[0] += " trình bày các chủ đề chính sau."
    if topics:
        topic_texts = []
        for label, items in topics:
            last = items[-1]
            last_text = str(last.get("content") or "")
            has_body = (
                len(items) > 1
                and last.get("type") in {"text", "paragraph"}
                and _normalize(last_text) not in _normalize(label)
            )
            topic_texts.append(
                f"{_compact(label, 90)}: {_compact(last_text, 125)}"
                if has_body else _compact(label, 135)
            )
        lines.append(f"Các nội dung chính được triển khai gồm: {'; '.join(topic_texts)}.")
        for index, ((_, items), text) in enumerate(zip(topics, topic_texts), start=1):
            verified_excerpts.append({
                "claim_id": f"summary:topic:{index}", "text": text,
                "status": "supported",
                "evidence_ids": list(dict.fromkeys(item["evidence_id"] for item in items)),
                "metadata": {"verification": "extractive_source_span"},
            })
    if len(selected) == 1 and len(str(intro.get("content") if intro else "")) < 60:
        return _unsupported(question, "Chưa đủ thông tin trong tài liệu để tóm tắt có căn cứ.")

    ids = [item["evidence_id"] for item in selected]
    return {
        "answer": " ".join(lines), "grounding_status": "grounded",
        "pages": sorted({int(item["page"]) for item in selected}),
        "evidence": selected, "claims": verified_excerpts,
        "metadata": {
            "query": question, "generator": "document-summary",
            "answer_evidence_ids": ids,
            "retrieval": {"mode": "document-summary", "selected_sections": len(topics),
                          "page_count": document.get("page_count", len(document.get("pages") or []))},
        },
    }
