from __future__ import annotations

import re
from typing import Any
from .sufficiency import compound_clauses, coordinated_action_clauses, action_clause_supported
from .answer_selection import (
    entity_percentage_request,
    focus_tokens,
    matrix_lookup,
    matrix_missing_requests,
    selection_bonus,
    select_entity_percentage_cells,
    select_metric_row,
    select_percentage_point_difference,
    select_table_growth,
    select_year_cells,
    select_year_row,
    span_matches_constraints,
)


class GroundedAnswerGenerator:
    _DIALOGUE_PATTERN = re.compile(
        r"^\s*([A-ZĐÀ-Ỹ][A-ZĐÀ-Ỹ0-9_-]{1,20})\s+(.+?)\s*$",
        flags=re.UNICODE,
    )

    @staticmethod
    def _enumerated_components(query: str, evidence: list[dict[str, Any]]) -> tuple[str, list[str]] | None:
        """Prefer explicit component inventories over a lexical overview.

        A PDF parser can split one numbered list between neighboring blocks.
        Only join blocks on the same document/page with sequential block IDs.
        """
        lowered = query.casefold()
        if not (re.search(r'\b(?:modules?|components?|mô[- ]đun)\b', lowered)
                and any(word in lowered for word in ('nào', 'gồm', 'những', 'which', 'what', 'include'))):
            return None

        by_location: dict[tuple[Any, Any, int], dict[str, Any]] = {}
        def block_number(item: dict) -> int | None:
            match = re.search(r':block:(\d+)$', str(item.get('evidence_id', '')))
            return int(match[1]) if match else None

        for item in evidence:
            number = block_number(item)
            if number is not None:
                by_location[item.get('document_id'), item.get('page'), number] = item

        for item in evidence:
            content = str(item.get('content') or '')
            if not re.search(r'\b(?:modules?|components?|mô[- ]đun)\s+(?:\w+\s*){0,2}:', content, re.I):
                continue
            members = [item]
            text = re.sub(r'\s+', ' ', content).strip()
            current = block_number(item)
            expected_match = re.search(
                r'\b(two|three|four|five|six|hai|ba|bốn|bon|năm|nam|sáu|sau|[2-6])\s+'
                r'(?:modules?|components?|mô[- ]đun)\b', text, re.I)
            counts = {'two': 2, 'hai': 2, 'three': 3, 'ba': 3,
                      'four': 4, 'bốn': 4, 'bon': 4, 'five': 5,
                      'năm': 5, 'nam': 5, 'six': 6, 'sáu': 6, 'sau': 6}
            expected = (counts.get(expected_match[1].casefold(), int(expected_match[1])
                                   if expected_match[1].isdigit() else None)
                        if expected_match else None)
            for _ in range(3):
                numbers = re.findall(r'\((\d{1,2})\)', text)
                unfinished = bool(re.search(r'\(\d{1,2}\)\s*$', text))
                if not unfinished and (expected is None or len(numbers) >= expected):
                    break
                if current is None:
                    break
                neighbor = by_location.get((item.get('document_id'), item.get('page'), current + 1))
                if neighbor is None:
                    break
                members.append(neighbor)
                text += ' ' + re.sub(r'\s+', ' ', str(neighbor.get('content') or '')).strip()
                current += 1
            matches = list(re.finditer(r'\((\d{1,2})\)\s*(.*?)(?=\s*\(\d{1,2}\)|$)', text))
            if len(matches) < 2 or (expected and len(matches) != expected):
                continue
            if [int(m[1]) for m in matches] != list(range(1, len(matches) + 1)):
                continue
            parts = []
            for match in matches:
                label = match[2].strip().rstrip(',; .')
                # Keep list labels, excluding conjunctions and prose that
                # explains how the complete inventory is organized.
                label = re.split(
                    r',\s+(?=(?:tổ chức|triển khai|được|nhằm|theo|để|sử dụng)\b)',
                    label, maxsplit=1, flags=re.I,
                )[0].strip()
                label = re.sub(r'\s+(?:và|and)$', '', label, flags=re.I)
                if not label or len(label) > 140:
                    break
                parts.append(f'({match[1]}) {label}')
            if len(parts) == len(matches):
                return 'Các module chính gồm: ' + '; '.join(parts) + '.', [
                    member['evidence_id'] for member in members]
        return None

    @staticmethod
    def _three_tier_response_route(query: str, evidence: list[dict[str, Any]]) -> tuple[str, list[str]] | None:
        """Describe a response's intermediate layer only when all layers are documented."""
        lowered = query.casefold()
        if not (all(term in lowered for term in ('kết quả', 'hiển thị'))
                and any(term in lowered for term in ('sau khi', 'trước khi', 'before displaying'))):
            return None
        for item in evidence:
            content = str(item.get('content') or '')
            # PDF line wrapping can split even a single layer name in two.
            normalized = re.sub(r'\s+', ' ', content).strip()
            source = normalized.casefold()
            if not (re.search(r'\b(?:kiến trúc\s+(?:web\s+)?ba\s+lớp|three[- ]tier)\b', source)
                    and 'lớp dịch vụ ứng dụng' in source
                    and 'lớp giao diện người dùng' in source
                    and 'lớp dữ liệu' in source
                    and 'api' in source):
                continue
            database = next((db for db in ('Neo4j', 'PostgreSQL', 'MySQL', 'MongoDB')
                             if db.casefold() in lowered and db.casefold() in source), None)
            if database is None:
                continue
            endpoint = re.search(r'(?<!\w)/api/[\w/-]+', normalized, re.I)
            api_name = 'API ' + endpoint[0] if endpoint else 'API'
            return (f'Sau khi {database} xử lý truy vấn, kết quả đi qua lớp dịch vụ ứng dụng '
                    f'({api_name}), rồi trở về lớp giao diện người dùng (UI) để hiển thị.',
                    [item['evidence_id']])
        return None

    @staticmethod
    def _enumerated_pillars(query: str, evidence: list[dict[str, Any]]) -> tuple[str, list[str]] | None:
        """Join contiguous PDF text blocks when an explicit three-part list spans lines."""
        lowered = query.casefold()
        if not (re.search(r"\b(?:ba|3)\s+(?:lĩnh vực|trụ cột)\b", lowered)
                and any(term in lowered for term in ("trọng tâm", "chính", "trụ cột"))):
            return None
        for item in evidence:
            source = str(item.get("content") or "")
            if not re.search(r"\bba\s+trụ\s+cột\s+chính\s*:", source, re.I):
                continue
            members = [item]
            match = re.search(r"\bba\s+trụ\s+cột\s+chính\s*:\s*(.+)", source, re.I | re.S)
            tail = match.group(1).strip() if match else ""
            # PDF line boxes are distinct evidence records; only adjacent blocks
            # on the same document/page may complete the source sentence.
            def block_number(candidate: dict) -> int | None:
                found = re.search(r":block:(\d+)$", str(candidate.get("evidence_id") or ""))
                return int(found[1]) if found else None
            current = block_number(item)
            for _ in range(3):
                if "." in tail or ("," in tail and " và " in tail.casefold()):
                    break
                if current is None:
                    break
                nxt = next((other for other in evidence
                            if other.get("document_id") == item.get("document_id")
                            and other.get("page") == item.get("page")
                            and block_number(other) == current + 1), None)
                if nxt is None:
                    break
                members.append(nxt)
                current += 1
                tail += " " + str(nxt.get("content") or "").strip()
            tail = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", tail), maxsplit=1)[0]
            tail = re.split(r"\.\s*", tail, maxsplit=1)[0].strip(" .")
            if len(tail.split(",", 1)) == 2 and re.search(r"\s+và\s+", tail, re.I):
                return f"Ba trụ cột chính: {tail}.", [part["evidence_id"] for part in members]
        return None

    @staticmethod
    def _financial_narrative_fact(query: str, evidence: list[dict[str, Any]]) -> tuple[str, list[str]] | None:
        """Read a metric and its value across adjacent PDF line boxes."""
        requested = next((name for name in ("lợi nhuận sau thuế", "lợi nhuận trước thuế", "doanh thu thuần")
                          if name in query.casefold()), None)
        if not requested or any(mark in query.casefold() for mark in ("so sánh", "so với", "chênh lệch", "tăng bao nhiêu")):
            return None
        years = re.findall(r"\b(?:19|20)\d{2}\b", query)
        if len(set(years)) > 1:
            return None
        for item in evidence:
            if item.get("type") not in {"text", "paragraph"}:
                continue
            if requested not in str(item.get("content") or "").casefold():
                continue
            found = re.search(r":block:(\d+)$", str(item.get("evidence_id") or ""))
            if not found:
                continue
            block = int(found[1])
            def neighbor(position: int):
                return next((part for part in evidence if part.get("page") == item.get("page")
                             and part.get("document_id") == item.get("document_id")
                             and str(part.get("evidence_id") or "").endswith(f":block:{position}")), None)
            following = [part for part in (item, neighbor(block + 1), neighbor(block + 2)) if part]
            source = " ".join(str(part.get("content") or "").strip() for part in following)
            source = re.sub(r"\s+", " ", source)
            match = re.search(rf"\b{re.escape(requested)}\s+(?:của\s+[^,.]{{1,70}}?\s+)?đạt\s+([\d.,]+)\s+tỷ\s+đồng\b", source, re.I)
            if not match:
                continue
            if "tập đoàn" in query.casefold() and "tập đoàn" not in match.group(0).casefold():
                continue
            preceding = neighbor(block - 1)
            year_context = " ".join(str(part.get("content") or "") for part in [preceding, *following] if part)
            if years:
                # A comparison baseline does not date the reported amount.
                # Require a single reporting year after removing baseline dates;
                # ambiguous or undated passages use the regular table/span path.
                reporting_context = re.sub(
                    r"(?:so với|compared (?:with|to))\s+(?:năm\s+|year\s+)?(?:19|20)\d{2}\b",
                    "", year_context, flags=re.I,
                )
                reporting_years = set(re.findall(r"\b(?:19|20)\d{2}\b", reporting_context))
                if reporting_years != set(years):
                    continue
            ids = [part["evidence_id"] for part in following]
            if years and preceding:
                ids.insert(0, preceding["evidence_id"])
            return f"{requested.capitalize()}: {match[1]} tỷ đồng.", list(dict.fromkeys(ids))
        return None

    @staticmethod
    def _split_emissions_fact(query: str, evidence: list[dict[str, Any]]) -> tuple[str, list[str]] | None:
        """Recover an explicit quantity whose unit wraps onto the next PDF line."""
        def signature(subject: str) -> list[str]:
            subject = re.sub(r"phạm vi\s+([12])\s+và\s+([12])\b", r"phạm vi \1 và phạm vi \2", subject.casefold())
            subject = re.sub(r"\btổng lượng\b", "tổng", subject)
            return sorted(token for token in re.findall(r"\w+", subject)
                          if token not in {"của", "theo", "và", "năm", "là", "đạt", "vào", "trong", "có"})

        question = re.sub(r"\s+", " ", query).strip().casefold().rstrip("? .")
        requested = re.search(r"\bbao nhiêu(?:\s+(?:t|kg|kt|mt)\s*co[2₂]e)?$", question)
        if not requested or "khí nhà kính" not in question or "tổng" not in question:
            return None
        subject = question[:requested.start()].strip()
        if len(re.findall(r"\b(?:19|20)\d{2}\b", subject)) != 1:
            return None
        wanted = signature(subject)
        if wanted.count("phạm") != 2 or wanted.count("vi") != 2 or "1" not in wanted or "2" not in wanted:
            return None
        requested_unit = re.search(r"(?:kg|kt|mt|t)\s*co[2₂]e$", requested[0], re.I)
        matches = []
        for item in evidence:
            if item.get("type") not in {"text", "paragraph"}:
                continue
            text = re.sub(r"\s+", " ", item.get("content") or "").strip()
            quantity = re.fullmatch(r"(.+?)\s+(?:là|đạt)\s+(\d[\d.,]*\d|\d)", text, re.I)
            if not quantity or signature(quantity[1]) != wanted:
                continue
            block = re.fullmatch(r"(.+:block:)(\d+)", item.get("evidence_id") or "")
            box = item.get("bbox")
            if not block or not box or not item.get("document_id"):
                continue
            next_id = f"{block[1]}{int(block[2]) + 1}"
            for following in evidence:
                if (following.get("evidence_id") != next_id
                        or following.get("page") != item.get("page")
                        or following.get("document_id") != item.get("document_id")
                        or following.get("type") not in {"text", "paragraph"}):
                    continue
                next_box = following.get("bbox")
                if not next_box:
                    continue
                height = max(box["y1"] - box["y0"], 1)
                gap = next_box["y0"] - box["y1"]
                if abs(box["x0"] - next_box["x0"]) > height or not -height / 2 <= gap <= height:
                    continue
                unit = re.match(r"\s*((?:kg|t|kt|Mt)\s*CO[2₂]e)(?!\w)(?!\s*/)", following.get("content") or "", re.I)
                if unit:
                    if requested_unit and re.sub(r"\s+", "", requested_unit[0].casefold().replace("₂", "2")) != re.sub(r"\s+", "", unit[1].casefold().replace("₂", "2")):
                        continue
                    matches.append((f"{text} {unit[1]}.", [item["evidence_id"], next_id]))
        if len({answer for answer, _ in matches}) == 1:
            return matches[0]
        return None

    @staticmethod
    def _asks_for_locator(query: str) -> bool:
        lowered = query.lower()
        return any(
            phrase in lowered
            for phrase in (
                "mục nào",
                "câu nào",
                "phần nào",
                "đoạn nào",
                "where in",
                "which item",
                "which section",
            )
        )

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"\w+", text.lower(), flags=re.UNICODE))

    @staticmethod
    def _is_ocr_evidence(item: dict[str, Any]) -> bool:
        provenance = [
            *(item.get("provenance", []) or []),
            *(item.get("source_provenance", []) or []),
        ]
        return any("ocr" in str(source).lower() for source in provenance)

    @staticmethod
    def _asks_who(query: str) -> bool:
        return bool(re.search(r"\bai\b", query.lower(), flags=re.UNICODE))

    @staticmethod
    def _asks_yes_no(query: str) -> bool:
        lowered = query.lower()
        if "bao nhiêu" in lowered:
            return False
        return bool(
            re.search(
                r"\bcó\b.+?(?:\bhay\s+không\b|\bkhông\b)",
                lowered,
                flags=re.UNICODE,
            )
        )

    @classmethod
    def _dialogue_turns(
        cls,
        evidence: list[dict[str, Any]],
    ) -> list[tuple[str, str, dict[str, Any]]]:
        turns: list[tuple[str, str, dict[str, Any]]] = []
        for item in evidence:
            if not cls._is_ocr_evidence(item) or item.get("type") not in {"text", "paragraph"}:
                continue
            source_text = str(item.get("content", "") or "")
            for raw_line in source_text.splitlines():
                line = re.sub(r"\s+", " ", raw_line).strip()
                if not line:
                    continue
                match = cls._DIALOGUE_PATTERN.match(line)
                if match is None:
                    continue
                turns.append((match.group(1), match.group(2).strip(), item))
        return turns

    @classmethod
    def _mentioned_speaker(
        cls,
        query: str,
        turns: list[tuple[str, str, dict[str, Any]]],
    ) -> str | None:
        query_tokens = cls._tokens(query)
        speakers = {speaker for speaker, _, _ in turns}
        for speaker in speakers:
            if speaker.lower() in query_tokens:
                return speaker
        return None

    @classmethod
    def _yes_no_subject(
        cls,
        query: str,
        evidence: list[dict[str, Any]],
        turns: list[tuple[str, str, dict[str, Any]]],
    ) -> str | None:
        mentioned = cls._mentioned_speaker(query, turns)
        if mentioned is not None:
            return mentioned

        match = re.search(
            r"\b([A-ZĐÀ-Ỹ][\wÀ-ỹ'-]{1,30})\s+có\b",
            query,
            flags=re.UNICODE,
        )
        if match is not None:
            return match.group(1)

        query_tokens = cls._tokens(query)
        for item in evidence:
            if not cls._is_ocr_evidence(item):
                continue
            content = re.sub(r"\s+", " ", str(item.get("content", "") or "")).strip()
            if re.fullmatch(r"[A-ZĐÀ-Ỹ][A-ZĐÀ-Ỹ0-9_-]{1,20}", content) and content.lower() in query_tokens:
                return content
        return None

    @staticmethod
    def _display_speaker(speaker: str) -> str:
        return speaker[:1].upper() + speaker[1:].lower()

    def _answer_who_from_dialogue(
        self,
        query: str,
        evidence: list[dict[str, Any]],
    ) -> str | None:
        if not self._asks_who(query):
            return None

        query_tokens = self._tokens(query) - {"ai"}
        matches: list[tuple[float, str, str]] = []
        for speaker, body, item in self._dialogue_turns(evidence):
            body_tokens = self._tokens(body)
            overlap = len(query_tokens & body_tokens)
            if overlap == 0:
                continue
            query_coverage = overlap / max(len(query_tokens), 1)
            body_precision = overlap / max(len(body_tokens), 1)
            base_score = float(item.get("score", 0.0) or 0.0)
            score = 2.0 * query_coverage + body_precision + 0.1 * base_score
            matches.append((score, speaker, body))

        if not matches:
            return None
        _, speaker, body = max(matches, key=lambda value: value[0])
        return f"{self._display_speaker(speaker)}: {body}"

    def _answer_yes_no_from_dialogue(
        self,
        query: str,
        evidence: list[dict[str, Any]],
    ) -> str | None:
        if not self._asks_yes_no(query):
            return None

        turns = self._dialogue_turns(evidence)
        subject = self._yes_no_subject(query, evidence, turns)
        if subject is None:
            return None

        subject_turns = [(body, item) for speaker, body, item in turns if speaker == subject]
        negative_markers = (
            "không đồng ý",
            "không muốn",
            "không thể",
            "từ chối",
            "không nên",
            "làm thay",
        )
        positive_markers = (
            "đồng ý",
            "sẵn sàng",
            "được thôi",
            "ok",
            "okay",
        )

        query_tokens = self._tokens(query)
        candidates = list(subject_turns)
        if not candidates:
            for item in evidence:
                if not self._is_ocr_evidence(item) or item.get("type") not in {"text", "paragraph"}:
                    continue
                body = re.sub(r"\s+", " ", str(item.get("content", "") or "")).strip()
                if not body or body.endswith("?"):
                    continue
                if re.fullmatch(r"[A-ZĐÀ-Ỹ][A-ZĐÀ-Ỹ0-9_-]{1,20}", body):
                    continue
                lowered = body.lower()
                if not any(marker in lowered for marker in negative_markers + positive_markers):
                    continue
                candidates.append((body, item))

        if not candidates:
            return None

        body, _ = max(
            candidates,
            key=lambda value: (
                len(query_tokens & self._tokens(value[0])),
                float(value[1].get("score", 0.0) or 0.0),
            ),
        )
        lowered = body.lower()

        display = self._display_speaker(subject)
        if any(marker in lowered for marker in negative_markers):
            return f"Không. {display} không đồng ý; {display} nói: {body}"
        if any(marker in lowered for marker in positive_markers):
            return f"Có. {display} đồng ý; {display} nói: {body}"
        return None

    @staticmethod
    def _requested_item_number(query: str) -> int | None:
        lowered = query.lower()
        match = re.search(r"\bsố\s*(\d{1,3})\b", lowered)
        if match is None:
            match = re.search(
                r"\b(?:câu(?:\s+hỏi)?|mục|bài)\s*(?:lý\s+thuyết\s*)?(\d{1,3})\b(?![-‑–‐]\s*hop)",
                lowered,
            )
        return int(match.group(1)) if match else None

    @staticmethod
    def _numbered_items(text: str) -> list[tuple[int, str]]:
        normalized = re.sub(r"\s+", " ", text).strip()
        matches = list(re.finditer(r"(?<!\w)(\d{1,3})\.\s+", normalized))
        items: list[tuple[int, str]] = []
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(normalized)
            items.append((int(match.group(1)), normalized[match.start() : end].strip()))
        return items

    @classmethod
    def _candidate_spans(cls, text: str) -> list[str]:
        numbered = [content for _, content in cls._numbered_items(text)]
        if numbered:
            return numbered

        normalized = re.sub(r"\s+", " ", text).strip()
        if not normalized:
            return []
        sentences = [
            part.strip()
            for part in re.split(r"(?<=[.!?])\s+", normalized)
            if part.strip()
        ]
        return sentences or [normalized]

    @staticmethod
    def _compound_clauses(query: str) -> list[str]:
        return compound_clauses(query)

    @staticmethod
    def _prefers_explicit_baseline_endpoints(query: str) -> bool:
        lowered_query = query.casefold()
        has_baseline = any(
            phrase in lowered_query
            for phrase in ("tra cứu từ khóa", "tìm kiếm từ khóa", "baseline")
        )
        asks_for_support = any(
            phrase in lowered_query
            for phrase in ("kết quả", "thực nghiệm", "bằng chứng", "hỗ trợ", "empirical", "evidence", "support")
        )
        asks_for_delta = any(
            phrase in lowered_query
            for phrase in ("bao nhiêu điểm", "chênh lệch", "difference", "higher by", "lower by")
        )
        return has_baseline and asks_for_support and not asks_for_delta

    @classmethod
    def _has_explicit_baseline_endpoint_pair(cls, query: str, span: str) -> bool:
        if not cls._prefers_explicit_baseline_endpoints(query):
            return False

        lowered_span = span.casefold()
        if not re.search(r"(?:trong khi|so với|versus|\bvs\.?\b|compared (?:with|to))", lowered_span):
            return False

        baseline = r"(?:tra cứu từ khóa|tìm kiếm từ khóa|baseline)"
        percent = r"\d[\d.,]*\s*%"
        baseline_endpoint = re.search(
            rf"{baseline}\s*(?:chỉ\s+)?(?:đạt|là|ở\s+mức|at|=|:)?\s*"
            rf"(?:khoảng|xấp\s*xỉ|approximately|about)?\s*{percent}",
            lowered_span,
        ) or re.search(
            rf"{percent}\s*(?:của|cho|for)\s+{baseline}",
            lowered_span,
        )
        if baseline_endpoint is None:
            return False

        percentages = list(re.finditer(percent, lowered_span))
        if len(percentages) < 2:
            return False
        return any(
            match.end() <= baseline_endpoint.start() or match.start() >= baseline_endpoint.end()
            for match in percentages
        )

    @classmethod
    def _compress_explicit_baseline_endpoint_pair(cls, query: str, span: str) -> str:
        if not cls._has_explicit_baseline_endpoint_pair(query, span):
            return span

        lowered_span = span.casefold()
        baseline = r"(?P<label>tra cứu từ khóa|tìm kiếm từ khóa|baseline)"
        percent = r"(?P<value>\d[\d.,]*\s*%)"
        endpoint = re.search(
            rf"{baseline}\s*(?:chỉ\s+)?(?:đạt|là|ở\s+mức|at|=|:)?\s*"
            rf"(?:khoảng|xấp\s*xỉ|approximately|about)?\s*{percent}",
            lowered_span,
        ) or re.search(
            rf"{percent}\s*(?:của|cho|for)\s+{baseline}",
            lowered_span,
        )
        if endpoint is None:
            return span

        baseline_value = re.sub(r"\s+", "", endpoint.group("value"))
        baseline_label = endpoint.group("label")
        raw_percent = r"\d[\d.,]*\s*%"
        other_percentages = [
            match
            for match in re.finditer(raw_percent, lowered_span)
            if match.end() <= endpoint.start() or match.start() >= endpoint.end()
        ]
        if not other_percentages:
            return span

        primary_value = ""
        comparator_pattern = r"(?:trong khi|so với|versus|\bvs\.?\b|compared (?:with|to))"
        comparators = list(re.finditer(comparator_pattern, lowered_span[: endpoint.start()]))
        if comparators:
            comparator = comparators[-1]
            prefix = lowered_span[: comparator.start()]
            boundaries = list(re.finditer(r"[.!?;]\s*", prefix))
            clause_start = boundaries[-1].end() if boundaries else 0
            left_clause = lowered_span[clause_start : comparator.start()]

            subject_markers = list(
                re.finditer(
                    r"\b(?:kg|hệ thống|phương pháp|mô hình|system|method|model)\b",
                    left_clause,
                )
            )
            metric_region = left_clause[subject_markers[-1].end() :] if subject_markers else left_clause
            left_percentages = list(re.finditer(raw_percent, metric_region))
            if left_percentages:
                primary_value = re.sub(r"\s+", "", left_percentages[0].group(0))

        if not primary_value:
            before_endpoint = [match for match in other_percentages if match.end() <= endpoint.start()]
            primary = before_endpoint[-1] if before_endpoint else other_percentages[0]
            primary_value = re.sub(r"\s+", "", primary.group(0))
        subject = "KG" if re.search(r"\bKG\b", span, flags=re.IGNORECASE) else "Phương pháp được đánh giá"
        return f"{subject} đạt {primary_value} so với {baseline_value} của {baseline_label}."

    @staticmethod
    def _claim_selection_bonus(query: str, span: str) -> float:
        lowered_query = query.casefold()
        lowered_span = span.casefold()
        bonus = 0.0

        # For compound questions, each clause needs its own *kind* of answer.
        # Shared terms such as "nhận diện" should not make a numeric result
        # about hop depth outrank an explicit explanation of an error.
        asks_for_basis = bool(re.search(
            r"(?:dựa\s+(?:vào|trên)\s+(?:điều\s+)?gì|"
            r"based\s+on\s+what|what\s+does\s+.+\s+rely\s+on)",
            lowered_query,
        ))
        if asks_for_basis:
            # A sentence about a *different* method can share "phương pháp"
            # and "dựa trên" with the question. Keep named identifiers tied
            # to their own supporting claim, even when that claim is a short
            # note in another PDF block rather than the highest-ranked page.
            identifiers = re.findall(
                r"(?<!\w)(?:[A-Z]{2,}[A-Z0-9]*|"
                r"[A-Z][a-z]+[-‐‑–][A-Z][A-Za-z]+)(?!\w)",
                query,
            )
            if identifiers:
                canonical_span = re.sub(r"[‐‑–]", "-", lowered_span)
                matching_identifiers = sum(
                    re.sub(r"[‐‑–]", "-", name.casefold()) in canonical_span
                    for name in identifiers
                )
                bonus += 1.5 if matching_identifiers else -2.0
            if re.search(
                r"(?:dựa\s+(?:vào|trên)|phụ\s+thuộc\s+vào|"
                r"sử\s+dụng|based\s+on|relies?\s+on|uses?)",
                lowered_span,
            ):
                bonus += 1.6
            if re.search(
                r"(?:\blỗi\s+(?:nhận\s+diện|nhận\s+dạng|thực\s+thể|"
                r"trích\s+xuất)|\b(?:errors?|failures?)\b)",
                lowered_span,
            ):
                # Penalize discussion of recognition failures, not incidental
                # examples such as "lỗi chính tả" in a method dependency note.
                # The latter directly answers which resource a method relies on.
                bonus -= 2.5

        asks_for_cause = bool(re.search(
            r"(?:nguyên\s+nhân|lý\s+do|tại\s+sao|vì\s+sao|"
            r"why|root\s+cause|reason\s+for|cause\s+of)",
            lowered_query,
        ))
        if asks_for_cause:
            if re.search(
                r"(?:\bdo\b|\bvì\b|\bbởi\b|khiến|gây\s+ra|"
                r"dẫn\s+(?:đến|tới)|because|caused\s+by|due\s+to)",
                lowered_span,
            ):
                bonus += 0.8
            if any(term in lowered_span for term in ("nguyên nhân", "lỗi", "cause", "error")):
                bonus += 1.3
            if not re.search(r"\bhop\b", lowered_query) and re.search(
                r"\b\d+\s*[-‑–‐]?\s*hop\b", lowered_span
            ):
                bonus -= 1.1

        if (
            ('lĩnh vực' in lowered_query or 'trụ cột' in lowered_query)
            and ('trọng tâm' in lowered_query or 'định hướng' in lowered_query or 'trụ cột' in lowered_query)
            and ('trụ cột' in lowered_span or 'lĩnh vực' in lowered_span or 'pillars' in lowered_span)
            and re.search(r'(?:trụ cột|lĩnh vực|pillars)[^:]{0,45}:\s*[^,;]+[,;][^.;]+(?:và|and)\s+', lowered_span)
        ):
            bonus += 3.0

        query_words = re.findall(r"\w+", lowered_query, flags=re.UNICODE)
        span_words = re.findall(r"\w+", lowered_span, flags=re.UNICODE)
        interrogatives = {"nào", "gì", "ai", "which", "what", "who", "where", "how"}
        interrogative_positions = [
            index for index, word in enumerate(query_words) if word in interrogatives
        ]
        answer_relation_words = (
            query_words[interrogative_positions[-1] + 1 :]
            if interrogative_positions
            else []
        )
        wanted = focus_tokens(query)
        for width in range(min(5, len(answer_relation_words)), 2, -1):
            query_phrases = {
                tuple(answer_relation_words[index : index + width])
                for index in range(len(answer_relation_words) - width + 1)
                if sum(
                    word in wanted
                    for word in answer_relation_words[index : index + width]
                ) >= 2
            }
            if query_phrases and any(
                tuple(span_words[index : index + width]) in query_phrases
                for index in range(len(span_words) - width + 1)
            ):
                bonus += 0.3 + 0.05 * (width - 3)
                break

        numeric_values = re.findall(r"\b\d[\d.,]*%?\b", span)
        if numeric_values and any(
            phrase in lowered_query
            for phrase in ("kết quả", "thực nghiệm", "hiệu năng", "thay đổi", "tăng", "giảm")
        ):
            bonus += 0.25

        if "suy luận" in lowered_query and any(
            phrase in lowered_query for phrase in ("sâu hơn", "độ sâu", "thay đổi", "tăng", "giảm")
        ):
            hop_markers = set(re.findall(r"\b\d+\s*[-‑–‐]\s*hop\b", lowered_span))
            if len(hop_markers) >= 2:
                bonus += 0.65
            if any(phrase in lowered_span for phrase in ("theo độ sâu", "lần lượt", "tăng", "giảm")):
                bonus += 0.25

        if any(phrase in lowered_query for phrase in ("tra cứu từ khóa", "tìm kiếm từ khóa", "baseline")):
            if numeric_values and any(
                phrase in lowered_span for phrase in ("tra cứu từ khóa", "tìm kiếm từ khóa", "baseline")
            ):
                bonus += 0.35

        return bonus

    def _extract_numbered_item(
        self,
        query: str,
        evidence: list[dict[str, Any]],
        number: int,
    ) -> str | None:
        query_tokens = self._tokens(query)
        matches: list[tuple[float, int, str]] = []
        for evidence_rank, item in enumerate(evidence):
            base_score = float(item.get("score", 0.0) or 0.0)
            for item_number, content in self._numbered_items(item.get("content", "")):
                if item_number != number:
                    continue
                content_tokens = self._tokens(content)
                lexical_overlap = len(query_tokens & content_tokens) / max(len(query_tokens), 1)
                matches.append((base_score + 0.2 * lexical_overlap, -evidence_rank, content))

        if not matches:
            return None
        matches.sort(reverse=True)
        return matches[0][2]

    @classmethod
    def _unrelated_date_header(cls, query: str, span: str) -> bool:
        # A short running header with a date can match an incidental acronym.
        # Keep headers available for date and location questions.
        if cls._asks_for_locator(query) or cls._tokens(query) & {'date', 'ngày', 'tháng', 'when'}:
            return False
        query_words = focus_tokens(query)
        span_words = focus_tokens(span)
        has_date = re.search(r'\b\d{1,2}[-/.\u00ad]\d{1,2}[-/.\u00ad](?:19|20)\d{2}\b', span)
        return bool(has_date and len(span_words) <= 2 and len(query_words) >= 3
                    and len(query_words & span_words) <= 1)

    def _best_matching_span_candidate(
        self,
        query: str,
        evidence: list[dict[str, Any]],
    ) -> tuple[str, str] | None:
        query_tokens = focus_tokens(query)
        if not query_tokens:
            return None

        matches: list[tuple[int, float, int, str, str]] = []
        for evidence_rank, item in enumerate(evidence):
            base_score = float(item.get("score", 0.0) or 0.0)
            source_text = item.get("content", "") or item.get("caption", "")
            for span in self._candidate_spans(source_text):
                if not span_matches_constraints(query, span, item) or self._unrelated_date_header(query, span):
                    continue
                span_tokens = self._tokens(span)
                overlap_count = len(query_tokens & span_tokens)
                if overlap_count == 0:
                    continue
                query_coverage = overlap_count / len(query_tokens)
                span_precision = overlap_count / max(len(span_tokens), 1)
                score = 2.0 * query_coverage + 0.5 * span_precision + 0.1 * base_score
                score += 2.0 * selection_bonus(query, {**item, 'content': span})
                score += self._claim_selection_bonus(query, span)
                explicit_pair = int(self._has_explicit_baseline_endpoint_pair(query, span))
                matches.append((explicit_pair, score, -evidence_rank, item['evidence_id'], span))

        if not matches:
            return None
        matches.sort(reverse=True)
        return matches[0][3], matches[0][4]

    def _best_matching_span(
        self,
        query: str,
        evidence: list[dict[str, Any]],
    ) -> str | None:
        candidate = self._best_matching_span_candidate(query, evidence)
        return candidate[1] if candidate else None

    @staticmethod
    def _trim_compound_claim_span(query: str, span: str) -> str:
        normalized = re.sub(r"\s+", " ", span).strip()
        if not normalized:
            return normalized

        compressed = GroundedAnswerGenerator._compress_explicit_baseline_endpoint_pair(query, normalized)
        if compressed != normalized:
            return compressed

        # Explanatory/applicability tails are useful context, but they usually lower
        # answer precision once the requested quantitative claim is already present.
        normalized = re.split(
            r",\s*(?:qua\s+đó|từ\s+đó|do\s+đó|phản\s+ánh)\b",
            normalized,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].rstrip(" ,;")

        lowered_query = query.casefold()
        metric_phrases = (
            "độ chính xác",
            "precision",
            "recall",
            "thời gian",
            "latency",
            "vram",
        )
        conjunctions = list(re.finditer(r",?\s+và\s+", normalized, flags=re.IGNORECASE))
        for match in reversed(conjunctions):
            tail = normalized[match.end() :].lstrip()
            lowered_tail = tail.casefold()
            unrelated_metric = next(
                (
                    metric
                    for metric in metric_phrases
                    if lowered_tail.startswith(metric) and metric not in lowered_query
                ),
                None,
            )
            if unrelated_metric:
                normalized = normalized[: match.start()].rstrip(" ,;")

        if normalized and normalized[-1] not in ".!?":
            normalized += "."
        return normalized

    def _compound_answer(
        self,
        query: str,
        evidence: list[dict[str, Any]],
    ) -> tuple[str, list[str], list[dict[str, Any]], dict[str, Any] | list[dict[str, Any]] | None, bool] | None:
        clauses = self._compound_clauses(query)
        if not clauses:
            return None

        selected: list[tuple[str, str]] = []
        selected_cells: list[dict[str, Any]] = []
        calculations: list[dict[str, Any]] = []
        used_calculation = False
        for clause in clauses:
            calculated = (
                select_percentage_point_difference(clause, evidence)
                or select_table_growth(clause, evidence)
            )
            if calculated is not None:
                answer, evidence_id, cells, calculation = calculated
                selected.append((evidence_id, answer))
                selected_cells.extend(cells)
                if isinstance(calculation, list):
                    calculations.extend(calculation)
                else:
                    calculations.append(calculation)
                used_calculation = True
                continue
            candidate = self._best_matching_span_candidate(clause, evidence)
            if candidate is None:
                return None
            evidence_id, span = candidate
            if clauses == coordinated_action_clauses(query) and not action_clause_supported(clause, span):
                return None
            selected.append((evidence_id, self._trim_compound_claim_span(clause, span)))

        spans: list[str] = []
        evidence_ids: list[str] = []
        for evidence_id, span in selected:
            if span not in spans:
                spans.append(span)
            if evidence_id not in evidence_ids:
                evidence_ids.append(evidence_id)
        unique_cells = []
        seen_cells = set()
        for cell in selected_cells:
            key = (cell.get('evidence_id'), cell.get('row_index'), cell.get('column_index'))
            if key in seen_cells:
                continue
            seen_cells.add(key)
            unique_cells.append(cell)
        calculation_metadata = None
        if len(calculations) == 1:
            calculation_metadata = calculations[0]
        elif calculations:
            calculation_metadata = calculations
        return " ".join(spans), evidence_ids, unique_cells, calculation_metadata, used_calculation

    @staticmethod
    def _asks_for_answer(query: str) -> bool:
        lowered = query.lower()
        return "đáp án" in lowered or "answer" in lowered or "trả lời đúng" in lowered

    @staticmethod
    def _contains_explicit_answer(text: str) -> bool:
        return bool(
            re.search(
                r"\b(?:đáp\s+án|answer|correct\s+answer)\s*[:\-]",
                text,
                flags=re.IGNORECASE,
            )
        )

    @staticmethod
    def _table_footnote(query, evidence, table_id, selected_cells):
        """Match a requested note to the selected row's explicit marker."""
        if not re.search(r"\b(?:chú thích|footnote)\b", query, re.I):
            return None
        table = next((item for item in evidence if item.get('evidence_id') == table_id), None)
        if table is None:
            return None
        markers = {
            match.group(0)
            for cell in selected_cells
            for match in re.finditer(r"\(\*+\d*\)", str(cell.get('label', '')))
        }
        if len(markers) != 1:
            return None
        marker = re.escape(next(iter(markers)))
        note_pattern = re.compile(r"^\s*(?:chú thích|footnote|note)?\s*" + marker + r"\s*[:.]?\s*\S", re.I)
        notes = {}
        for item in evidence:
            if (item.get('type') != 'text' or item.get('page') != table.get('page')
                    or item.get('document_id') != table.get('document_id')):
                continue
            content = str(item.get('content', '')).strip()
            if item.get('evidence_id') and note_pattern.match(content):
                notes.setdefault(content, item['evidence_id'])
        if len(notes) == 1:
            return next(iter(notes.items()))
        return None

    @staticmethod
    def _answer_matches_requested_shape(query: str, answer: str) -> bool:
        lowered_query = query.casefold()
        lowered_answer = answer.casefold()

        asks_formula = any(
            hint in lowered_query
            for hint in ("công thức", "formula", "phương trình", "equation")
        )
        if asks_formula and not (
            re.search(r"[=≈≃]", answer)
            and re.search(r"[+\-*/×÷]", answer)
        ):
            return False

        asks_percentage = any(
            hint in lowered_query for hint in ("phần trăm", "percent", "%")
        )
        if asks_percentage and not (
            re.search(r"\d(?:[\d.,]*\d)?\s*%", answer)
            or re.search(r"\d(?:[\d.,]*\d)?\s*(?:phần\s*trăm|percent)", lowered_answer)
        ):
            return False

        asks_billion_vnd = any(
            hint in lowered_query for hint in ("tỷ vnđ", "tỷ vnd", "tỷ đồng")
        )
        if asks_billion_vnd and not (
            re.search(r"\d", answer)
            and any(unit in lowered_answer for unit in ("tỷ", "vnđ", "vnd"))
        ):
            return False

        return True

    def generate(self, query: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
        pages = sorted({item.get("page") for item in evidence if item.get("page") is not None})
        answer = ""
        answer_ids = []
        selected_cells = []
        calculation = None
        compound_answer = None
        missing_matrix_data = []
        matrix_requested, matrix_answer = matrix_lookup(query, evidence)
        if matrix_answer:
            answer, evidence_id, selected_cells = matrix_answer
            answer_ids = [evidence_id]
            missing_matrix_data = matrix_missing_requests(query, selected_cells)
            if missing_matrix_data:
                answer += " Bảng thiếu " + ", ".join(missing_matrix_data) + " cho phần còn lại của câu hỏi."
        elif matrix_requested:
            return {"answer": "Tài liệu chưa cung cấp đủ bằng chứng cho các ô bảng được hỏi.",
                    "grounding_status": "unsupported", "pages": [], "evidence": [],
                    "metadata": {"query": query, "generator": "offline-template",
                                 "answer_evidence_ids": [], "selected_cells": []}}
        enumeration = (self._enumerated_components(query, evidence)
                       or self._three_tier_response_route(query, evidence)
                       or self._enumerated_pillars(query, evidence))
        if not answer and enumeration:
            answer, answer_ids = enumeration
        elif not answer:
            narrative_fact = (self._split_emissions_fact(query, evidence)
                              or self._financial_narrative_fact(query, evidence))
            if narrative_fact:
                answer, answer_ids = narrative_fact
        if not answer:
            answer = self._answer_yes_no_from_dialogue(query, evidence) or ""
        if not answer:
            answer = self._answer_who_from_dialogue(query, evidence) or ""

        item_number = self._requested_item_number(query)
        if not answer and item_number is not None:
            answer = self._extract_numbered_item(query, evidence, item_number) or ""
            if answer and self._asks_for_answer(query) and not self._contains_explicit_answer(answer):
                answer = f"{answer} Tài liệu không cung cấp đáp án cho câu hỏi này trong bằng chứng đã truy xuất."

        if (
            not answer
            and evidence
            and evidence[0].get("level") == "item"
            and self._asks_for_locator(query)
        ):
            answer = str(evidence[0].get("content", "")).strip()

        if not answer:
            compound_answer = self._compound_answer(query, evidence)
            if compound_answer and compound_answer[4]:
                answer, answer_ids, selected_cells, calculation, _ = compound_answer

        if not answer:
            calculated_answer = (
                select_percentage_point_difference(query, evidence)
                or select_table_growth(query, evidence)
            )
            if calculated_answer:
                answer, evidence_id, selected_cells, calculation = calculated_answer
                answer_ids = list(dict.fromkeys(cell['evidence_id'] for cell in selected_cells)) or [evidence_id]

        if not answer:
            table_answer = (select_entity_percentage_cells(query, evidence)
                            or select_year_cells(query, evidence)
                            or select_year_row(query, evidence)
                            or select_metric_row(query, evidence))
            if table_answer:
                answer, evidence_id, selected_cells = table_answer
                answer_ids = [evidence_id]
                footnote = self._table_footnote(query, evidence, evidence_id, selected_cells)
                if footnote:
                    note_text, note_id = footnote
                    answer = f"{answer} {note_text}"
                    answer_ids.append(note_id)

        if not answer:
            if compound_answer:
                answer, answer_ids, selected_cells, calculation, _ = compound_answer

        if not answer and not entity_percentage_request(query):
            answer = self._best_matching_span(query, evidence) or ""
            if answer:
                answer_ids = [item['evidence_id'] for item in evidence
                              if answer in self._candidate_spans(item.get('content', '') or item.get('caption', ''))][:1]

        if not answer and not entity_percentage_request(query):
            wanted = focus_tokens(query)
            snippets = []
            for item in evidence[:3]:
                snippet = (item.get("content", "") or item.get("caption", "")).strip()
                if not wanted & focus_tokens(snippet):
                    continue
                if not span_matches_constraints(query, snippet, item) or self._unrelated_date_header(query, snippet):
                    continue
                snippets.append(snippet)
                answer_ids.append(item['evidence_id'])
            answer = " ".join(snippets)

        if answer and not self._answer_matches_requested_shape(query, answer):
            answer = ""
            answer_ids = []
            selected_cells = []
            calculation = None

        # Cite the pages that support the selected answer. Retrieval often
        # includes distractor pages for similarly named companies or metrics.
        if answer_ids:
            selected_ids = set(answer_ids)
            answer_pages = sorted({
                item["page"] for item in evidence
                if item.get("evidence_id") in selected_ids and item.get("page") is not None
            })
            if answer_pages:
                pages = answer_pages

        metadata = {"query": query, "generator": "offline-template",
                    "answer_evidence_ids": answer_ids, "selected_cells": selected_cells}
        if answer and missing_matrix_data:
            metadata["synthesis"] = {"version": 1, "status": "partial", "requirements": [], "facts": [],
                                     "calculations": [], "claims": []}
        if calculation is not None:
            metadata["calculation"] = calculation
        return {
            "answer": answer or "Chưa tìm thấy bằng chứng phù hợp trong tài liệu.",
            "grounding_status": "grounded" if answer else "unsupported",
            "pages": pages,
            "evidence": evidence,
            "metadata": metadata,
        }
