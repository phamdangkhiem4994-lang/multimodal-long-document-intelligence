from __future__ import annotations

import re
from typing import Any
from .answer_selection import (
    focus_tokens,
    selection_bonus,
    select_metric_row,
    select_percentage_point_difference,
    select_table_growth,
    select_year_cells,
    span_matches_constraints,
)


class GroundedAnswerGenerator:
    _DIALOGUE_PATTERN = re.compile(
        r"^\s*([A-ZĐÀ-Ỹ][A-ZĐÀ-Ỹ0-9_-]{1,20})\s+(.+?)\s*$",
        flags=re.UNICODE,
    )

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
        clauses = [
            part.strip()
            for part in re.split(
                r",\s*và\s+|;\s*(?:và\s+)?|"
                r"\s+và\s+(?=(?:[\w-]+\s+){1,3}nào\b)|"
                r"\s+and\s+(?=(?:which|what|who|where|how)\b)",
                query,
                flags=re.IGNORECASE,
            )
            if len(part.split()) >= 4
        ]
        return clauses if 1 < len(clauses) <= 3 else []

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
                if not span_matches_constraints(query, span, item):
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
                answer_ids = [evidence_id]

        if not answer:
            table_answer = select_year_cells(query, evidence) or select_metric_row(query, evidence)
            if table_answer:
                answer, evidence_id, selected_cells = table_answer
                answer_ids = [evidence_id]

        if not answer:
            if compound_answer:
                answer, answer_ids, selected_cells, calculation, _ = compound_answer

        if not answer:
            answer = self._best_matching_span(query, evidence) or ""
            if answer:
                answer_ids = [item['evidence_id'] for item in evidence
                              if answer in self._candidate_spans(item.get('content', '') or item.get('caption', ''))][:1]

        if not answer:
            snippets = [
                item.get("content", "") or item.get("caption", "")
                for item in evidence[:3]
                if span_matches_constraints(query, item.get('content', '') or item.get('caption', ''), item)
            ]
            answer = " ".join(snippets).strip()

        if answer and not self._answer_matches_requested_shape(query, answer):
            answer = ""
            answer_ids = []
            selected_cells = []
            calculation = None

        metadata = {"query": query, "generator": "offline-template",
                    "answer_evidence_ids": answer_ids, "selected_cells": selected_cells}
        if calculation is not None:
            metadata["calculation"] = calculation
        return {
            "answer": answer or "Chưa tìm thấy bằng chứng phù hợp trong tài liệu.",
            "grounding_status": "grounded" if answer else "unsupported",
            "pages": pages,
            "evidence": evidence,
            "metadata": metadata,
        }
