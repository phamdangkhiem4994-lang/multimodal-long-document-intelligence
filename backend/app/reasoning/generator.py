from __future__ import annotations

import re
from typing import Any
from .answer_selection import focus_tokens, selection_bonus, select_year_cells, select_metric_row, span_matches_constraints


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

    def _best_matching_span(
        self,
        query: str,
        evidence: list[dict[str, Any]],
    ) -> str | None:
        query_tokens = focus_tokens(query)
        if not query_tokens:
            return None

        matches: list[tuple[float, int, str]] = []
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
                matches.append((score, -evidence_rank, span))

        if not matches:
            return None
        matches.sort(reverse=True)
        return matches[0][2]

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
            table_answer = select_year_cells(query, evidence) or select_metric_row(query, evidence)
            if table_answer:
                answer, evidence_id, selected_cells = table_answer
                answer_ids = [evidence_id]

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

        return {
            "answer": answer or "Chưa tìm thấy bằng chứng phù hợp trong tài liệu.",
            "grounding_status": "grounded" if answer else "unsupported",
            "pages": pages,
            "evidence": evidence,
            "metadata": {"query": query, "generator": "offline-template",
                         "answer_evidence_ids": answer_ids, "selected_cells": selected_cells},
        }
