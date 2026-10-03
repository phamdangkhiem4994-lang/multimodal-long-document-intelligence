from __future__ import annotations

import re
from typing import Any


class GroundedAnswerGenerator:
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
    def _requested_item_number(query: str) -> int | None:
        lowered = query.lower()
        match = re.search(r"\bsố\s*(\d{1,3})\b", lowered)
        if match is None:
            match = re.search(
                r"\b(?:câu(?:\s+hỏi)?|mục|bài)\s*(?:lý\s+thuyết\s*)?(\d{1,3})\b",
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
        query_tokens = self._tokens(query)
        if not query_tokens:
            return None

        matches: list[tuple[float, int, str]] = []
        for evidence_rank, item in enumerate(evidence):
            base_score = float(item.get("score", 0.0) or 0.0)
            source_text = item.get("content", "") or item.get("caption", "")
            for span in self._candidate_spans(source_text):
                span_tokens = self._tokens(span)
                overlap_count = len(query_tokens & span_tokens)
                if overlap_count == 0:
                    continue
                query_coverage = overlap_count / len(query_tokens)
                span_precision = overlap_count / max(len(span_tokens), 1)
                score = 2.0 * query_coverage + 0.5 * span_precision + 0.1 * base_score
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

    def generate(self, query: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
        pages = sorted({item.get("page") for item in evidence if item.get("page") is not None})
        answer = ""
        item_number = self._requested_item_number(query)
        if item_number is not None:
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
            answer = self._best_matching_span(query, evidence) or ""

        if not answer:
            snippets = [
                item.get("content", "") or item.get("caption", "")
                for item in evidence[:3]
            ]
            answer = " ".join(snippets).strip()

        return {
            "answer": answer or "Chưa tìm thấy bằng chứng phù hợp trong tài liệu.",
            "grounding_status": "grounded" if evidence else "unsupported",
            "pages": pages,
            "evidence": evidence,
            "metadata": {"query": query, "generator": "offline-template"},
        }
