from __future__ import annotations

from typing import Any


class GroundedAnswerGenerator:
    def generate(self, query: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
        pages = sorted({item.get("page") for item in evidence if item.get("page") is not None})
        snippets = [item.get("content", "") for item in evidence[:3]]
        return {
            "answer": " ".join(snippets).strip() or "Chưa tìm thấy bằng chứng phù hợp trong tài liệu.",
            "grounding_status": "grounded" if evidence else "unsupported",
            "pages": pages,
            "evidence": evidence,
            "metadata": {"query": query, "generator": "offline-template"},
        }
