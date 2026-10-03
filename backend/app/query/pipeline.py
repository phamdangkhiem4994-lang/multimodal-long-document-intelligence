from __future__ import annotations

import re

from app.reasoning.generator import GroundedAnswerGenerator
from app.reasoning.multimodal_reasoner import (
    DisabledMultimodalReasoner,
    VISUAL_EVIDENCE_TYPES,
    has_visual_evidence,
)
from app.reasoning.pipeline import ReasoningPipeline
from app.retrieval.service import HybridRetrievalService


class QueryPipeline:
    _TEXT_SUPPORT_STOPWORDS = {
        "ở", "trang", "page", "tình", "huống", "có", "hay", "không",
        "ai", "bao", "nhiêu", "theo", "trong", "với", "là", "và", "của",
        "the", "is", "are", "what", "who", "which", "where", "how",
    }

    def __init__(self, retriever: HybridRetrievalService, *, multimodal_reasoner=None) -> None:
        self.retriever = retriever
        self.reasoning = ReasoningPipeline()
        self.generator = GroundedAnswerGenerator()
        self.multimodal_reasoner = multimodal_reasoner or DisabledMultimodalReasoner()

    @classmethod
    def _text_support_coverage(cls, question: str, evidence: list[dict]) -> float:
        query_tokens = {
            token
            for token in re.findall(r"\w+", question.lower(), flags=re.UNICODE)
            if len(token) > 1 and token not in cls._TEXT_SUPPORT_STOPWORDS and not token.isdigit()
        }
        if not query_tokens:
            return 0.0
        text_tokens: set[str] = set()
        for item in evidence:
            if str(item.get("type", "")).lower() in VISUAL_EVIDENCE_TYPES:
                continue
            source = f"{item.get('content', '')} {item.get('caption', '')}".lower()
            text_tokens.update(re.findall(r"\w+", source, flags=re.UNICODE))
        return len(query_tokens & text_tokens) / len(query_tokens)

    def run(
        self,
        question: str,
        *,
        document_id: str | None = None,
        top_k: int = 5,
        claims: list[dict] | None = None,
    ) -> dict:
        retrieval = self.retriever.search(question, top_k=top_k, document_id=document_id)
        expanded = self.retriever.expand(retrieval.evidence)
        seed_ids = [item["evidence_id"] for item in retrieval.evidence]
        requested_pages = set()
        requested_pages_fn = getattr(self.retriever, "requested_pages", None)
        if callable(requested_pages_fn):
            requested_pages = requested_pages_fn(question)
        if requested_pages and document_id is not None:
            page_evidence = [
                item
                for item in expanded
                if int(item.get("page") or 0) in requested_pages
            ]
            if page_evidence:
                expanded = page_evidence
                page_ids = {item["evidence_id"] for item in page_evidence}
                seed_ids = [seed_id for seed_id in seed_ids if seed_id in page_ids]
        context = self.reasoning.prepare_answer_context(expanded, seed_ids, claims or [])
        answer = None
        multimodal_error = None
        text_support = self._text_support_coverage(question, context["evidence"])
        visual_intent = bool(retrieval.metadata.get("visual_intent"))
        needs_visual_reasoning = visual_intent or text_support < 0.65
        multimodal_evidence = context["evidence"]
        if needs_visual_reasoning and requested_pages and document_id is not None:
            render_fn = getattr(self.retriever, "page_render_evidence", None)
            if callable(render_fn):
                page_renders = render_fn(document_id, requested_pages)
                existing = {item["evidence_id"] for item in multimodal_evidence}
                multimodal_evidence = [
                    *[item for item in page_renders if item["evidence_id"] not in existing],
                    *multimodal_evidence,
                ]
        if (
            getattr(self.multimodal_reasoner, "enabled", False)
            and needs_visual_reasoning
            and has_visual_evidence(multimodal_evidence)
        ):
            try:
                answer = self.multimodal_reasoner.generate(question, multimodal_evidence)
            except Exception as exc:
                multimodal_error = str(exc)

        if not answer:
            answer = self.generator.generate(question, context["evidence"])
        if multimodal_error:
            answer["metadata"]["multimodal_fallback"] = multimodal_error
        answer["metadata"]["multimodal_text_support"] = round(text_support, 3)
        answer["claims"] = context["claims"]
        answer["metadata"].update({"retrieval": retrieval.metadata})
        return answer
