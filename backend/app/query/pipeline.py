from __future__ import annotations

from app.reasoning.generator import GroundedAnswerGenerator
from app.reasoning.pipeline import ReasoningPipeline
from app.retrieval.service import HybridRetrievalService


class QueryPipeline:
    def __init__(self, retriever: HybridRetrievalService) -> None:
        self.retriever = retriever
        self.reasoning = ReasoningPipeline()
        self.generator = GroundedAnswerGenerator()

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
        context = self.reasoning.prepare_answer_context(expanded, seed_ids, claims or [])
        answer = self.generator.generate(question, context["evidence"])
        answer["claims"] = context["claims"]
        answer["metadata"].update({"retrieval": retrieval.metadata})
        return answer
