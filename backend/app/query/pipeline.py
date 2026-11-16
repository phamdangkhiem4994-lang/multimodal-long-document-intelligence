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
        enable_context_expansion: bool = False,
    ) -> dict:
        # Default path stays identical to the existing API behavior.
        if enable_context_expansion:
            retrieval = self.retriever.search_with_context(
                question,
                top_k=top_k,
                document_id=document_id,
                enable_context=True,
                radius=1,
                max_added=6,
                max_added_characters=1500,
            )
        else:
            retrieval = self.retriever.search(
                question, top_k=top_k, document_id=document_id
            )

        # Preserve the existing related-evidence and reasoning pipeline.
        expanded = self.retriever.expand(retrieval.evidence)
        seed_ids = [item["evidence_id"] for item in retrieval.evidence]
        context = self.reasoning.prepare_answer_context(expanded, seed_ids, claims or [])

        if enable_context_expansion:
            # Positional neighbors may not be reachable through related_evidence_ids.
            # Append them AFTER the existing ranked evidence; never change Top-K.
            # Keep each evidence_id at most once, regardless of expansion source.
            existing_ids = {item["evidence_id"] for item in context["evidence"]}
            additional = retrieval.metadata.get("context_expansion", {}).get(
                "context_elements", []
            )
            for item in additional:
                evidence_id = item.get("evidence_id")
                if not evidence_id or evidence_id in existing_ids:
                    continue
                if document_id is not None and item.get("document_id") != document_id:
                    continue
                if not all(
                    key in item for key in ("document_id", "page", "type", "content")
                ):
                    continue
                context["evidence"].append(dict(item))
                existing_ids.add(evidence_id)

            # Recheck claims against the evidence that the generator will receive.
            context["claims"] = self.reasoning.verifier.verify(
                claims or [], existing_ids
            )

        answer = self.generator.generate(question, context["evidence"])
        answer["claims"] = context["claims"]
        answer["metadata"].update({"retrieval": retrieval.metadata})
        return answer