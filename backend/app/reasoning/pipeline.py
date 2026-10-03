from __future__ import annotations

from app.evidence.pipeline import expand_and_rank_evidence
from app.verification.claims import ClaimVerifier


class ReasoningPipeline:
    """Coordinates evidence expansion and claim grounding before answering."""

    def __init__(self) -> None:
        self.verifier = ClaimVerifier()

    def prepare_answer_context(
        self,
        evidence: list[dict],
        seed_ids: list[str],
        claims: list[dict],
    ) -> dict:
        ranked = expand_and_rank_evidence(evidence, seed_ids, hops=2)
        available_ids = {item["evidence_id"] for item in ranked}
        return {
            "evidence": ranked,
            "claims": self.verifier.verify(claims, available_ids),
        }
