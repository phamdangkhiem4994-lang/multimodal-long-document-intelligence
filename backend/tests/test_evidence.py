from app.evidence.pipeline import expand_and_rank_evidence
from app.verification.claims import ClaimVerifier


def test_evidence_expansion_changes_candidate_context():
    evidence = [
        {"evidence_id": "a", "type": "table", "related_evidence_ids": ["b"]},
        {"evidence_id": "b", "type": "text"},
    ]
    assert {x["evidence_id"] for x in expand_and_rank_evidence(evidence, ["a"])} == {"a", "b"}


def test_claim_verification_requires_grounding():
    result = ClaimVerifier().verify([{"claim_id": "c1", "evidence_ids": ["x"]}], {"x"})[0]
    assert result["status"] == "supported"
