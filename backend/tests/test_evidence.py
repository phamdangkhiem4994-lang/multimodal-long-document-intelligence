from app.evidence.pipeline import expand_and_rank_evidence
from app.verification.claims import ClaimVerifier


def test_evidence_expansion_changes_candidate_context():
    evidence = [
        {"evidence_id": "a", "type": "table", "related_evidence_ids": ["b"]},
        {"evidence_id": "b", "type": "text"},
    ]
    assert {x["evidence_id"] for x in expand_and_rank_evidence(evidence, ["a"])} == {"a", "b"}


def test_evidence_expansion_keeps_retrieved_seed_ahead_of_related_context():
    evidence = [
        {
            "evidence_id": "retrieved",
            "type": "text",
            "content": "Direct match for the question.",
            "score": 0.9,
            "related_evidence_ids": ["related"],
        },
        {
            "evidence_id": "related",
            "type": "text",
            "content": "Supporting context.",
            "score": 0.1,
        },
    ]

    ranked = expand_and_rank_evidence(evidence, ["retrieved"], hops=2)

    assert [item["evidence_id"] for item in ranked] == ["retrieved", "related"]


def test_claim_verification_requires_grounding():
    result = ClaimVerifier().verify([{"claim_id": "c1", "evidence_ids": ["x"]}], {"x"})[0]
    assert result["status"] == "supported"
