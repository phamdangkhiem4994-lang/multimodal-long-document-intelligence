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


def test_claim_verification_rejects_linked_evidence_that_contradicts_claim_content():
    evidence = [
        {
            "evidence_id": "x",
            "content": "Revenue 2025 reached 130 million USD after export demand recovered.",
        }
    ]

    result = ClaimVerifier().verify(
        [
            {
                "claim_id": "c1",
                "text": "Revenue 2025 reached 999 million USD.",
                "evidence_ids": ["x"],
            }
        ],
        evidence,
    )[0]

    assert result["status"] == "unsupported"
    assert result["evidence_ids"] == []


def test_claim_verification_rejects_explicitly_negated_relation_with_high_token_overlap():
    evidence = [
        {
            "evidence_id": "x",
            "content": (
                "Nhóm Hạ tầng được xác định trong phân tích tăng trưởng nhưng không phải "
                "tác nhân dẫn đầu."
            ),
        }
    ]

    result = ClaimVerifier().verify(
        [
            {
                "claim_id": "c1",
                "text": "Nhóm Hạ tầng được xác định là tác nhân dẫn đầu của tăng trưởng.",
                "evidence_ids": ["x"],
            }
        ],
        evidence,
    )[0]

    assert result["status"] == "unsupported"
    assert result["evidence_ids"] == []


def test_claim_verification_keeps_support_when_negation_targets_an_unrelated_clause():
    evidence = [
        {
            "evidence_id": "x",
            "content": (
                "Nhóm Hạ tầng không bị gián đoạn và được xác định là tác nhân dẫn đầu "
                "của tăng trưởng."
            ),
        }
    ]

    result = ClaimVerifier().verify(
        [
            {
                "claim_id": "c1",
                "text": "Nhóm Hạ tầng được xác định là tác nhân dẫn đầu của tăng trưởng.",
                "evidence_ids": ["x"],
            }
        ],
        evidence,
    )[0]

    assert result["status"] == "supported"
    assert result["evidence_ids"] == ["x"]


def test_claim_verification_rejects_negated_single_term_predicate():
    evidence = [
        {
            "evidence_id": "x",
            "content": "Doanh thu không tăng.",
        }
    ]

    result = ClaimVerifier().verify(
        [
            {
                "claim_id": "c1",
                "text": "Doanh thu tăng.",
                "evidence_ids": ["x"],
            }
        ],
        evidence,
    )[0]

    assert result["status"] == "unsupported"
    assert result["evidence_ids"] == []


def test_claim_verification_accepts_content_grounded_by_linked_evidence():
    evidence = [
        {
            "evidence_id": "x",
            "content": "Revenue 2025 reached 130 million USD after export demand recovered.",
        }
    ]

    result = ClaimVerifier().verify(
        [
            {
                "claim_id": "c1",
                "text": "Revenue 2025 reached 130 million USD.",
                "evidence_ids": ["x"],
            }
        ],
        evidence,
    )[0]

    assert result["status"] == "supported"
    assert result["evidence_ids"] == ["x"]
