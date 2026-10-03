from app.reasoning.pipeline import ReasoningPipeline


def test_reasoning_pipeline_connects_graph_and_verifier():
    result = ReasoningPipeline().prepare_answer_context(
        [
            {"evidence_id": "root", "related_evidence_ids": ["support"]},
            {"evidence_id": "support"},
        ],
        ["root"],
        [{"claim_id": "c1", "evidence_ids": ["support"]}],
    )

    assert {x["evidence_id"] for x in result["evidence"]} == {"root", "support"}
    assert result["claims"][0]["status"] == "supported"
