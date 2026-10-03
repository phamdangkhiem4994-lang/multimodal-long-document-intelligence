from fastapi.testclient import TestClient

from app.api.main import app


def test_reasoning_endpoint_returns_grounded_context():
    response = TestClient(app).post(
        "/reasoning",
        json={
            "evidence": [
                {"evidence_id": "root", "related_evidence_ids": ["support"]},
                {"evidence_id": "support"},
            ],
            "seed_ids": ["root"],
            "claims": [{"claim_id": "c1", "evidence_ids": ["support"]}],
        },
    )

    assert response.status_code == 200
    assert response.json()["claims"][0]["status"] == "supported"
