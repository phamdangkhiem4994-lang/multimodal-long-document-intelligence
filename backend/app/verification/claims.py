from __future__ import annotations


class ClaimVerifier:
    def verify(self, claims: list[dict], evidence_ids: set[str]) -> list[dict]:
        results = []
        for claim in claims:
            linked = [x for x in claim.get("evidence_ids", []) if x in evidence_ids]
            results.append({
                "claim_id": claim.get("claim_id"),
                "status": "supported" if linked else "unsupported",
                "evidence_ids": linked,
            })
        return results
