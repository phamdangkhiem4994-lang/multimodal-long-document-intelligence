from __future__ import annotations

import numpy as np


class NumpyVectorStore:
    def __init__(self):
        self.vectors: dict[str, np.ndarray] = {}

    def add(self, item_id: str, vector: list[float]) -> None:
        self.vectors[item_id] = np.asarray(vector, dtype=float)

    def search(self, query: list[float], k: int = 5) -> list[dict]:
        q = np.asarray(query, dtype=float)
        scores = []
        for item_id, vector in self.vectors.items():
            denom = np.linalg.norm(q) * np.linalg.norm(vector)
            scores.append({"id": item_id, "score": float(np.dot(q, vector) / denom) if denom else 0.0})
        return sorted(scores, key=lambda x: x["score"], reverse=True)[:k]
