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


class FaissVectorStore:
    """Exact cosine search using FAISS IndexFlatIP (CPU, no model downloads).

    Keep raw vectors in the same format as NumPy so the existing JSON index
    can be loaded with either backend. Numeric FAISS IDs are process-local.
    """

    def __init__(self):
        try:
            import faiss
        except ImportError as exc:
            raise ImportError(
                "FAISS vector store requires the optional 'faiss-cpu' package"
            ) from exc
        self._faiss = faiss
        self._index = None
        self._dimension: int | None = None
        self._next_id = 0
        self._id_to_key: dict[int, str] = {}
        self._key_to_id: dict[str, int] = {}
        self.vectors: dict[str, np.ndarray] = {}

    def _vector(self, vector: list[float]) -> np.ndarray:
        values = np.asarray(vector, dtype=np.float32)
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError("Expected a finite, nonempty 1D vector")
        if self._dimension is not None and values.size != self._dimension:
            raise ValueError(f"Vector dimension mismatch: expected {self._dimension}, got {values.size}")
        return values

    @staticmethod
    def _normalized(values: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(values)
        return np.ascontiguousarray(values / norm if norm > 0 else values, dtype=np.float32).reshape(1, -1)

    def add(self, item_id: str, vector: list[float]) -> None:
        values = self._vector(vector)
        if self._index is None:
            self._dimension = int(values.size)
            self._index = self._faiss.IndexIDMap2(
                self._faiss.IndexFlatIP(self._dimension)
            )
        if item_id in self._key_to_id:
            previous_id = self._key_to_id.pop(item_id)
            self._index.remove_ids(np.asarray([previous_id], dtype=np.int64))
            del self._id_to_key[previous_id]
        numeric_id = self._next_id
        self._next_id += 1
        self._index.add_with_ids(
            self._normalized(values), np.asarray([numeric_id], dtype=np.int64)
        )
        self._key_to_id[item_id] = numeric_id
        self._id_to_key[numeric_id] = item_id
        self.vectors[item_id] = values

    def search(self, query: list[float], k: int = 5) -> list[dict]:
        if k <= 0 or self._index is None:
            return []
        values = self._vector(query)
        if not np.any(values):
            return [{"id": key, "score": 0.0} for key in list(self.vectors)[:k]]
        # Include all scores tied at the top-k boundary before breaking ties
        # in original insertion order (including entries updated via upsert).
        total = len(self.vectors)
        count = min(total, max(k, 64))
        query_vector = self._normalized(values)
        while True:
            scores, ids = self._index.search(query_vector, count)
            if count == total or scores[0][min(k, count) - 1] != scores[0][-1]:
                break
            count = min(total, count * 2)
        positions = {key: index for index, key in enumerate(self.vectors)}
        hits = [
            {"id": self._id_to_key[int(item_id)], "score": float(score)}
            for item_id, score in zip(ids[0], scores[0])
            if int(item_id) in self._id_to_key
        ]
        hits.sort(key=lambda item: (-item["score"], positions[item["id"]]))
        return hits[:k]


def create_vector_store(provider: str = "numpy") -> NumpyVectorStore | FaissVectorStore:
    name = provider.strip().lower()
    if name == "numpy":
        return NumpyVectorStore()
    if name == "faiss":
        return FaissVectorStore()
    raise ValueError(f"Unknown vector store provider: {provider!r} (expected numpy or faiss)")
