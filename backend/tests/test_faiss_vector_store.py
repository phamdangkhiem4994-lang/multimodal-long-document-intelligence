import sys

import numpy as np
import pytest

pytest.importorskip("faiss")

from app.indexing.indexer import HierarchicalIndexer
from app.evaluation.vector_store_benchmark import compare_vector_stores
from app.indexing.vector_store import FaissVectorStore, create_vector_store


def test_faiss_matches_cosine_ranking_and_handles_zero_vectors():
    store = FaissVectorStore()
    store.add("off", [0.0, 1.0])
    store.add("best", [2.0, 0.0])
    store.add("zero", [0.0, 0.0])
    store.add("second", [0.8, 0.6])

    assert [hit["id"] for hit in store.search([1.0, 0.0], k=4)] == [
        "best", "second", "off", "zero"
    ]
    assert store.search([1.0, 0.0], k=1)[0]["score"] == pytest.approx(1.0)
    assert [hit["id"] for hit in store.search([0.0, 0.0])] == [
        "off", "best", "zero", "second"
    ]
    assert store.search([1.0, 0.0], k=0) == []


def test_faiss_upsert_and_dimension_validation():
    store = FaissVectorStore()
    store.add("first", [1, 0])
    store.add("next", [0, 1])
    store.add("first", [0, 2])

    assert len(store.vectors) == 2
    assert [hit["id"] for hit in store.search([0, 1], k=2)] == ["first", "next"]
    with pytest.raises(ValueError, match="dimension"):
        store.add("bad", [1, 2, 3])
    with pytest.raises(ValueError, match="dimension"):
        store.search([1, 2, 3])


def test_faiss_large_tied_top_k_matches_numpy_after_upsert():
    numpy_store = create_vector_store("numpy")
    faiss_store = create_vector_store("faiss")
    for index in range(150):
        for store in (numpy_store, faiss_store):
            store.add(str(index), [1.0, 0.0])
    for store in (numpy_store, faiss_store):
        store.add("0", [1.0, 0.0])

    expected = numpy_store.search([1.0, 0.0], k=5)
    actual = faiss_store.search([1.0, 0.0], k=5)
    assert [hit["id"] for hit in actual] == [hit["id"] for hit in expected]


def test_faiss_provider_rejects_unknown_and_reports_missing_library(monkeypatch):
    assert isinstance(create_vector_store("faiss"), FaissVectorStore)
    with pytest.raises(ValueError, match="vector store"):
        create_vector_store("invalid")
    monkeypatch.setitem(sys.modules, "faiss", None)
    with pytest.raises(ImportError, match="faiss-cpu"):
        create_vector_store("faiss")


class _Embedder:
    identifier = "test:2d"

    def encode_document(self, text):
        return [1.0, 0.0] if "revenue" in text else [0.0, 1.0]

    def encode_query(self, text):
        return self.encode_document(text)


def test_faiss_indexer_filters_documents_and_roundtrips_with_numpy(tmp_path):
    indexer = HierarchicalIndexer(embedder=_Embedder(), vector_store_provider="faiss")
    for doc_id, page in [("one", 3), ("two", 5)]:
        indexer.index({"document_id": doc_id, "elements": [
            {"element_id": "revenue", "content": "revenue", "page": page,
             "bbox": {"x0": 1, "y0": 2, "x1": 3, "y1": 4}},
            {"element_id": "method", "content": "method", "page": page + 1},
        ]})

    hits = indexer.search_vector("revenue", k=2, document_id="two")
    assert [hit["id"] for hit in hits] == ["revenue", "method"]
    assert hits[0]["page"] == 5
    assert hits[0]["bbox"]["x0"] == 1

    file = tmp_path / "index.json"
    indexer.save(file)
    for provider in ("faiss", "numpy"):
        restored = HierarchicalIndexer.load(
            file, embedder=_Embedder(), vector_store_provider=provider
        )
        assert [hit["id"] for hit in restored.search_vector("revenue", 2, "two")] == [
            "revenue", "method"
        ]
        assert restored.search_text("revenue", 1, "two")[0]["page"] == 5


def test_faiss_scores_match_numpy_on_nonzero_random_vectors():
    numpy_store = create_vector_store("numpy")
    faiss_store = create_vector_store("faiss")
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(64, 16))
    for idx, vector in enumerate(vectors):
        numpy_store.add(str(idx), vector.tolist())
        faiss_store.add(str(idx), vector.tolist())
    for query in rng.normal(size=(6, 16)):
        expected = numpy_store.search(query.tolist(), 8)
        actual = faiss_store.search(query.tolist(), 8)
        assert [hit["id"] for hit in actual] == [hit["id"] for hit in expected]
        assert [hit["score"] for hit in actual] == pytest.approx(
            [hit["score"] for hit in expected], abs=1e-6
        )


def test_vector_store_benchmark_reports_exact_recall():
    result = compare_vector_stores(items=40, dimensions=8, queries=4, k=3)
    assert result["agreement"]["mean_recall_at_k"] == 1.0
    assert result["agreement"]["top1_agreement"] == 1.0
    for backend in ("numpy", "faiss"):
        assert result["providers"][backend]["search_mean_ms"] > 0
