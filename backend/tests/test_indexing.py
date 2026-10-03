from app.indexing.indexer import HierarchicalIndexer
from app.indexing.text_embeddings import SentenceTransformerTextEmbedder
from app.indexing.vector_store import NumpyVectorStore


def test_hierarchical_index_keeps_element_search():
    indexer = HierarchicalIndexer()
    result = indexer.index(
        {
            "document_id": "doc1",
            "sections": [{"id": "results"}],
            "elements": [{"element_id": "e1", "content": "Revenue increased"}],
        }
    )

    assert result["indexed"] is True
    assert indexer.search_text("revenue")[0]["id"] == "e1"


def test_vector_store_returns_similar_items():
    store = NumpyVectorStore()
    store.add("a", [1, 0])
    store.add("b", [0, 1])
    assert store.search([1, 0])[0]["id"] == "a"


class TinyEmbedder:
    def encode(self, text: str) -> list[float]:
        lowered = text.lower()
        return [float("revenue" in lowered), float("method" in lowered)]


def test_index_round_trip_preserves_lexical_dense_and_metadata(tmp_path):
    indexer = HierarchicalIndexer(embedder=TinyEmbedder())
    indexer.index(
        {
            "document_id": "doc1",
            "elements": [
                {
                    "element_id": "e1",
                    "content": "Revenue increased",
                    "page": 3,
                    "bbox": {"x0": 1, "y0": 2, "x1": 3, "y1": 4},
                }
            ],
        }
    )
    path = tmp_path / "index.json"
    indexer.save(path)

    restored = HierarchicalIndexer.load(path, embedder=TinyEmbedder())

    assert restored.search_text("revenue")[0]["page"] == 3
    assert restored.search_vector("revenue")[0]["id"] == "e1"
    assert restored.search_vector("revenue")[0]["bbox"]["x0"] == 1


def test_sentence_transformer_embedder_loads_only_from_local_path(tmp_path):
    calls = []

    class FakeModel:
        def encode(self, text, **kwargs):
            assert kwargs["convert_to_numpy"] is True
            assert kwargs["normalize_embeddings"] is True
            return [0.25, 0.75]

    def factory(path, **kwargs):
        calls.append((path, kwargs))
        return FakeModel()

    embedder = SentenceTransformerTextEmbedder(
        tmp_path,
        device="cpu",
        model_factory=factory,
    )

    assert embedder.encode("doanh thu") == [0.25, 0.75]
    assert calls == [
        (
            str(tmp_path),
            {
                "device": "cpu",
                "local_files_only": True,
                "trust_remote_code": False,
            },
        )
    ]
