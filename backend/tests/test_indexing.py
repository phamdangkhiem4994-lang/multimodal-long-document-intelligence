from app.indexing.indexer import HierarchicalIndexer
from app.indexing.text_embeddings import (
    HashingTextEmbedder,
    SentenceTransformerTextEmbedder,
    create_text_embedder,
)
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


def test_replacing_document_drops_stale_evidence_and_preserves_other_vectors():
    live = HierarchicalIndexer(embedder=TinyEmbedder())
    live.index({"document_id": "one", "elements": [{"element_id": "old", "content": "old revenue"}]})
    live.index({"document_id": "two", "elements": [{"element_id": "keep", "content": "research method"}]})
    replacement = live.with_replaced_document(
        {"document_id": "one", "elements": [{"element_id": "new", "content": "new revenue"}]}
    )
    assert live.evidence("one", "old")
    assert replacement.evidence("one", "old") is None
    assert "one:old" not in replacement.vectors.vectors
    assert replacement.search_text("new", document_id="one")[0]["evidence_id"] == "new"
    assert replacement.vectors.vectors["two:keep"].tolist() == live.vectors.vectors["two:keep"].tolist()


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


def test_legacy_native_table_units_restored_without_changing_evidence_or_vectors(tmp_path):
    import json

    label = {"element_id": "unit-label", "type": "text", "page": 1,
             "content": "Đơn vị tính: triệu VND", "provenance": ["pdf_native:block"],
             "bbox": {"x0": 20, "y0": 20, "x1": 140, "y1": 30}}
    table = {"element_id": "table", "type": "table", "page": 1,
             "content": "Revenue | 2024\nRevenue | 120", "provenance": ["pdf_native:table"],
             "bbox": {"x0": 20, "y0": 40, "x1": 200, "y1": 90},
             "metadata": {"rows": [["Metric", "2024"], ["Revenue", "120"]]}}
    other = {**table, "element_id": "other", "page": 2}
    blocker = {**label, "element_id": "blocker", "page": 2, "content": "Separate table",
               "bbox": {"x0": 20, "y0": 31, "x1": 140, "y1": 36}}
    header = {**blocker, "element_id": "header", "page": 3,
              "content": "Mã số\nTài sản\nThuyết minh\nSố cuối năm\nSố đầu năm"}
    header_table = {**table, "element_id": "header-table", "page": 3}
    currency_note = {**label, "element_id": "currency-note", "page": 4,
                     "content": "Chi tiết số lượng từng loại ngoại tệ tính theo nguyên tệ:",
                     "bbox": {"x0": 20, "y0": 5, "x1": 180, "y1": 15}}
    currency_table = {**table, "element_id": "currency-table", "page": 4}
    index = HierarchicalIndexer(embedder=TinyEmbedder())
    index.index({"document_id": "doc", "pages": [
        {"number": 1, "elements": [label, table]},
        {"number": 2, "elements": [{**label, "element_id": "unit2", "page": 2}, blocker, other]},
        {"number": 3, "elements": [{**label, "element_id": "unit3", "page": 3}, header, header_table]},
        {"number": 4, "elements": [currency_note, {**label, "element_id": "unit4", "page": 4},
                                  {**header, "element_id": "header4", "page": 4}, currency_table]},
    ]})
    index.visual_elements["doc:table"] = dict(index.elements["doc:table"])
    path = index.save(tmp_path / "legacy.json")
    before = json.loads(path.read_text(encoding="utf-8"))
    restored = HierarchicalIndexer.load(path, embedder=TinyEmbedder())
    evidence = restored.evidence("doc", "table")
    assert evidence["metadata"]["unit"] == "triệu VND"
    assert evidence["metadata"]["rows"] == table["metadata"]["rows"]
    assert evidence["bbox"] == table["bbox"]
    assert restored.visual_elements["doc:table"]["metadata"]["unit"] == "triệu VND"
    assert restored.documents["doc"]["pages"][0]["elements"][1]["metadata"]["unit"] == "triệu VND"
    assert "unit" not in restored.evidence("doc", "other")["metadata"]
    assert restored.evidence("doc", "header-table")["metadata"]["unit"] == "triệu VND"
    assert "unit" not in restored.evidence("doc", "currency-table")["metadata"]
    assert {key: vector.tolist() for key, vector in restored.vectors.vectors.items()} == before["vectors"]
    assert json.loads(path.read_text(encoding="utf-8")) == before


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


def test_sentence_transformer_embedder_supports_query_and_document_prefixes(tmp_path):
    encoded = []

    class FakeModel:
        def encode(self, text, **kwargs):
            encoded.append(text)
            return [1.0, 0.0]

    embedder = SentenceTransformerTextEmbedder(
        tmp_path,
        device="cpu",
        query_prefix="query: ",
        document_prefix="passage: ",
        model_factory=lambda *args, **kwargs: FakeModel(),
    )

    embedder.encode_document("doanh thu tăng")
    embedder.encode_query("doanh thu năm nay")

    assert encoded == ["passage: doanh thu tăng", "query: doanh thu năm nay"]


def test_sentence_transformer_batches_document_embeddings_and_preserves_prefix(tmp_path):
    import numpy as np

    calls = []

    class FakeModel:
        def encode(self, texts, **kwargs):
            calls.append((texts, kwargs))
            return np.array([[len(text), 1.0] for text in texts], dtype=float)

    embedder = SentenceTransformerTextEmbedder(
        tmp_path, document_prefix="passage: ",
        model_factory=lambda *args, **kwargs: FakeModel(),
    )
    assert embedder.encode_documents([]) == []
    result = embedder.encode_documents(["doanh thu", "lợi nhuận"])
    assert result == [[len("passage: doanh thu"), 1.0], [len("passage: lợi nhuận"), 1.0]]
    assert len(calls) == 1
    assert calls[0][0] == ["passage: doanh thu", "passage: lợi nhuận"]
    assert calls[0][1] == {"batch_size": 16, "convert_to_numpy": True, "normalize_embeddings": True}


def test_query_embedding_cache_is_bounded_and_model_local(tmp_path):
    calls = []

    class FakeModel:
        def encode(self, text, **kwargs):
            calls.append(text)
            return [1.0, 0.0]

    def create():
        return SentenceTransformerTextEmbedder(tmp_path, model_factory=lambda *a, **kw: FakeModel())

    first = create()
    first.encode_query('revenue')[0] = 99
    assert first.encode_query('revenue') == [1.0, 0.0]
    assert calls == ['revenue']
    assert create().encode_query('revenue') == [1.0, 0.0]
    assert calls == ['revenue', 'revenue']
    for i in range(64):
        first.encode_query(str(i))
    first.encode_query('revenue')
    assert calls.count('revenue') == 3


def test_indexer_batches_text_without_losing_evidence_and_reports_progress():
    class BatchEmbedder:
        def __init__(self):
            self.batches = []

        def encode_documents(self, texts):
            self.batches.append(list(texts))
            return [[1.0, float("Revenue" in value)] for value in texts]

        def encode_query(self, text):
            return [1.0, float("Revenue" in text)]

    embedder = BatchEmbedder()
    indexer = HierarchicalIndexer(embedder=embedder)
    progress = []
    document = {"document_id": "large", "elements": [
        {"element_id": f"e{i}", "content": f"Revenue item {i}", "page": i + 1}
        for i in range(35)
    ]}
    result = indexer.index(document, progress=lambda *args: progress.append(args))

    assert result["elements"] == 35
    assert [len(batch) for batch in embedder.batches] == [16, 16, 3]
    assert progress == [("text", 16, 35), ("text", 32, 35), ("text", 35, 35)]
    assert len(indexer.vectors.vectors) == 35
    assert indexer.search_text("Revenue item 14")[0]["document_id"] == "large"


def test_indexer_uses_document_and_query_embedding_modes():
    class ProfileEmbedder:
        identifier = "profile:test"

        def __init__(self):
            self.documents = []
            self.queries = []

        def encode_document(self, text):
            self.documents.append(text)
            return [1.0, 0.0]

        def encode_query(self, text):
            self.queries.append(text)
            return [1.0, 0.0]

    embedder = ProfileEmbedder()
    indexer = HierarchicalIndexer(embedder=embedder)
    indexer.index({"document_id": "doc", "elements": [{"element_id": "e1", "content": "Doanh thu tăng"}]})

    indexer.search_vector("doanh thu")

    assert embedder.documents == ["Doanh thu tăng"]
    assert embedder.queries == ["doanh thu"]


def test_index_reload_rebuilds_vectors_when_embedding_model_changes(tmp_path):
    class OldEmbedder:
        identifier = "embedder:old"

        def encode_document(self, text):
            return [1.0, 0.0]

        def encode_query(self, text):
            return [1.0, 0.0]

    class NewEmbedder:
        identifier = "embedder:new"

        def __init__(self):
            self.documents = []

        def encode_document(self, text):
            self.documents.append(text)
            return [0.0, 1.0]

        def encode_query(self, text):
            return [0.0, 1.0]

    path = tmp_path / "index.json"
    original = HierarchicalIndexer(embedder=OldEmbedder())
    original.index({"document_id": "doc", "elements": [{"element_id": "e1", "content": "Doanh thu tăng"}]})
    original.save(path)

    replacement = NewEmbedder()
    restored = HierarchicalIndexer.load(path, embedder=replacement)

    assert replacement.documents == ["Doanh thu tăng"]
    assert restored.search_vector("doanh thu")[0]["id"] == "e1"
    assert restored.vectors.vectors["doc:e1"].tolist() == [0.0, 1.0]


def test_auto_e5_embedder_falls_back_without_local_model(tmp_path):
    missing = tmp_path / "missing"

    embedder = create_text_embedder("auto-e5", model_path=missing)

    assert isinstance(embedder, HashingTextEmbedder)


def test_auto_e5_embedder_uses_e5_prefixes_when_local_model_exists(tmp_path):
    embedder = create_text_embedder("auto-e5", model_path=tmp_path)

    assert isinstance(embedder, SentenceTransformerTextEmbedder)
    assert embedder.query_prefix == "query: "
    assert embedder.document_prefix == "passage: "


def test_indexer_adds_nearest_document_label_to_retrieval_context():
    class RecordingEmbedder:
        identifier = "recording"

        def __init__(self):
            self.documents = []

        def encode_document(self, text):
            self.documents.append(text)
            return [1.0, 0.0]

        def encode_query(self, text):
            return [1.0, 0.0]

    embedder = RecordingEmbedder()
    indexer = HierarchicalIndexer(embedder=embedder)
    indexer.index(
        {
            "document_id": "doc",
            "sections": [
                {
                    "section_id": "chapter-2",
                    "title": "CHƯƠNG 2: LỚP VÀ ĐỐI TƯỢNG",
                    "start_page": 1,
                    "end_page": 2,
                }
            ],
            "pages": [
                {
                    "number": 1,
                    "elements": [
                        {
                            "element_id": "theory-label",
                            "type": "text",
                            "section_id": "chapter-2",
                            "bbox": {"x0": 0, "y0": 10, "x1": 10, "y1": 20},
                            "content": "CÂU HỎI LÝ THUYẾT",
                        },
                        {
                            "element_id": "theory-items",
                            "type": "text",
                            "section_id": "chapter-2",
                            "bbox": {"x0": 0, "y0": 30, "x1": 10, "y1": 40},
                            "content": "14. Biến static là gì?",
                        },
                        {
                            "element_id": "programming-label",
                            "type": "text",
                            "section_id": "chapter-2",
                            "bbox": {"x0": 0, "y0": 50, "x1": 10, "y1": 60},
                            "content": "B. BÀI TẬP LẬP TRÌNH",
                        },
                    ],
                },
                {
                    "number": 2,
                    "elements": [
                        {
                            "element_id": "programming-items",
                            "type": "text",
                            "section_id": "chapter-2",
                            "bbox": {"x0": 0, "y0": 10, "x1": 10, "y1": 20},
                            "content": "14. Tạo một danh sách ArrayList.",
                        }
                    ],
                },
            ],
        }
    )

    theory = indexer.elements["doc:theory-items"]
    programming = indexer.elements["doc:programming-items"]
    assert theory["context_path"] == [
        "CHƯƠNG 2: LỚP VÀ ĐỐI TƯỢNG",
        "CÂU HỎI LÝ THUYẾT",
    ]
    assert programming["context_path"] == [
        "CHƯƠNG 2: LỚP VÀ ĐỐI TƯỢNG",
        "B. BÀI TẬP LẬP TRÌNH",
    ]
    assert any("CÂU HỎI LÝ THUYẾT\n14. Biến static là gì?" in text for text in embedder.documents)
    assert any("B. BÀI TẬP LẬP TRÌNH\n14. Tạo một danh sách" in text for text in embedder.documents)


def test_indexer_splits_numbered_list_blocks_into_item_level_evidence():
    indexer = HierarchicalIndexer()
    indexer.index(
        {
            "document_id": "doc",
            "sections": [
                {
                    "section_id": "chapter",
                    "title": "CHƯƠNG 2",
                    "start_page": 1,
                    "end_page": 1,
                }
            ],
            "pages": [
                {
                    "number": 1,
                    "elements": [
                        {
                            "element_id": "label",
                            "type": "text",
                            "section_id": "chapter",
                            "bbox": {"x0": 10, "y0": 10, "x1": 100, "y1": 20},
                            "content": "CÂU HỎI LÝ THUYẾT",
                        },
                        {
                            "element_id": "questions",
                            "type": "text",
                            "section_id": "chapter",
                            "bbox": {"x0": 10, "y0": 30, "x1": 500, "y1": 200},
                            "content": (
                                "13. Tại sao cần nhiều constructor? "
                                "14. Biến static là gì? Ứng dụng trong Line? "
                                "15. Tại sao dùng khởi tạo không tham số?"
                            ),
                        },
                    ],
                }
            ],
        }
    )

    items = [
        item
        for item in indexer.elements.values()
        if item.get("source_element_id") == "questions"
    ]
    target = next(item for item in items if item["content"].startswith("14."))

    assert len(items) == 3
    assert target["level"] == "item"
    assert target["parent_id"] == "questions"
    assert target["page"] == 1
    assert target["bbox"]["y0"] == 30
    assert target["context_path"] == ["CHƯƠNG 2", "CÂU HỎI LÝ THUYẾT"]


def test_index_load_rebuilds_numbered_items_when_retrieval_schema_is_old(tmp_path):
    import json

    document = {
        "document_id": "doc",
        "pages": [
            {
                "number": 1,
                "elements": [
                    {
                        "element_id": "questions",
                        "type": "text",
                        "page": 1,
                        "content": "1. Alpha. 2. Beta. 3. Gamma.",
                    }
                ],
            }
        ],
    }
    path = tmp_path / "index.json"
    indexer = HierarchicalIndexer()
    indexer.index(document)
    indexer.save(path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["retrieval_schema_version"] = 2
    payload["elements"] = {
        key: value
        for key, value in payload["elements"].items()
        if value.get("level") != "item"
    }
    payload["vectors"] = {
        key: value for key, value in payload["vectors"].items() if ":item:" not in key
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    restored = HierarchicalIndexer.load(path)

    assert any(item.get("level") == "item" for item in restored.elements.values())
