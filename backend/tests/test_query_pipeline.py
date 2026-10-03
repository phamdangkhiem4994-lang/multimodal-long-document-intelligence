from fastapi.testclient import TestClient

from app.api.main import app, reset_index
from app.api import main as api_main
from app.indexing.indexer import HierarchicalIndexer
from app.query.pipeline import QueryPipeline
from app.retrieval.service import HybridRetrievalService
from app.retrieval.reranker import CandidateReranker
from app.retrieval.service import RetrievalResult


class KeywordEmbedder:
    def encode(self, text: str) -> list[float]:
        lowered = text.lower()
        return [float("revenue" in lowered), float("method" in lowered)]


def sample_document() -> dict:
    return {
        "document_id": "annual-report",
        "title": "Annual report",
        "sections": [
            {
                "section_id": "financial-results",
                "title": "Financial results",
                "start_page": 10,
                "end_page": 12,
            }
        ],
        "pages": [
            {
                "number": 11,
                "width": 1000,
                "height": 1400,
                "elements": [
                    {
                        "element_id": "revenue-table",
                        "type": "table",
                        "page": 11,
                        "section_id": "financial-results",
                        "bbox": {"x0": 10, "y0": 20, "x1": 500, "y1": 300},
                        "content": "Revenue 2024 = 100. Revenue 2025 = 130.",
                        "related_evidence_ids": ["management-comment"],
                    },
                    {
                        "element_id": "management-comment",
                        "type": "text",
                        "page": 11,
                        "section_id": "financial-results",
                        "content": "Revenue increased because export demand recovered.",
                    },
                ],
            }
        ],
    }


def test_hybrid_retrieval_fuses_sources_and_preserves_provenance():
    indexer = HierarchicalIndexer(embedder=KeywordEmbedder())
    indexer.index(sample_document())

    result = HybridRetrievalService(indexer).search("revenue 2025", top_k=2)

    first = result.evidence[0]
    assert first["evidence_id"] == "revenue-table"
    assert {"dense", "lexical"}.issubset(first["provenance"])
    assert first["document_id"] == "annual-report"
    assert first["page"] == 11
    assert first["bbox"]["x0"] == 10
    assert first["component_scores"]["fusion"] > 0


def test_explicit_page_anchor_prioritizes_evidence_from_requested_page():
    document = {
        "document_id": "slides",
        "pages": [
            {
                "number": 11,
                "elements": [
                    {
                        "element_id": "generic-pairing",
                        "type": "text",
                        "page": 11,
                        "content": "Pair programming pair programming with An and Binh.",
                    }
                ],
            },
            {
                "number": 18,
                "elements": [
                    {
                        "element_id": "page-18-dialogue",
                        "type": "table",
                        "page": 18,
                        "content": "An says he does not want pair programming with Binh.",
                    }
                ],
            },
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)

    result = HybridRetrievalService(indexer).search(
        "Ở trang 18, An có đồng ý pair programming với Bình không?",
        top_k=1,
        document_id="slides",
    )

    assert result.evidence[0]["evidence_id"] == "page-18-dialogue"
    assert result.evidence[0]["component_scores"]["page_anchor"] == 1.0
    assert result.metadata["requested_pages"] == [18]


def test_query_pipeline_keeps_requested_page_context_for_multimodal_reasoning():
    document = {
        "document_id": "slides",
        "pages": [
            {
                "number": 11,
                "elements": [
                    {
                        "element_id": "other-page",
                        "type": "table",
                        "page": 11,
                        "content": "Another pairing discussion.",
                    }
                ],
            },
            {
                "number": 18,
                "elements": [
                    {
                        "element_id": "target-page",
                        "type": "table",
                        "page": 18,
                        "content": "An refuses pair programming with Binh.",
                    }
                ],
            },
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)

    class TrackingReasoner:
        enabled = True

        def __init__(self):
            self.pages = []
            self.types = []

        def generate(self, question, evidence):
            self.pages = [item["page"] for item in evidence]
            self.types = [item["type"] for item in evidence]
            return {
                "answer": "No",
                "grounding_status": "grounded",
                "reasoning_type": "multimodal",
                "pages": sorted(set(self.pages)),
                "evidence": evidence,
                "metadata": {"generator": "test-vlm"},
            }

    reasoner = TrackingReasoner()
    result = QueryPipeline(
        HybridRetrievalService(indexer), multimodal_reasoner=reasoner
    ).run(
        "Ở trang 18, An có đồng ý pair programming với Bình không?",
        document_id="slides",
        top_k=3,
    )

    assert result["answer"] == "No"
    assert set(reasoner.pages) == {18}
    assert reasoner.types[0] == "page_image"


def test_query_pipeline_skips_vlm_when_text_strongly_supports_nonvisual_question():
    document = {
        "document_id": "slides",
        "pages": [
            {
                "number": 22,
                "width": 800,
                "height": 600,
                "elements": [
                    {
                        "element_id": "answer-text",
                        "type": "text",
                        "page": 22,
                        "content": "Sáng nay 5 sự việc xảy ra cùng lúc.",
                    },
                    {
                        "element_id": "decorative-figure",
                        "type": "figure",
                        "page": 22,
                        "bbox": {"x0": 0, "y0": 0, "x1": 100, "y1": 100},
                        "content": "",
                    },
                ],
            }
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)

    class ExplodingReasoner:
        enabled = True

        def generate(self, question, evidence):
            raise AssertionError("VLM should not be used for strongly supported text answer")

    result = QueryPipeline(
        HybridRetrievalService(indexer), multimodal_reasoner=ExplodingReasoner()
    ).run(
        "Ở tình huống trang 22, có bao nhiêu sự việc xảy ra cùng lúc?",
        document_id="slides",
        top_k=4,
    )

    assert result["metadata"]["generator"] == "offline-template"
    assert "5 sự việc xảy ra cùng lúc" in result["answer"]
    assert result["metadata"]["multimodal_text_support"] >= 0.65


def test_query_pipeline_expands_adjacent_ocr_dialogue_before_yes_no_synthesis():
    document = {
        "document_id": "ocr-dialogue",
        "pages": [
            {
                "number": 18,
                "elements": [
                    {
                        "element_id": "linh-question",
                        "type": "paragraph",
                        "page": 18,
                        "provenance": ["ocr:tesseract"],
                        "content": "LINH An, bạn có thể pair programming với Bình thay vì làm thay không?",
                    },
                    {
                        "element_id": "an-label",
                        "type": "paragraph",
                        "page": 18,
                        "provenance": ["ocr:tesseract"],
                        "content": "AN",
                    },
                    {
                        "element_id": "an-answer",
                        "type": "paragraph",
                        "page": 18,
                        "provenance": ["ocr:tesseract"],
                        "content": "Làm thay thì nhanh hơn, đảm bảo chất lượng hơn. SM không nên can thiệp quá sâu.",
                    },
                ],
            }
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)
    retriever = HybridRetrievalService(indexer)
    retrieval = retriever.search(
        "Ở tình huống 3B trang 18, An có đồng ý pair programming với Bình hay không?",
        document_id="ocr-dialogue",
        top_k=1,
    )
    expanded = retriever.expand(retrieval.evidence)

    assert retrieval.evidence[0]["evidence_id"] == "linh-question"
    assert {item["evidence_id"] for item in expanded} >= {
        "linh-question",
        "an-label",
        "an-answer",
    }

    result = QueryPipeline(retriever).run(
        "Ở tình huống 3B trang 18, An có đồng ý pair programming với Bình hay không?",
        document_id="ocr-dialogue",
        top_k=1,
    )

    assert result["answer"].lower().startswith("không")
    assert "làm thay" in result["answer"].lower()
    assert {item["evidence_id"] for item in result["evidence"]} >= {
        "linh-question",
        "an-label",
        "an-answer",
    }


def test_query_pipeline_returns_answer_with_graph_expanded_evidence():
    indexer = HierarchicalIndexer(embedder=KeywordEmbedder())
    indexer.index(sample_document())
    pipeline = QueryPipeline(HybridRetrievalService(indexer))

    result = pipeline.run("Why did revenue increase?", top_k=1)

    assert result["grounding_status"] == "grounded"
    assert {item["evidence_id"] for item in result["evidence"]} == {
        "revenue-table",
        "management-comment",
    }
    assert result["pages"] == [11]


def test_query_pipeline_reports_unsupported_when_nothing_matches():
    indexer = HierarchicalIndexer()
    indexer.index(sample_document())

    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "quantum entanglement", top_k=2
    )

    assert result["grounding_status"] == "unsupported"
    assert result["evidence"] == []


def test_index_and_query_api_run_end_to_end():
    reset_index(embedder=KeywordEmbedder())
    client = TestClient(app)

    indexed = client.post("/index", json=sample_document())
    response = client.post(
        "/query",
        json={"question": "revenue 2025", "document_id": "annual-report", "top_k": 2},
    )

    assert indexed.status_code == 200
    assert response.status_code == 200
    payload = response.json()
    assert payload["grounding_status"] == "grounded"
    assert payload["evidence"][0]["document_id"] == "annual-report"
    assert payload["evidence"][0]["page"] == 11


def test_query_api_uses_configured_reranker(monkeypatch):
    class TrackingReranker:
        mode = "tracking"

        def __init__(self):
            self.called = False

        def rerank(self, query, candidates, top_k):
            self.called = True
            return CandidateReranker().rerank(query, candidates, top_k)

    reset_index(embedder=KeywordEmbedder())
    tracking = TrackingReranker()
    monkeypatch.setattr(api_main, "configured_reranker", tracking, raising=False)
    client = TestClient(app)
    assert client.post("/index", json=sample_document()).status_code == 200

    response = client.post(
        "/query",
        json={"question": "revenue 2025", "document_id": "annual-report", "top_k": 2},
    )

    assert response.status_code == 200
    assert tracking.called is True


def test_query_api_uses_configured_multimodal_reasoner(monkeypatch):
    class TrackingMultimodalReasoner:
        enabled = True

        def __init__(self):
            self.called = False

        def generate(self, question, evidence):
            self.called = True
            return {
                "answer": "VLM read the revenue table.",
                "grounding_status": "grounded",
                "reasoning_type": "multimodal",
                "pages": [11],
                "evidence": evidence,
                "metadata": {"generator": "tracking-vlm"},
            }

    reset_index(embedder=KeywordEmbedder())
    tracking = TrackingMultimodalReasoner()
    monkeypatch.setattr(api_main, "configured_multimodal_reasoner", tracking, raising=False)
    client = TestClient(app)
    assert client.post("/index", json=sample_document()).status_code == 200

    response = client.post(
        "/query",
        json={
            "question": "What does the revenue table show for 2025?",
            "document_id": "annual-report",
            "top_k": 2,
        },
    )

    assert response.status_code == 200
    assert tracking.called is True
    assert response.json()["metadata"]["generator"] == "tracking-vlm"


def test_hierarchical_retrieval_prefers_numbered_item_under_matching_label():
    document = {
        "document_id": "oop",
        "sections": [
            {"section_id": "chapter", "title": "CHƯƠNG 2", "start_page": 1, "end_page": 2}
        ],
        "pages": [
            {
                "number": 1,
                "elements": [
                    {
                        "element_id": "theory-label",
                        "type": "text",
                        "section_id": "chapter",
                        "bbox": {"x0": 0, "y0": 10, "x1": 100, "y1": 20},
                        "content": "CÂU HỎI LÝ THUYẾT",
                    },
                    {
                        "element_id": "theory",
                        "type": "text",
                        "section_id": "chapter",
                        "bbox": {"x0": 0, "y0": 30, "x1": 500, "y1": 200},
                        "content": (
                            "13. Tại sao cần nhiều constructor? "
                            "14. Biến static là gì? Ứng dụng của static trong Line? "
                            "15. Tại sao dùng khởi tạo không tham số?"
                        ),
                    },
                    {
                        "element_id": "programming-label",
                        "type": "text",
                        "section_id": "chapter",
                        "bbox": {"x0": 0, "y0": 220, "x1": 100, "y1": 230},
                        "content": "B. BÀI TẬP LẬP TRÌNH",
                    },
                ],
            },
            {
                "number": 2,
                "elements": [
                    {
                        "element_id": "programming",
                        "type": "text",
                        "section_id": "chapter",
                        "bbox": {"x0": 0, "y0": 10, "x1": 500, "y1": 200},
                        "content": (
                            "13. Thử truyền Point vào phương thức. "
                            "14. Tạo danh sách ArrayList và tìm điểm lớn nhất. "
                            "15. Tạo mảng Line."
                        ),
                    }
                ],
            },
        ],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)

    result = HybridRetrievalService(indexer).search(
        "câu hỏi lý thuyết số 14", top_k=3, document_id="oop"
    )

    assert result.evidence[0]["content"].startswith("14. Biến static")
    assert result.evidence[0]["context_path"][-1] == "CÂU HỎI LÝ THUYẾT"


def test_api_index_survives_indexer_reload(tmp_path):
    persistence_path = tmp_path / "hierarchical-index.json"
    reset_index(embedder=KeywordEmbedder(), persistence_path=persistence_path)
    client = TestClient(app)
    assert client.post("/index", json=sample_document()).status_code == 200
    assert persistence_path.exists()

    reset_index(
        embedder=KeywordEmbedder(),
        persistence_path=persistence_path,
        load_existing=True,
    )
    response = client.post(
        "/query",
        json={"question": "revenue 2025", "document_id": "annual-report"},
    )

    assert response.status_code == 200
    assert response.json()["grounding_status"] == "grounded"


def test_real_pdf_can_be_ingested_indexed_and_queried(sample_native_pdf):
    reset_index()
    client = TestClient(app)

    ingested = client.post("/ingest-and-index", json={"path": str(sample_native_pdf)})
    assert ingested.status_code == 200
    document_id = ingested.json()["document_id"]

    response = client.post(
        "/query",
        json={"question": "Revenue 120 million", "document_id": document_id},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["grounding_status"] == "grounded"
    assert payload["pages"] == [1]
    assert payload["evidence"][0]["bbox"] is not None
    assert "Revenue was 120 million VND" in payload["answer"]


def test_answer_endpoint_returns_generated_answer():
    response = TestClient(app).post(
        "/answer",
        json={
            "query": "What is the revenue?",
            "evidence": [
                {
                    "evidence_id": "e1",
                    "document_id": "d1",
                    "page": 1,
                    "type": "text",
                    "content": "Revenue was 120 million VND.",
                }
            ],
            "seed_ids": ["e1"],
        },
    )

    assert response.status_code == 200
    assert response.json()["grounding_status"] == "grounded"


def test_pdf_upload_is_ingested_and_indexed(sample_native_pdf, tmp_path, monkeypatch):
    reset_index()
    monkeypatch.setattr(api_main, "upload_dir", tmp_path / "uploads")
    client = TestClient(app)

    with sample_native_pdf.open("rb") as stream:
        uploaded = client.post(
            "/documents",
            files={"file": ("native.pdf", stream, "application/pdf")},
        )

    assert uploaded.status_code == 200
    upload_payload = uploaded.json()
    assert upload_payload["status"] == "ready"
    assert upload_payload["page_count"] == 1

    response = client.post(
        "/query",
        json={
            "question": "Revenue 120 million",
            "document_id": upload_payload["document_id"],
        },
    )
    assert response.status_code == 200
    assert response.json()["grounding_status"] == "grounded"


class StaticRetriever:
    def __init__(self, evidence):
        self._evidence = evidence

    def search(self, query, top_k=5, document_id=None):
        return RetrievalResult(
            query=query,
            evidence=list(self._evidence),
            metadata={"visual_intent": True},
        )

    def expand(self, evidence):
        return list(evidence)


def _visual_evidence():
    return {
        "evidence_id": "chart-1",
        "document_id": "annual-report",
        "page": 11,
        "type": "chart",
        "content": "",
        "caption": "Biểu đồ doanh thu 2024-2025",
        "bbox": {"x0": 10, "y0": 20, "x1": 500, "y1": 300},
        "score": 0.9,
        "provenance": ["visual"],
    }


def test_query_pipeline_uses_multimodal_reasoner_for_visual_evidence():
    class FakeMultimodalReasoner:
        enabled = True

        def __init__(self):
            self.calls = []

        def generate(self, question, evidence):
            self.calls.append((question, evidence))
            return {
                "answer": "Doanh thu tăng từ 100 lên 130.",
                "grounding_status": "grounded",
                "pages": [11],
                "evidence": evidence,
                "metadata": {"generator": "fake-vlm"},
            }

    reasoner = FakeMultimodalReasoner()
    pipeline = QueryPipeline(StaticRetriever([_visual_evidence()]), multimodal_reasoner=reasoner)

    result = pipeline.run("Biểu đồ cho thấy doanh thu thay đổi thế nào?")

    assert result["answer"] == "Doanh thu tăng từ 100 lên 130."
    assert result["metadata"]["generator"] == "fake-vlm"
    assert result["evidence"][0]["evidence_id"] == "chart-1"
    assert reasoner.calls[0][0].startswith("Biểu đồ")


def test_query_pipeline_skips_multimodal_reasoner_for_text_only_evidence():
    class ExplodingReasoner:
        enabled = True

        def generate(self, question, evidence):
            raise AssertionError("VLM must not run for text-only evidence")

    evidence = {
        "evidence_id": "text-1",
        "document_id": "annual-report",
        "page": 11,
        "type": "text",
        "content": "Revenue increased because export demand recovered.",
        "score": 0.9,
        "provenance": ["lexical"],
    }
    pipeline = QueryPipeline(StaticRetriever([evidence]), multimodal_reasoner=ExplodingReasoner())

    result = pipeline.run("Why did revenue increase?")

    assert "export demand recovered" in result["answer"]
    assert result["metadata"]["generator"] == "offline-template"


def test_query_pipeline_falls_back_when_multimodal_reasoner_fails():
    class FailingReasoner:
        enabled = True

        def generate(self, question, evidence):
            raise RuntimeError("local VLM unavailable")

    evidence = _visual_evidence()
    evidence["caption"] = "Biểu đồ cho thấy doanh thu tăng 30%."
    pipeline = QueryPipeline(StaticRetriever([evidence]), multimodal_reasoner=FailingReasoner())

    result = pipeline.run("Biểu đồ cho thấy điều gì?")

    assert "doanh thu tăng 30%" in result["answer"]
    assert result["metadata"]["generator"] == "offline-template"
    assert result["metadata"]["multimodal_fallback"] == "local VLM unavailable"
