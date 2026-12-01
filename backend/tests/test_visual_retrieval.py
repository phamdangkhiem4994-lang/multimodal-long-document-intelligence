from __future__ import annotations

import pymupdf
import pytest

from app.indexing.indexer import HierarchicalIndexer
from app.retrieval.service import HybridRetrievalService


class OrderedVisualEmbedder:
    identifier = "visual:test"

    def __init__(self):
        self.images = 0

    def encode_query(self, text: str) -> list[float]:
        return [1.0, 0.0] if "biểu đồ" in text.lower() else [0.0, 1.0]

    def encode_image(self, image: bytes) -> list[float]:
        self.images += 1
        # Page image is indexed first; the cropped figure comes second.
        return [0.0, 1.0] if self.images == 1 else [1.0, 0.0]


def _visual_document(tmp_path):
    target = tmp_path / "visual.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=400)
        page.insert_text((40, 40), "Báo cáo doanh thu")
        page.draw_rect(pymupdf.Rect(60, 100, 340, 300))
        page.insert_text((90, 180), "Revenue 2025")
        doc.save(target)
    return {
        "document_id": "doc-visual",
        "title": "Visual report",
        "source_path": str(target),
        "sections": [],
        "pages": [
            {
                "number": 1,
                "width": 400,
                "height": 400,
                "raw_text": "Báo cáo doanh thu",
                "elements": [
                    {
                        "element_id": "figure-1",
                        "type": "figure",
                        "page": 1,
                        "bbox": {"x0": 60, "y0": 100, "x1": 340, "y1": 300},
                        "content": "",
                        "caption": "Biểu đồ doanh thu 2025",
                    }
                ],
            }
        ],
        "elements": [],
    }


@pytest.mark.parametrize("provider", ["numpy", "faiss"])
def test_indexer_builds_page_and_element_visual_vectors(tmp_path, provider):
    if provider == "faiss":
        pytest.importorskip("faiss")
    embedder = OrderedVisualEmbedder()
    indexer = HierarchicalIndexer(visual_embedder=embedder, vector_store_provider=provider)

    indexed = indexer.index(_visual_document(tmp_path))
    hits = indexer.search_visual("biểu đồ doanh thu", k=3, document_id="doc-visual")

    assert indexed["visual_elements"] == 2
    assert hits[0]["evidence_id"] == "figure-1"
    assert hits[0]["type"] == "figure"
    assert hits[0]["caption"] == "Biểu đồ doanh thu 2025"
    assert "visual" in hits[0]["provenance"]
    text_hit = indexer.search_text("biểu đồ doanh thu 2025", 3)[0]
    assert text_hit["evidence_id"] == "figure-1"
    assert text_hit["score"] > 0


def test_visual_batch_keeps_candidate_order_and_search_results(tmp_path):
    class RecordingBatchVisualEmbedder(OrderedVisualEmbedder):
        def __init__(self):
            super().__init__()
            self.batches = []

        def encode_images(self, images):
            self.batches.append(len(images))
            return [[0.0, 1.0], [1.0, 0.0]]

    embedder = RecordingBatchVisualEmbedder()
    indexer = HierarchicalIndexer(visual_embedder=embedder)
    progress = []
    result = indexer.index(_visual_document(tmp_path), progress=lambda *args: progress.append(args))
    assert result['visual_elements'] == 2
    assert embedder.batches == [2]
    assert embedder.images == 0
    assert progress == [('visual', 2, 2)]
    assert indexer.search_visual('biểu đồ doanh thu', k=2)[0]['evidence_id'] == 'figure-1'


@pytest.mark.parametrize("provider", ["numpy", "faiss"])
def test_visual_vectors_survive_index_round_trip(tmp_path, provider):
    if provider == "faiss":
        pytest.importorskip("faiss")
    original_embedder = OrderedVisualEmbedder()
    indexer = HierarchicalIndexer(visual_embedder=original_embedder,
                                  vector_store_provider=provider)
    indexer.index(_visual_document(tmp_path))
    path = tmp_path / "index.json"
    indexer.save(path)

    restored_embedder = OrderedVisualEmbedder()
    restored = HierarchicalIndexer.load(path, visual_embedder=restored_embedder,
                                        vector_store_provider=provider)

    assert restored_embedder.images == 0
    assert restored.search_visual("biểu đồ doanh thu", 3)[0]["evidence_id"] == "figure-1"


def test_hybrid_retrieval_exposes_visual_source_and_keeps_bbox(tmp_path):
    indexer = HierarchicalIndexer(visual_embedder=OrderedVisualEmbedder())
    indexer.index(_visual_document(tmp_path))

    result = HybridRetrievalService(indexer).search(
        "biểu đồ doanh thu 2025",
        top_k=3,
        document_id="doc-visual",
    )

    assert "visual" in result.metadata["sources"]
    figure = next(item for item in result.evidence if item["evidence_id"] == "figure-1")
    assert figure["bbox"]["x0"] == 60
    assert figure["component_scores"]["visual"] > 0


@pytest.mark.parametrize("question", [
    "Công thức F1 trong phần chỉ số đánh giá được viết thế nào theo Precision P và Recall R?",
    "What is the formula for F1 using Precision and Recall?",
])
def test_named_formula_retrieval_survives_crowded_lexical_results(question):
    bbox = {"x0": 100, "y0": 200, "x1": 320, "y1": 240}
    distractors = [
        {
            "element_id": f"distractor-{i}",
            "page": 1,
            "type": "text",
            "content": (
                "Công thức F1 trong phần chỉ số đánh giá được viết thế nào "
                "theo Precision P và Recall R? Formula for F1 using Precision and Recall. "
                f"Discussion {i}."
            ),
        }
        for i in range(85)
    ]
    formulas = [
        {
            "element_id": "f1-evidence",
            "page": 1,
            "type": "formula",
            "content": "F1-score: (4)",
            "bbox": bbox,
            "provenance": ["visual:vector_formula_region"],
        },
        {
            "element_id": "f10-evidence",
            "page": 1,
            "type": "formula",
            "content": "F10-score: (5)",
            "bbox": {"x0": 100, "y0": 260, "x1": 320, "y1": 300},
        },
    ]
    document = {
        "document_id": "crowded-formulas",
        "sections": [],
        "pages": [{"number": 1, "width": 500, "height": 600,
                   "elements": [*distractors, *formulas]}],
        "elements": [],
    }
    indexer = HierarchicalIndexer()
    indexer.index(document)

    result = HybridRetrievalService(indexer).search(
        question, top_k=3, document_id=document["document_id"]
    )

    assert result.evidence[0]["evidence_id"] == "f1-evidence"
    assert result.evidence[0]["bbox"] == bbox
    assert "visual:vector_formula_region" in result.evidence[0]["source_provenance"]
    assert result.evidence[0]["component_scores"]["formula_anchor"] == 1.0
    assert "f10-evidence" not in [item["evidence_id"] for item in result.evidence]
    assert "formula_anchor" in result.metadata["sources"]


def test_named_figures_survive_crowded_results_and_keep_document_scope():
    bbox = {"x0": 30, "y0": 50, "x1": 300, "y1": 100}
    question = "So sánh kiến trúc xử lý dữ liệu trong Hình 2 và Hình 3"
    distractors = [
        {"element_id": f"mention-{i}", "type": "text", "page": 1,
         "content": f"{question}. Discussion {i}.", "bbox": bbox}
        for i in range(85)
    ]
    def figure(evidence_id, number, page, kind="caption"):
        return {"element_id": evidence_id, "type": kind, "page": page,
                "content": f"Hình {number}. Kiến trúc", "bbox": bbox,
                "provenance": ["native:pdf_text"]}

    indexer = HierarchicalIndexer()
    indexer.index({"document_id": "figures", "sections": [], "elements": [],
                   "pages": [
                       {"number": 1, "elements": distractors},
                       {"number": 2, "elements": [figure("caption-2", 2, 2),
                                                  figure("crop-2", 2, 2, "figure")]},
                       {"number": 3, "elements": [figure("caption-3", 3, 3)]},
                       {"number": 4, "elements": [figure("wrong-20", 20, 4),
                                                  figure("wrong-2-1", "2.1", 4)]},
                   ]})
    indexer.index({"document_id": "other", "sections": [], "elements": [],
                   "pages": [{"number": 1, "elements": [figure("other-2", 2, 1)]}]})
    service = HybridRetrievalService(indexer)
    result = service.search(question, top_k=3, document_id="figures")

    anchored = {item["evidence_id"]: item for item in result.evidence
                if item["component_scores"].get("figure_anchor")}
    assert set(anchored) == {"crop-2", "caption-3"}
    assert anchored["crop-2"]["bbox"] == bbox
    assert "native:pdf_text" in anchored["caption-3"]["source_provenance"]
    assert "figure_anchor" in result.metadata["sources"]
    assert all(item["document_id"] == "figures" for item in result.evidence)
    assert "figure_anchor" not in service.search("Kiến trúc xử lý dữ liệu", 3,
                                                  "figures").metadata["sources"]


@pytest.mark.parametrize("question", [
    "Theo biểu đồ sản lượng điện mặt trời, năm 2022 và 2024 là bao nhiêu?",
    "So sánh xu hướng sản lượng điện mặt trời từ 2022 đến 2024",
])
def test_chart_topic_recall_without_visual_embeddings(question):
    bbox = {"x0": 20, "y0": 30, "x1": 320, "y1": 200}
    chart = {"element_id": "solar-chart", "type": "chart", "page": 2,
             "caption": "Sản lượng điện mặt trời", "content": "2022 2024 12 20",
             "bbox": bbox, "provenance": ["native:pdf_text"]}
    narrative = [{"element_id": f"text-{i}", "type": "text", "page": 1,
                  "content": f"{question} Discussion {i}", "bbox": bbox}
                 for i in range(85)]
    unrelated = {**chart, "element_id": "water-chart", "caption": "Lưu lượng nước"}
    indexer = HierarchicalIndexer()
    indexer.index({"document_id": "report", "sections": [], "elements": [],
                   "pages": [{"number": 1, "elements": narrative},
                             {"number": 2, "elements": [chart, unrelated]}]})
    indexer.index({"document_id": "other", "sections": [], "elements": [],
                   "pages": [{"number": 2, "elements": [{**chart, "element_id": "other-chart"}]}]})
    service = HybridRetrievalService(indexer)
    result = service.search(question, top_k=3, document_id="report")
    assert result.evidence[0]["evidence_id"] == "solar-chart"
    assert result.evidence[0]["bbox"] == bbox
    assert result.evidence[0]["component_scores"]["chart_topic"] > 0
    assert all(item["document_id"] == "report" for item in result.evidence)
    assert not any(item["component_scores"].get("chart_topic") for item in result.evidence
                   if item["evidence_id"] != "solar-chart")
    assert "chart_topic" not in service.search("Sản lượng điện mặt trời", 3, "report").metadata["sources"]
