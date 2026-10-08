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
