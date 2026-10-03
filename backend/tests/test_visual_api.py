from __future__ import annotations

import pymupdf
from fastapi.testclient import TestClient

from app.api import main


class SingleVisualEmbedder:
    identifier = "visual:api-test"
    enabled = True

    def encode_image(self, image: bytes) -> list[float]:
        return [1.0, 0.0]

    def encode_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def test_visual_evidence_thumbnail_endpoint_crops_source_region(tmp_path):
    target = tmp_path / "visual-api.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=300, height=300)
        page.draw_rect(pymupdf.Rect(50, 80, 250, 220))
        page.insert_text((80, 150), "Chart 2025")
        pdf.save(target)

    main.reset_index(visual_embedder=SingleVisualEmbedder())
    main.indexer.index(
        {
            "document_id": "visual-api-doc",
            "title": "Visual API",
            "source_path": str(target),
            "pages": [
                {
                    "number": 1,
                    "width": 300,
                    "height": 300,
                    "raw_text": "Chart 2025",
                    "elements": [
                        {
                            "element_id": "chart-1",
                            "type": "chart",
                            "page": 1,
                            "bbox": {"x0": 50, "y0": 80, "x1": 250, "y1": 220},
                            "content": "",
                            "caption": "Chart 2025",
                        }
                    ],
                }
            ],
            "elements": [],
            "sections": [],
        }
    )

    response = TestClient(main.app).get(
        "/documents/visual-api-doc/evidence/chart-1/image"
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG")
