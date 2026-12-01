from __future__ import annotations

import pymupdf
from fastapi.testclient import TestClient

from app.api import main
from app.api.state import AppState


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


def test_saved_visual_evidence_uses_query_specific_crop_after_reload(tmp_path, monkeypatch):
    target = tmp_path / "dynamic.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=300, height=300)
        page.insert_text((80, 150), "Chart 2025")
        pdf.save(target)

    main.reset_index(visual_embedder=SingleVisualEmbedder())
    for document_id in ("dynamic-doc", "other-doc"):
        main.indexer.index({
            "document_id": document_id, "title": document_id,
            "source_path": str(target), "pages": [], "elements": [], "sections": [],
        })

    state = main.application_state
    evidence_id = "anchor:visual_crop"
    evidence = {"document_id": "dynamic-doc", "evidence_id": evidence_id,
                "page": 1, "type": "image", "content": "Chart 2025"}
    first = state.add_answer("dynamic-doc", "first", {"evidence": [dict(
        evidence, bbox={"x0": 0, "y0": 0, "x1": 100, "y1": 80})]})
    second = state.add_answer("dynamic-doc", "second", {"evidence": [dict(
        evidence, bbox={"x0": 0, "y0": 0, "x1": 200, "y1": 160})]})
    full = state.add_answer("dynamic-doc", "full", {"evidence": [dict(
        evidence, evidence_id="dynamic-doc:page:1:visual", type="page_image",
        bbox={"x0": 0, "y0": 0, "x1": 300, "y1": 300})]})
    wrong = state.add_answer("other-doc", "other", {"evidence": [dict(
        evidence, bbox={"x0": 0, "y0": 0, "x1": 100, "y1": 80})]})
    monkeypatch.setattr(main, "application_state", AppState(state.path))

    client = TestClient(main.app)
    url = f"/documents/dynamic-doc/evidence/{evidence_id}/image"
    for query_id, size in ((first, (150, 120)), (second, (300, 240))):
        response = client.get(url, params={"query_id": query_id})
        assert response.status_code == 200
        pixels = pymupdf.Pixmap(response.content)
        assert (pixels.width, pixels.height) == size
    response = client.get("/documents/dynamic-doc/evidence/dynamic-doc:page:1:visual/image",
                          params={"query_id": full})
    assert response.status_code == 200
    assert pymupdf.Pixmap(response.content).width == 450
    assert client.get(url).status_code == 404
    assert client.get(url, params={"query_id": wrong}).status_code == 404
    assert client.get(url, params={"query_id": "unknown"}).status_code == 404
    assert client.get(url.replace("dynamic-doc", "other-doc"), params={"query_id": wrong}).status_code == 404


def test_query_specific_evidence_crop_takes_precedence_over_current_index(tmp_path):
    target = tmp_path / "indexed-history.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=300, height=300)
        page.insert_text((80, 150), "Chart 2025")
        pdf.save(target)

    main.reset_index(visual_embedder=SingleVisualEmbedder())
    main.indexer.index({
        "document_id": "indexed-history-doc", "title": "Indexed history",
        "source_path": str(target), "pages": [],
        "elements": [{
            "element_id": "chart-1", "type": "chart", "page": 1,
            "bbox": {"x0": 0, "y0": 0, "x1": 300, "y1": 300},
            "content": "Chart 2025",
        }],
        "sections": [],
    })
    query_id = main.application_state.add_answer(
        "indexed-history-doc", "show chart detail", {"evidence": [{
            "document_id": "indexed-history-doc", "evidence_id": "chart-1",
            "page": 1, "type": "chart", "content": "Chart 2025",
            "bbox": {"x0": 0, "y0": 0, "x1": 100, "y1": 80},
        }]},
    )

    response = TestClient(main.app).get(
        "/documents/indexed-history-doc/evidence/chart-1/image",
        params={"query_id": query_id},
    )

    assert response.status_code == 200
    pixels = pymupdf.Pixmap(response.content)
    assert (pixels.width, pixels.height) == (150, 120)
