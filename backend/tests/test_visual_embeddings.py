from __future__ import annotations

from app.indexing.visual_embeddings import DisabledVisualEmbedder, create_visual_embedder


def test_none_visual_provider_is_explicitly_disabled():
    embedder = create_visual_embedder("none")

    assert isinstance(embedder, DisabledVisualEmbedder)
    assert embedder.enabled is False


def test_local_visual_model_requires_existing_directory(tmp_path):
    embedder = create_visual_embedder("clip", model_path=tmp_path)

    assert embedder.identifier.startswith("clip:")
    assert embedder.enabled is True
