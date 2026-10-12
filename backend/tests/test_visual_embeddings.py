from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from app.indexing.visual_embeddings import DisabledVisualEmbedder, create_visual_embedder


def test_none_visual_provider_is_explicitly_disabled():
    embedder = create_visual_embedder("none")

    assert isinstance(embedder, DisabledVisualEmbedder)
    assert embedder.enabled is False


def test_local_visual_model_requires_existing_directory(tmp_path):
    embedder = create_visual_embedder("clip", model_path=tmp_path)

    assert embedder.identifier.startswith("clip:")
    assert embedder.enabled is True


def test_siglip_pooler_outputs_are_shared_normalized_image_and_text_vectors(tmp_path):
    class FakeSiglip:
        def to(self, device):
            return self

        def eval(self):
            return self

        def get_image_features(self, **kwargs):
            return SimpleNamespace(pooler_output=torch.tensor([[3.0, 4.0]]))

        def get_text_features(self, **kwargs):
            return SimpleNamespace(pooler_output=torch.tensor([[4.0, 3.0]]))

    class FakeProcessor:
        def __init__(self):
            self.text_padding = None

        def __call__(self, *, text=None, images=None, padding=None, return_tensors=None, **kwargs):
            if text is not None:
                self.text_padding = padding
            return {}

    processor = FakeProcessor()
    embedder = create_visual_embedder("siglip", model_path=tmp_path)
    embedder._model_factory = lambda *args, **kwargs: FakeSiglip()
    embedder._processor_factory = lambda *args, **kwargs: processor

    buffer = BytesIO()
    Image.new("RGB", (8, 8), "white").save(buffer, format="PNG")
    image_vector = embedder.encode_image(buffer.getvalue())
    text_vector = embedder.encode_query("a white square")

    assert np.allclose(image_vector, [0.6, 0.8])
    assert np.allclose(text_vector, [0.8, 0.6])
    assert len(image_vector) == len(text_vector) == 2
    assert processor.text_padding == "max_length"


def test_siglip_truncates_long_queries_to_model_text_limit(tmp_path):
    class FakeSiglip:
        config = SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=64))

        def get_text_features(self, **inputs):
            assert inputs["input_ids"].shape[1] == 64
            return SimpleNamespace(pooler_output=torch.tensor([[1.0, 0.0]]))

    class FakeProcessor:
        def __init__(self):
            self.options = None

        def __call__(self, *, text, **options):
            self.options = options
            length = 66
            if options.get("truncation"):
                length = min(length, options["max_length"])
            return {"input_ids": torch.zeros((1, length), dtype=torch.int64)}

    embedder = create_visual_embedder("siglip", model_path=tmp_path)
    model, processor = FakeSiglip(), FakeProcessor()
    embedder._model_factory = lambda *args, **kwargs: model
    embedder._processor_factory = lambda *args, **kwargs: processor

    assert np.allclose(embedder.encode_query("Câu hỏi tiếng Việt kéo dài qua giới hạn token"), [1.0, 0.0])
    assert processor.options["padding"] == "max_length"
    assert processor.options["truncation"] is True
    assert processor.options["max_length"] == 64
