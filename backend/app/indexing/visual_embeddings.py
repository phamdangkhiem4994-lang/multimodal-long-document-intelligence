from __future__ import annotations

from io import BytesIO
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np


class DisabledVisualEmbedder:
    """Explicit no-op visual provider used by the Lite profile."""

    enabled = False
    identifier = "visual:none"


class LocalVisionTextEmbedder:
    """Offline CLIP/SigLIP adapter with a shared text/image vector space."""

    enabled = True

    def __init__(
        self,
        model_path: str | Path,
        *,
        provider: str = "clip",
        device: str = "cpu",
        model_factory: Callable[..., Any] | None = None,
        processor_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.provider = provider.strip().lower()
        self.device = device
        self.identifier = f"{self.provider}:{self.model_path.resolve()}"
        self._model_factory = model_factory
        self._processor_factory = processor_factory
        self._model = None
        self._processor = None
        self._cached_query = lru_cache(maxsize=64)(self._encode_query_vector)
        if model_factory is None and not self.model_path.exists():
            raise FileNotFoundError(f"Local visual model not found: {self.model_path}")

    def _load(self):
        if self._model is None or self._processor is None:
            model_factory = self._model_factory
            processor_factory = self._processor_factory
            if model_factory is None or processor_factory is None:
                from transformers import AutoModel, AutoProcessor

                model_factory = model_factory or AutoModel.from_pretrained
                processor_factory = processor_factory or AutoProcessor.from_pretrained
            self._model = model_factory(
                str(self.model_path),
                local_files_only=True,
                trust_remote_code=False,
            )
            if hasattr(self._model, "to"):
                self._model = self._model.to(self.device)
            if hasattr(self._model, "eval"):
                self._model.eval()
            self._processor = processor_factory(
                str(self.model_path),
                local_files_only=True,
                trust_remote_code=False,
            )
        return self._model, self._processor

    @staticmethod
    def _normalized(vector: Any) -> list[float]:
        # Transformers 5.x SigLIP get_*_features returns model output, with
        # projected text/image features in pooler_output (not last_hidden_state).
        if hasattr(vector, "pooler_output"):
            vector = vector.pooler_output
        if hasattr(vector, "detach"):
            vector = vector.detach().cpu().numpy()
        values = np.asarray(vector, dtype=float).reshape(-1)
        if not values.size or not np.isfinite(values).all():
            raise ValueError("Visual model returned an invalid feature vector")
        norm = np.linalg.norm(values)
        if norm:
            values = values / norm
        return values.tolist()

    def _move(self, inputs: Any) -> Any:
        if hasattr(inputs, "to"):
            return inputs.to(self.device)
        if isinstance(inputs, dict):
            return {
                key: value.to(self.device) if hasattr(value, "to") else value
                for key, value in inputs.items()
            }
        return inputs

    def encode_query(self, text: str) -> list[float]:
        return list(self._cached_query(text))

    def _encode_query_vector(self, text: str) -> tuple[float, ...]:
        import torch

        model, processor = self._load()
        model_type = str(getattr(getattr(model, "config", None), "model_type", "")).lower()
        is_siglip = self.provider == "siglip" or model_type.startswith("siglip")
        options: dict[str, Any] = {
            "text": [text], "return_tensors": "pt",
            "padding": "max_length" if is_siglip else True,
        }
        if is_siglip:
            text_config = getattr(getattr(model, "config", None), "text_config", None)
            limit = getattr(text_config, "max_position_embeddings", None)
            if not isinstance(limit, int) or not 0 < limit < 100_000:
                limit = getattr(getattr(processor, "tokenizer", None), "model_max_length", None)
            if not isinstance(limit, int) or not 0 < limit < 100_000:
                limit = 64
            options.update(truncation=True, max_length=limit)
        inputs = self._move(processor(**options))
        with torch.no_grad():
            vector = model.get_text_features(**inputs)
        return tuple(self._normalized(vector))

    def encode_image(self, image: bytes) -> list[float]:
        import torch
        from PIL import Image

        model, processor = self._load()
        with Image.open(BytesIO(image)) as source:
            rgb = source.convert("RGB")
            inputs = self._move(processor(images=rgb, return_tensors="pt"))
        with torch.no_grad():
            vector = model.get_image_features(**inputs)
        return self._normalized(vector)

    def encode_images(self, images: list[bytes]) -> list[list[float]]:
        """Run a small image batch through one model inference, preserving order."""
        if not images:
            return []
        import torch
        from PIL import Image

        model, processor = self._load()
        with ExitStack() as stack:
            rgb_images = []
            for image in images:
                source = stack.enter_context(Image.open(BytesIO(image)))
                rgb_images.append(stack.enter_context(source.convert('RGB')))
            inputs = self._move(processor(images=rgb_images, return_tensors='pt'))
            with torch.no_grad():
                vectors = model.get_image_features(**inputs)
        if hasattr(vectors, 'pooler_output'):
            vectors = vectors.pooler_output
        if hasattr(vectors, 'detach'):
            vectors = vectors.detach().cpu().numpy()
        values = np.asarray(vectors, dtype=float)
        if values.ndim != 2 or values.shape[0] != len(images) or not np.isfinite(values).all():
            raise ValueError('Visual model returned an invalid image embedding batch')
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        return (values / np.where(norms == 0, 1.0, norms)).tolist()


def create_visual_embedder(
    provider: str,
    *,
    model_path: str | Path | None = None,
    device: str = "cpu",
):
    normalized = provider.strip().lower()
    if normalized in {"none", "disabled", "off"}:
        return DisabledVisualEmbedder()
    if normalized in {"clip", "siglip", "vision-text", "vision_text", "local"}:
        if model_path is None:
            raise ValueError("MLDI_VISUAL_EMBEDDING_MODEL must point to a local model directory")
        return LocalVisionTextEmbedder(
            model_path,
            provider="clip" if normalized == "local" else normalized,
            device=device,
        )
    raise ValueError(f"Unsupported visual embedding provider: {provider}")
