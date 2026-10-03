from __future__ import annotations

from io import BytesIO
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
        if hasattr(vector, "detach"):
            vector = vector.detach().cpu().numpy()
        values = np.asarray(vector, dtype=float).reshape(-1)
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
        import torch

        model, processor = self._load()
        inputs = self._move(processor(text=[text], return_tensors="pt", padding=True))
        with torch.no_grad():
            vector = model.get_text_features(**inputs)
        return self._normalized(vector)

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
