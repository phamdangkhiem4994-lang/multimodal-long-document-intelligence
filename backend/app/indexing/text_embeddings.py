from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np


class HashingTextEmbedder:
    """Dependency-free dense fallback for an offline baseline."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions
        self.identifier = f"hashing:{dimensions}"

    def encode(self, text: str) -> list[float]:
        vector = np.zeros(self.dimensions, dtype=float)
        for token in re.findall(r"\w+", text.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest, "little") % self.dimensions
            vector[bucket] += 1.0
        norm = np.linalg.norm(vector)
        if norm:
            vector /= norm
        return vector.tolist()


class SentenceTransformerTextEmbedder:
    """Lazy Sentence Transformers adapter that never accesses the network."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.device = device
        self.identifier = f"sentence-transformers:{self.model_path.resolve()}"
        self._model_factory = model_factory
        self._model = None
        if model_factory is None and not self.model_path.exists():
            raise FileNotFoundError(f"Local embedding model not found: {self.model_path}")

    def _load(self):
        if self._model is None:
            factory = self._model_factory
            if factory is None:
                from sentence_transformers import SentenceTransformer

                factory = SentenceTransformer
            self._model = factory(
                str(self.model_path),
                device=self.device,
                local_files_only=True,
                trust_remote_code=False,
            )
        return self._model

    def encode(self, text: str) -> list[float]:
        vector = self._load().encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vector, dtype=float).reshape(-1).tolist()


def create_text_embedder(
    provider: str,
    *,
    model_path: str | Path | None = None,
    device: str = "cpu",
):
    normalized = provider.strip().lower()
    if normalized == "hashing":
        return HashingTextEmbedder()
    if normalized in {"none", "bm25", "lexical"}:
        return None
    if normalized in {"sentence-transformers", "sentence_transformers"}:
        if model_path is None:
            raise ValueError(
                "MLDI_TEXT_EMBEDDING_MODEL must point to a local model directory"
            )
        return SentenceTransformerTextEmbedder(model_path, device=device)
    raise ValueError(f"Unsupported text embedding provider: {provider}")
