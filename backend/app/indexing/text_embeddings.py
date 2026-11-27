from __future__ import annotations

import hashlib
import re
from functools import lru_cache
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

    def encode_document(self, text: str) -> list[float]:
        return self.encode(text)

    def encode_query(self, text: str) -> list[float]:
        return self.encode(text)


class SentenceTransformerTextEmbedder:
    """Lazy Sentence Transformers adapter that never accesses the network."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        query_prefix: str = "",
        document_prefix: str = "",
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.device = device
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.identifier = (
            f"sentence-transformers:{self.model_path.resolve()}"
            f":q={self.query_prefix!r}:d={self.document_prefix!r}"
        )
        self._model_factory = model_factory
        self._model = None
        self._cached_query = lru_cache(maxsize=64)(self._encode_query_vector)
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

    def _encode_text(self, text: str) -> list[float]:
        vector = self._load().encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vector, dtype=float).reshape(-1).tolist()

    def encode(self, text: str) -> list[float]:
        return self._encode_text(text)

    def encode_document(self, text: str) -> list[float]:
        return self._encode_text(f"{self.document_prefix}{text}")

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        """Batch document inference to avoid one model call per PDF block."""
        if not texts:
            return []
        vectors = self._load().encode(
            [f"{self.document_prefix}{text}" for text in texts],
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        values = np.asarray(vectors, dtype=float)
        if values.ndim != 2 or values.shape[0] != len(texts):
            raise ValueError("Text model returned an invalid embedding batch")
        return values.tolist()

    def _encode_query_vector(self, text: str) -> tuple[float, ...]:
        return tuple(self._encode_text(text))

    def encode_query(self, text: str) -> list[float]:
        return list(self._cached_query(f"{self.query_prefix}{text}"))


def create_text_embedder(
    provider: str,
    *,
    model_path: str | Path | None = None,
    device: str = "cpu",
    query_prefix: str = "",
    document_prefix: str = "",
):
    normalized = provider.strip().lower()
    if normalized in {"auto-e5", "auto_e5"}:
        if model_path is None or not Path(model_path).exists():
            return HashingTextEmbedder()
        return SentenceTransformerTextEmbedder(
            model_path,
            device=device,
            query_prefix=query_prefix or "query: ",
            document_prefix=document_prefix or "passage: ",
        )
    if normalized == "hashing":
        return HashingTextEmbedder()
    if normalized in {"none", "bm25", "lexical"}:
        return None
    if normalized in {"sentence-transformers", "sentence_transformers"}:
        if model_path is None:
            raise ValueError(
                "MLDI_TEXT_EMBEDDING_MODEL must point to a local model directory"
            )
        return SentenceTransformerTextEmbedder(
            model_path,
            device=device,
            query_prefix=query_prefix,
            document_prefix=document_prefix,
        )
    raise ValueError(f"Unsupported text embedding provider: {provider}")
