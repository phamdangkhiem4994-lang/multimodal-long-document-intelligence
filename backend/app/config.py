from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    data_dir: Path = Path("data")
    model_dir: Path = Path("models")
    runtime_profile: str = "development"
    text_embedding_provider: str = "auto-e5"
    text_embedding_model_path: Path | None = Path("models/text-embedding")
    text_embedding_device: str = "cpu"
    text_embedding_query_prefix: str = ""
    text_embedding_document_prefix: str = ""
    reranker_provider: str = "auto"
    reranker_model_path: Path | None = Path("models/reranker")
    reranker_device: str = "auto"
    reranker_batch_size: int = 4
    visual_embedding_provider: str = "none"
    visual_embedding_model_path: Path | None = None
    visual_embedding_device: str = "cpu"
    vlm_provider: str = "none"
    vlm_model_path: Path | None = None
    vlm_device: str = "auto"
    vlm_max_new_tokens: int = 64
    vlm_max_images: int = 2
    vector_store_provider: str = "numpy"
    ocr_provider: str = "auto"
    ocr_language: str = "vie+eng"
    tesseract_executable: Path | None = None
    tessdata_dir: Path | None = None
    layout_provider: str = "heuristic"
    llm_provider: str = "extractive"
    max_retrieval_rounds: int = 2
    top_k_sections: int = 8
    top_k_pages: int = 12
    top_k_elements: int = 20
    enable_bm25: bool = True
    enable_visual: bool = True
    enable_reranker: bool = True
    enable_evidence_graph: bool = True
    model_options: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "Settings":
        values: dict[str, Any] = {}
        mapping = {
            "MLDI_DATA_DIR": ("data_dir", Path),
            "MLDI_MODEL_DIR": ("model_dir", Path),
            "MLDI_RUNTIME_PROFILE": ("runtime_profile", str),
            "MLDI_TEXT_EMBEDDING_PROVIDER": ("text_embedding_provider", str),
            "MLDI_TEXT_EMBEDDING_MODEL": ("text_embedding_model_path", Path),
            "MLDI_TEXT_EMBEDDING_DEVICE": ("text_embedding_device", str),
            "MLDI_TEXT_EMBEDDING_QUERY_PREFIX": ("text_embedding_query_prefix", str),
            "MLDI_TEXT_EMBEDDING_DOCUMENT_PREFIX": ("text_embedding_document_prefix", str),
            "MLDI_RERANKER_PROVIDER": ("reranker_provider", str),
            "MLDI_RERANKER_MODEL": ("reranker_model_path", Path),
            "MLDI_RERANKER_DEVICE": ("reranker_device", str),
            "MLDI_RERANKER_BATCH_SIZE": ("reranker_batch_size", int),
            "MLDI_VISUAL_EMBEDDING_PROVIDER": ("visual_embedding_provider", str),
            "MLDI_VISUAL_EMBEDDING_MODEL": ("visual_embedding_model_path", Path),
            "MLDI_VISUAL_EMBEDDING_DEVICE": ("visual_embedding_device", str),
            "MLDI_VLM_PROVIDER": ("vlm_provider", str),
            "MLDI_VLM_MODEL": ("vlm_model_path", Path),
            "MLDI_VLM_DEVICE": ("vlm_device", str),
            "MLDI_VLM_MAX_NEW_TOKENS": ("vlm_max_new_tokens", int),
            "MLDI_VLM_MAX_IMAGES": ("vlm_max_images", int),
            "MLDI_VECTOR_STORE_PROVIDER": ("vector_store_provider", str),
            "MLDI_OCR_PROVIDER": ("ocr_provider", str),
            "MLDI_OCR_LANGUAGE": ("ocr_language", str),
            "MLDI_TESSERACT_EXECUTABLE": ("tesseract_executable", Path),
            "MLDI_TESSDATA_DIR": ("tessdata_dir", Path),
            "MLDI_LAYOUT_PROVIDER": ("layout_provider", str),
            "MLDI_LLM_PROVIDER": ("llm_provider", str),
        }
        for env_name, (field_name, converter) in mapping.items():
            raw = os.getenv(env_name)
            if raw is not None:
                values[field_name] = converter(raw)
        return cls(**values)
