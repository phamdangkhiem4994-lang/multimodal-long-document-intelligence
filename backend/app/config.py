from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    data_dir: Path = Path("data")
    runtime_profile: str = "development"
    text_embedding_provider: str = "hashing"
    text_embedding_model_path: Path | None = None
    text_embedding_device: str = "cpu"
    visual_embedding_provider: str = "local"
    vector_store_provider: str = "numpy"
    ocr_provider: str = "noop"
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
            "MLDI_RUNTIME_PROFILE": ("runtime_profile", str),
            "MLDI_TEXT_EMBEDDING_PROVIDER": ("text_embedding_provider", str),
            "MLDI_TEXT_EMBEDDING_MODEL": ("text_embedding_model_path", Path),
            "MLDI_TEXT_EMBEDDING_DEVICE": ("text_embedding_device", str),
            "MLDI_VISUAL_EMBEDDING_PROVIDER": ("visual_embedding_provider", str),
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
