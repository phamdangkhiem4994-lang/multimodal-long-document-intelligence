from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .document import BoundingBox


class RetrievalResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    document_id: str
    score: float
    source: str
    level: str
    content: str = ""
    section_id: str | None = None
    page: int | None = None
    element_id: str | None = None
    bbox: BoundingBox | None = None
    query_id: str | None = None
    rank: int | None = None
    modalities: list[str] = Field(default_factory=list)
    provenance: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

