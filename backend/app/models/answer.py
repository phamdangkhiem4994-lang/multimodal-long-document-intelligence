from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .document import BoundingBox


class AnswerContract(BaseModel):
    model_config = ConfigDict(extra="allow")


class Evidence(AnswerContract):
    evidence_id: str
    document_id: str
    page: int
    bbox: BoundingBox | None = None
    type: str
    content: str
    section_id: str | None = None
    score: float | None = None
    provenance: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Claim(AnswerContract):
    claim_id: str
    text: str
    status: str = "unsupported"
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Answer(AnswerContract):
    answer: str
    confidence: float = 0.0
    grounding_status: str = "unsupported"
    reasoning_type: str = "extractive"
    pages: list[int] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    confidence_components: dict[str, float] = Field(default_factory=dict)
    query_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

