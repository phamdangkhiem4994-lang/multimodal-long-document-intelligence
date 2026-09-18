from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)


class BoundingBox(ContractModel):
    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode="after")
    def validate_order(self) -> "BoundingBox":
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("bounding box maximums must be >= minimums")
        return self

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


class DocumentElement(ContractModel):
    element_id: str
    type: str
    page: int
    bbox: BoundingBox | None = None
    content: str = ""
    caption: str | None = None
    section_id: str | None = None
    parent_id: str | None = None
    child_ids: list[str] = Field(default_factory=list)
    embedding_ids: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    provenance: list[str] = Field(default_factory=list)


class DocumentPage(ContractModel):
    number: int
    width: float
    height: float
    raw_text: str = ""
    elements: list[DocumentElement] = Field(default_factory=list)
    summary: str | None = None
    image_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    provenance: list[str] = Field(default_factory=list)


class DocumentSection(ContractModel):
    section_id: str
    title: str
    level: int = 1
    start_page: int
    end_page: int
    summary: str | None = None
    element_ids: list[str] = Field(default_factory=list)
    parent_section_id: str | None = None
    child_section_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    provenance: list[str] = Field(default_factory=list)


class DocumentRelation(ContractModel):
    relation_id: str
    source_id: str
    target_id: str
    type: str
    weight: float = 1.0
    metadata: dict[str, Any] = Field(default_factory=dict)
    provenance: list[str] = Field(default_factory=list)


class DocumentIR(ContractModel):
    document_id: str
    title: str
    page_count: int
    source_path: str | None = None
    sha256: str | None = None
    pages: list[DocumentPage] = Field(default_factory=list)
    sections: list[DocumentSection] = Field(default_factory=list)
    relations: list[DocumentRelation] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    provenance: list[str] = Field(default_factory=list)
    model_version: str = "1"
    config_version: str = "1"

    def element_by_id(self, element_id: str) -> DocumentElement | None:
        for page in self.pages:
            for element in page.elements:
                if element.element_id == element_id:
                    return element
        return None

    def section_by_id(self, section_id: str) -> DocumentSection | None:
        return next((s for s in self.sections if s.section_id == section_id), None)


DocumentIR.model_rebuild()

