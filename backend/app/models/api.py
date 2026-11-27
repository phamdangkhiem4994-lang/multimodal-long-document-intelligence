from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    document_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=50)
    claims: list[dict] = Field(default_factory=list)

    @field_validator('question')
    @classmethod
    def nonempty_question(cls, value):
        if not value.strip():
            raise ValueError('Câu hỏi không được để trống')
        return value.strip()


class IngestRequest(BaseModel):
    path: str = Field(min_length=1)


class WorkspaceQueryRequest(QueryRequest):
    document_ids: list[str] = Field(min_length=1, max_length=12)
