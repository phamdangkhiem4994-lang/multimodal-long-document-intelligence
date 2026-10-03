"""Module boundaries for five-member parallel development."""
from typing import Protocol
from app.models.document import DocumentIR
from app.models.answer import Answer, Evidence


class DocumentParser(Protocol):
    def ingest(self, path: str) -> DocumentIR | dict: ...


class TextEmbedder(Protocol):
    def encode(self, text: str) -> list[float]: ...


class EvidenceRetriever(Protocol):
    def search(self, query: str, top_k: int = 5, document_id: str | None = None): ...

    def expand(self, evidence: list[dict]) -> list[dict]: ...


class AnswerGenerator(Protocol):
    def generate(self, query: str, evidence: list[dict]) -> Answer | dict: ...
