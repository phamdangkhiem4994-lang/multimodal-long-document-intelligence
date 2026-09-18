from app.models.answer import Answer, Claim, Evidence
from app.models.document import (
    BoundingBox,
    DocumentElement,
    DocumentIR,
    DocumentPage,
    DocumentRelation,
    DocumentSection,
)
from app.models.retrieval import RetrievalResult


def test_document_ir_round_trips_json():
    doc = DocumentIR(document_id="doc-1", title="Demo", page_count=1)
    restored = DocumentIR.model_validate_json(doc.model_dump_json())
    assert restored == doc


def test_answer_keeps_bbox_grounding():
    answer = Answer(
        answer="42",
        grounding_status="supported",
        reasoning_type="numeric",
        pages=[3],
        evidence=[
            Evidence(
                evidence_id="e1",
                document_id="d1",
                page=3,
                bbox=BoundingBox(x0=1, y0=2, x1=3, y1=4),
                type="table",
                content="42",
                provenance=["parser"],
            )
        ],
    )
    assert answer.evidence[0].bbox.x1 == 3


def test_document_contracts_keep_structure_and_provenance():
    element = DocumentElement(
        element_id="e1",
        type="text",
        page=1,
        bbox=BoundingBox(x0=10, y0=20, x1=110, y1=60),
        content="Revenue increased.",
        provenance=["pymupdf"],
    )
    page = DocumentPage(number=1, width=595, height=842, raw_text="Revenue increased.", elements=[element])
    section = DocumentSection(
        section_id="s1",
        title="Results",
        level=1,
        start_page=1,
        end_page=1,
        element_ids=["e1"],
    )
    relation = DocumentRelation(
        relation_id="r1",
        source_id="e1",
        target_id="s1",
        type="belongs_to",
        provenance=["structure_builder"],
    )
    doc = DocumentIR(
        document_id="d1",
        title="Annual Report",
        page_count=1,
        pages=[page],
        sections=[section],
        relations=[relation],
    )
    assert doc.pages[0].elements[0].provenance == ["pymupdf"]
    assert doc.relations[0].type == "belongs_to"


def test_retrieval_and_claim_contracts_are_extensible():
    hit = RetrievalResult(
        document_id="d1",
        score=0.75,
        source="bm25",
        level="element",
        element_id="e1",
        page=2,
        content="Net sales 120",
        provenance=["bm25"],
    )
    claim = Claim(
        claim_id="c1",
        text="Net sales were 120.",
        status="supported",
        evidence_ids=["e1"],
    )
    assert hit.source == "bm25"
    assert claim.status == "supported"
