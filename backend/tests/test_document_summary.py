"""Document-wide questions must use representative sections, not a QA snippet."""

from app.indexing.indexer import HierarchicalIndexer
from app.query.pipeline import QueryPipeline
from app.retrieval.service import HybridRetrievalService
from app.reasoning.document_summary import _compact, _heading_candidates
from app.reasoning.document_summary import is_document_summary_query
import pytest


@pytest.mark.parametrize("question", [
    "Summarize the methodology in this paper",
    "Tóm tắt phương pháp trong tài liệu này",
    "Summarize this paper's methodology",
    "Tóm tắt kết quả của báo cáo trong PDF",
    "What is this paper's methodology about?",
])
def test_focused_summary_is_not_document_overview(question):
    assert not is_document_summary_query(question)


@pytest.mark.parametrize("question", [
    "Summarize this paper", "Please summarize the entire document.",
    "Tóm tắt toàn bộ PDF", "Tóm tắt nội dung chính của tài liệu này",
    "Cái file PDF này chủ yếu nói về gì?", "What is this PDF mainly about?",
])
def test_whole_document_summary_intent_is_preserved(question):
    assert is_document_summary_query(question)


def test_summary_excerpt_truncation_closes_open_parenthetical():
    source = (
        "BỐI CẢNH: SHOPEASY SPRINT 5, NGÀY 6 Sprint đã chạy được 6/10 ngày "
        "Feature share Wishlist (được Mr. Hùng yêu cầu thêm) đang làm chậm tiến độ "
        "và ảnh hưởng đến mục tiêu Sprint của toàn đội."
    )
    excerpt = _compact(source, 111)

    assert "Feature share Wishlist" in excerpt
    assert excerpt.count("(") == excerpt.count(")")
    assert excerpt.endswith("…")


def _element(page: int, identity: str, kind: str, content: str, section: str = "") -> dict:
    return {
        "element_id": identity,
        "type": kind,
        "page": page,
        "section_id": section,
        "content": content,
        "bbox": {"x0": 30, "y0": 40, "x1": 520, "y1": 110},
    }


def _page(number: int, *elements: dict) -> dict:
    return {"number": number, "width": 595, "height": 842,
            "elements": list(elements), "raw_text": "\n".join(e["content"] for e in elements)}


def _scrum_document() -> dict:
    return {
        "document_id": "scrum", "title": "Chương III - Thực hiện dự án", "page_count": 24,
        "sections": [
            {"section_id": "objectives", "title": "Mục tiêu bài học", "start_page": 2, "end_page": 2},
            {"section_id": "roles", "title": "1. Bản đồ vai trò", "start_page": 3, "end_page": 4},
            {"section_id": "conflict", "title": "Tình huống: Ai đang làm sai?", "start_page": 5, "end_page": 13},
            {"section_id": "boundaries", "title": "Tình huống: Mờ ranh giới", "start_page": 17, "end_page": 20},
            {"section_id": "conclusion", "title": "Bảng tổng hợp ranh giới vai trò", "start_page": 24, "end_page": 24},
        ],
        "pages": [
            _page(1, _element(1, "cover", "heading", "Chương III - Thực hiện dự án")),
            _page(2, _element(2, "objective", "text", "Mục tiêu bài học: Phân biệt ranh giới quyền hạn của từng vai trò trong Scrum và Sprint. Nhận diện xung đột vai trò và đề xuất cách điều phối.", "objectives")),
            _page(3, _element(3, "roles", "heading", "1. Bản đồ vai trò", "roles"),
                  _element(3, "roles-body", "text", "Product Owner, Scrum Master và Developers có trách nhiệm khác nhau trong Sprint.", "roles")),
            _page(6, _element(6, "conflict", "heading", "Tình huống: Ai đang làm sai?", "conflict")),
            _page(18, _element(18, "boundaries", "heading", "Tình huống: Mờ ranh giới", "boundaries"),
                  _element(18, "dialogue", "text", "BÌNH Anh An ơi, em không biết cách implement cái pagination này.", "boundaries")),
            _page(24, _element(24, "conclusion", "heading", "Bảng tổng hợp ranh giới vai trò", "conclusion")),
        ],
    }


def test_document_summary_covers_multiple_sections_and_cites_real_elements():
    indexer = HierarchicalIndexer()
    indexer.index(_scrum_document())
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Cái file PDF này chủ yếu nói về gì?", document_id="scrum"
    )

    answer = result["answer"].casefold()
    assert result["grounding_status"] == "grounded"
    assert "scrum" in answer
    assert "ranh giới" in answer
    assert "vai trò" in answer
    assert "bản đồ" in answer
    assert "tình huống" in answer
    assert "pagination" not in answer
    ids = result["metadata"]["answer_evidence_ids"]
    assert 2 <= len(ids) <= 7
    assert all(indexer.evidence("scrum", key) is not None for key in ids)
    assert set(ids) == {item["evidence_id"] for item in result["evidence"]}
    assert len(set(result["pages"])) >= 3
    assert result["metadata"]["generator"] == "document-summary"


def test_document_summary_works_for_non_scrum_english_document():
    indexer = HierarchicalIndexer()
    indexer.index({
        "document_id": "research", "title": "Image retrieval research", "page_count": 10,
        "sections": [
            {"section_id": "architecture", "title": "2. Multi-modal architecture", "start_page": 4, "end_page": 6},
            {"section_id": "evaluation", "title": "3. Evaluation and results", "start_page": 8, "end_page": 10},
        ],
        "pages": [
            _page(1, _element(1, "abstract", "text", "Abstract: This paper studies document retrieval using visual features and text embeddings.")),
            _page(4, _element(4, "architecture", "heading", "2. Multi-modal architecture", "architecture")),
            _page(8, _element(8, "evaluation", "heading", "3. Evaluation and results", "evaluation")),
        ],
    })
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "What is this PDF mainly about?", document_id="research"
    )
    assert result["grounding_status"] == "grounded"
    assert "retrieval" in result["answer"].casefold()
    assert "architecture" in result["answer"].casefold()
    assert "evaluation" in result["answer"].casefold()
    assert len(result["pages"]) >= 2


def test_specific_page_question_does_not_trigger_document_summary():
    indexer = HierarchicalIndexer()
    indexer.index(_scrum_document())
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Tóm tắt nội dung trang 18 của tài liệu", document_id="scrum"
    )
    assert result["metadata"]["generator"] != "document-summary"


def test_unscoped_summary_with_many_documents_requests_document_selection():
    indexer = HierarchicalIndexer()
    indexer.index(_scrum_document())
    indexer.index({
        "document_id": "other", "title": "Báo cáo", "page_count": 1,
        "sections": [], "pages": [_page(1, _element(1, "other-text", "text", "Hoạt động dự án"))],
    })
    result = QueryPipeline(HybridRetrievalService(indexer)).run("Tóm tắt tài liệu này")
    assert result["grounding_status"] == "unsupported"
    assert "chọn" in result["answer"].casefold()
    assert result["metadata"]["answer_evidence_ids"] == []


def test_no_content_returns_unsupported_summary_without_fake_citations():
    indexer = HierarchicalIndexer()
    indexer.index({"document_id": "blank", "title": "File mới", "page_count": 1,
                   "pages": [_page(1)], "sections": []})
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Tóm tắt toàn bộ PDF", document_id="blank"
    )
    assert result["grounding_status"] == "unsupported"
    assert result["evidence"] == []
    assert result["metadata"]["answer_evidence_ids"] == []


def test_section_titles_found_even_when_pdf_parser_marks_them_as_text():
    indexer = HierarchicalIndexer()
    indexer.index({
        "document_id": "handout", "title": "Tài liệu hướng dẫn", "page_count": 8,
        "sections": [
            {"section_id": "a", "title": "1. Nhiệm vụ trong Sprint", "start_page": 3, "end_page": 4},
            {"section_id": "b", "title": "2. Tình huống xung đột vai trò", "start_page": 7, "end_page": 8},
        ],
        "pages": [
            _page(1, _element(1, "opening", "text", "Giới thiệu tài liệu: phân tích trách nhiệm của các thành viên Scrum và cách xử lý khi có xung đột vai trò.")),
            _page(3, _element(3, "chapter-a", "text", "1. Nhiệm vụ trong Sprint", "a")),
            _page(7, _element(7, "chapter-b", "text", "2. Tình huống xung đột vai trò", "b")),
        ],
    })
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Tài liệu này nói về nội dung gì?", document_id="handout"
    )
    assert result["grounding_status"] == "grounded"
    assert "sprint" in result["answer"].casefold()
    assert "tình huống" in result["answer"].casefold()
    assert {1, 3, 7} == set(result["pages"])


def test_document_summary_retains_source_provenance_for_pdf_navigation():
    document = _scrum_document()
    document["pages"][1]["elements"][0]["provenance"] = ["pdf:embedded_text"]
    indexer = HierarchicalIndexer()
    indexer.index(document)
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Tóm tắt toàn bộ PDF", document_id="scrum"
    )
    opening = next(item for item in result["evidence"] if item["evidence_id"] == "objective")
    assert "pdf:embedded_text" in opening["provenance"]
    assert opening["bbox"] == document["pages"][1]["elements"][0]["bbox"]


def test_summary_ignores_generic_and_fragmentary_headings_and_uses_body_content():
    document = _scrum_document()
    document["sections"].extend([
        {"section_id": "refs", "title": "Tham khảo", "start_page": 8, "end_page": 8},
        {"section_id": "fragment", "title": "Tình huống: ĐÂY LÀ", "start_page": 11, "end_page": 11},
        {"section_id": "fragment2", "title": "Tình huống: TẠI SAO SAI? — Áp lực & Xung", "start_page": 14, "end_page": 14},
    ])
    document["pages"].extend([
        _page(8, _element(8, "references", "heading", "Tham khảo")),
        _page(11, _element(11, "fragment", "heading", "Tình huống: ĐÂY LÀ")),
        _page(14, _element(14, "fragment2", "heading", "Tình huống: TẠI SAO SAI? — Áp lực & Xung")),
    ])
    indexer = HierarchicalIndexer()
    indexer.index(document)
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Cái file PDF này chủ yếu nói về gì?", document_id="scrum"
    )
    answer = result["answer"].casefold()
    assert "tham khảo" not in answer
    assert "đây là" not in answer
    assert "áp lực & xung" not in answer
    assert "product owner" in answer
    assert "scrum master" in answer
    assert "developers" in answer
    assert "roles-body" in result["metadata"]["answer_evidence_ids"]


def test_split_heading_is_completed_from_real_blocks_and_all_sources_are_cited():
    indexer = HierarchicalIndexer()
    indexer.index({
        "document_id": "environment", "title": "Environmental report", "page_count": 7,
        "sections": [
            {"section_id": "impact", "title": "2. Đánh giá tác động môi trường", "start_page": 2, "end_page": 4},
            {"section_id": "mitigation", "title": "3. Giải pháp giảm thiểu", "start_page": 5, "end_page": 7},
        ],
        "pages": [
            _page(2, _element(2, "impact-part-a", "text", "2. Đánh giá tác động", "impact"),
                  _element(2, "impact-part-b", "text", "môi trường", "impact"),
                  _element(2, "impact-body", "text", "Nghiên cứu đánh giá nồng độ khí thải và tác động đến chất lượng nước bằng dữ liệu quan trắc.", "impact")),
            _page(5, _element(5, "mitigation-heading", "heading", "3. Giải pháp giảm thiểu", "mitigation"),
                  _element(5, "mitigation-body", "text", "Phân tích giải pháp xử lý nước thải và giảm khí thải để bảo vệ sức khỏe cộng đồng.", "mitigation")),
        ],
    })
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Tóm tắt toàn bộ PDF", document_id="environment"
    )
    assert "đánh giá tác động môi trường" in result["answer"].casefold()
    assert "khí thải" in result["answer"].casefold()
    assert "giải pháp giảm thiểu" in result["answer"].casefold()
    ids = result["metadata"]["answer_evidence_ids"]
    assert "impact-body" in ids
    assert "mitigation-body" in ids
    assert all(indexer.evidence("environment", key) is not None for key in ids)
    assert all(item["bbox"] for item in result["evidence"])
    assert all(item["page"] in {2, 5} for item in result["evidence"])


def test_heading_free_report_summarizes_multiple_real_body_paragraphs():
    indexer = HierarchicalIndexer()
    indexer.index({
        "document_id": "plain", "title": "Project technical brief", "page_count": 9,
        "sections": [],
        "pages": [
            _page(1, _element(1, "p1", "text", "The project builds a distributed sensor network with automated fault detection for industrial equipment.")),
            _page(4, _element(4, "p4", "text", "Our evaluation measures energy consumption and reliability over a six month deployment.")),
            _page(9, _element(9, "p9", "text", "Results describe maintenance savings and practical limitations of the monitoring platform.")),
        ],
    })
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "What is this PDF mainly about?", document_id="plain"
    )
    assert result["grounding_status"] == "grounded"
    assert "sensor network" in result["answer"].casefold()
    assert "energy consumption" in result["answer"].casefold()
    assert "maintenance savings" in result["answer"].casefold()
    assert set(result["metadata"]["answer_evidence_ids"]) == {"p1", "p4", "p9"}


def test_unsectioned_heading_and_following_paragraph_both_support_summary():
    indexer = HierarchicalIndexer()
    indexer.index({
        "document_id": "research-plain", "title": "Systems study", "page_count": 4,
        "sections": [],
        "pages": [
            _page(1, _element(1, "method", "heading", "Experimental methodology"),
                  _element(1, "method-body", "text", "A network of wireless sensors samples temperatures every hour and uses calibrated reference measurements.")),
            _page(4, _element(4, "results", "heading", "Quantitative evaluation results"),
                  _element(4, "results-body", "text", "The controlled experiment shows lower power consumption and more reliable anomaly detection.")),
        ],
    })
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "What is this PDF mainly about?", document_id="research-plain"
    )
    answer = result["answer"].casefold()
    assert result["grounding_status"] == "grounded"
    assert "wireless sensors" in answer
    assert "power consumption" in answer
    assert set(result["metadata"]["answer_evidence_ids"]) == {
        "method", "method-body", "results", "results-body",
    }


def test_summary_extractive_claims_link_only_to_their_actual_source_elements():
    indexer = HierarchicalIndexer()
    indexer.index(_scrum_document())
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Tóm tắt toàn bộ PDF", document_id="scrum"
    )
    claims = result["claims"]
    assert len(claims) >= 3
    assert all(claim["status"] == "supported" for claim in claims)
    assert all(claim["text"] in result["answer"] for claim in claims)
    assert all(claim["evidence_ids"] for claim in claims)
    cited = {item["evidence_id"] for item in result["evidence"]}
    assert all(set(claim["evidence_ids"]) <= cited for claim in claims)
    assert any(claim["evidence_ids"] == ["objective"] for claim in claims)
    assert any("roles-body" in claim["evidence_ids"] for claim in claims)


def test_compound_headings_without_body_are_not_treated_as_complete_topics():
    document = {
        "document_id": "notes", "title": "Operations overview", "page_count": 3,
        "sections": [
            {"section_id": "a", "title": "Threat model: Data exfiltration — malicious inputs", "start_page": 1, "end_page": 1},
            {"section_id": "b", "title": "Situation: Why did this fail? — Risk & Ops", "start_page": 2, "end_page": 2},
            {"section_id": "c", "title": "Case: Regression", "start_page": 3, "end_page": 3},
        ],
        "pages": [
            _page(1, _element(1, "a", "heading", "Threat model: Data exfiltration — malicious inputs"),
                  _element(1, "body-a", "text", "The attack model describes malicious requests and database isolation against unauthorized access.")),
            _page(2, _element(2, "b", "heading", "Situation: Why did this fail? — Risk & Ops")),
            _page(3, _element(3, "c", "heading", "Case: Regression")),
        ],
    }
    choices = _heading_candidates(document)
    headings = [title for title, _ in choices]
    assert "Threat model: Data exfiltration — malicious inputs" in headings
    assert "Situation: Why did this fail? — Risk & Ops" not in headings
    assert "Case: Regression" in headings


def test_split_scenario_headings_are_completed_and_exercise_prompts_not_topics():
    document = {
        "document_id": "scenario", "title": "Scrum workshop", "page_count": 24,
        "sections": [
            {"section_id": "s1", "title": "Tình huống: Ai đang làm", "start_page": 6, "end_page": 6},
            {"section_id": "s2", "title": "Tình huống: TẠI SAO SAI? — Áp lực & Xung", "start_page": 11, "end_page": 11},
            {"section_id": "q", "title": "Câu hỏi tư duy cho tình huống số 2", "start_page": 13, "end_page": 13},
            {"section_id": "s3", "title": "Tình huống: ĐÂY LÀ", "start_page": 17, "end_page": 17},
        ],
        "pages": [
            _page(6, _element(6, "s1a", "heading", "Tình huống: Ai đang làm", "s1"),
                  _element(6, "s1b", "heading", "sai?", "s1"),
                  _element(6, "s1body", "text", "Bối cảnh Sprint: Product Owner nhận yêu cầu từ stakeholder nhưng Developers kiểm soát kế hoạch Sprint.", "s1")),
            _page(11, _element(11, "s2a", "heading", "Tình huống: TẠI SAO SAI? — Áp lực & Xung", "s2"),
                  _element(11, "s2b", "heading", "đột vai trò", "s2"),
                  _element(11, "s2body", "text", "Xung đột giữa Scrum Master, Product Owner và Developers khiến việc giao nhiệm vụ trở nên mơ hồ.", "s2")),
            _page(13, _element(13, "q-heading", "heading", "Câu hỏi tư duy cho tình huống số 2", "q"),
                  _element(13, "q-body", "text", "Hãy viết câu trả lời của bạn vào giấy và trao đổi với những người tham gia khóa học.", "q")),
            _page(17, _element(17, "s3a", "heading", "Tình huống: ĐÂY LÀ", "s3"),
                  _element(17, "s3b", "heading", "SAI HAY ĐÚNG? —", "s3"),
                  _element(17, "s3c", "heading", "Mờ ranh giới", "s3"),
                  _element(17, "s3body", "text", "Bài học về ranh giới quyền hạn khi Scrum Team đề xuất thay đổi cách tổ chức công việc.", "s3")),
        ],
    }

    topics = _heading_candidates(document)
    titles = [title for title, _ in topics]
    assert "Tình huống: Ai đang làm sai?" in titles
    assert "Tình huống: TẠI SAO SAI? — Áp lực & Xung đột vai trò" in titles
    assert "Tình huống: ĐÂY LÀ SAI HAY ĐÚNG? — Mờ ranh giới" in titles
    assert not any("Câu hỏi tư duy" in title for title in titles)
    assert not any(title == "Tình huống: Ai đang làm" for title in titles)
    citation_sets = [
        {item["evidence_id"] for item in evidence} for _, evidence in topics
    ]
    assert {"s1a", "s1b", "s1body"} in citation_sets
    assert {"s2a", "s2b", "s2body"} in citation_sets
    assert {"s3a", "s3b", "s3c", "s3body"} in citation_sets


def test_separate_objective_heading_uses_following_real_paragraph_as_intro():
    indexer = HierarchicalIndexer()
    indexer.index({
        "document_id": "course", "title": "Project roles", "page_count": 6,
        "sections": [],
        "pages": [
            _page(2, _element(2, "objectives-heading", "heading", "Mục tiêu bài học"),
                  _element(2, "objectives-body", "text", "Phân biệt Product Owner, Scrum Master và Developers, nhận diện trách nhiệm của từng vai trò trong Sprint.")),
            _page(4, _element(4, "roles-heading", "heading", "Trách nhiệm trong Sprint"),
                  _element(4, "roles-body", "text", "Developers tự tổ chức kế hoạch để hoàn thành Sprint Goal, còn Product Owner quản lý Product Backlog.")),
        ],
    })
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Tóm tắt toàn bộ PDF", document_id="course"
    )
    assert result["grounding_status"] == "grounded"
    assert "Product Owner, Scrum Master và Developers" in result["answer"]
    assert result["claims"][0]["claim_id"] == "summary:intro"
    assert result["claims"][0]["evidence_ids"] == ["objectives-body"]
    assert "objectives-heading" not in result["metadata"]["answer_evidence_ids"]


def test_overlapping_section_fragments_are_not_separate_summary_topics():
    """A layout split must not promote already-cited heading tails to topics."""
    document = {
        "document_id": "overlap", "title": "Scrum workshop", "page_count": 24,
        "sections": [
            {"section_id": "scenario", "title": "Tình huống: TẠI SAO SAI? — Áp lực & Xung", "start_page": 11, "end_page": 12},
            {"section_id": "tail", "title": "đột vai trò", "start_page": 11, "end_page": 12},
            {"section_id": "boundary", "title": "Tình huống: ĐÂY LÀ", "start_page": 17, "end_page": 17},
            {"section_id": "middle", "title": "SAI HAY ĐÚNG? —", "start_page": 17, "end_page": 17},
            {"section_id": "end", "title": "Mờ ranh giới", "start_page": 17, "end_page": 18},
        ],
        "pages": [
            _page(11, _element(11, "h1", "heading", "Tình huống: TẠI SAO SAI? — Áp lực & Xung", "scenario"),
                  _element(11, "h2", "heading", "đột vai trò", "tail"),
                  _element(11, "body-11", "text", "Xung đột giữa Product Owner, Scrum Master và Developers trong Sprint.")),
            _page(17, _element(17, "h3", "heading", "Tình huống: ĐÂY LÀ", "boundary"),
                  _element(17, "h4", "heading", "SAI HAY ĐÚNG? —", "middle"),
                  _element(17, "h5", "heading", "Mờ ranh giới", "end"),
                  _element(17, "body-17", "text", "Tình huống phân biệt vai trò và quyền hạn trong Scrum Team.")),
        ],
    }
    topics = _heading_candidates(document)
    titles = [title for title, _ in topics]
    assert "Tình huống: TẠI SAO SAI? — Áp lực & Xung đột vai trò" in titles
    assert "Tình huống: ĐÂY LÀ SAI HAY ĐÚNG? — Mờ ranh giới" in titles
    assert "đột vai trò" not in titles
    assert "Mờ ranh giới" not in titles
    assert "SAI HAY ĐÚNG? — Mờ ranh giới" not in titles


def test_medium_document_summary_covers_all_seven_distinct_sections():
    headings = [
        "Core workflow", "Roles and permissions", "Planning constraints",
        "Implementation details", "Operational scenarios",
        "Validation results", "Final recommendations",
    ]
    indexer = HierarchicalIndexer()
    indexer.index({
        "document_id": "guide", "title": "Team process handbook", "page_count": 24,
        "sections": [
            {"section_id": f"s{i}", "title": heading,
             "start_page": i * 3, "end_page": i * 3}
            for i, heading in enumerate(headings, start=1)
        ],
        "pages": [
            _page(i * 3, _element(i * 3, f"h{i}", "heading", heading, f"s{i}"),
                  _element(i * 3, f"b{i}", "text", f"This section describes {heading.lower()} with specific procedures and context.", f"s{i}"))
            for i, heading in enumerate(headings, start=1)
        ],
    })
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Summarize the entire document", document_id="guide"
    )
    answer = result["answer"].casefold()
    assert result["grounding_status"] == "grounded"
    assert all(title.casefold() in answer for title in headings)
    assert len(result["claims"]) == 7
    assert set(result["pages"]) == {3, 6, 9, 12, 15, 18, 21}


def test_objective_bullets_are_summarized_together_with_individual_evidence():
    indexer = HierarchicalIndexer()
    indexer.index({
        "document_id": "course-bullets", "title": "Teamwork course", "page_count": 6,
        "sections": [],
        "pages": [
            _page(2,
                  _element(2, "objectives", "heading", "Mục tiêu bài học"),
                  _element(2, "counter", "text", "4 mục tiêu học tập"),
                  _element(2, "goal-1", "text", "•Phân biệt trách nhiệm của các vai trò trong Sprint."),
                  _element(2, "goal-2", "text", "•Nhận diện xung đột vai trò và nguyên nhân."),
                  _element(2, "goal-3", "text", "•Đề xuất cách điều phối khi quyền hạn mơ hồ."),
                  _element(2, "goal-4", "text", "•Hiểu vì sao Scrum thiết kế vai trò như vậy.")),
            _page(4, _element(4, "topic", "heading", "Đánh giá quy trình Sprint"),
                  _element(4, "body", "text", "Teams evaluate their sprint workflow using evidence.")),
        ],
    })
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Tóm tắt toàn bộ PDF", document_id="course-bullets"
    )
    intro = next(c for c in result["claims"] if c["claim_id"] == "summary:intro")
    assert intro["evidence_ids"] == ["goal-1", "goal-2", "goal-3", "goal-4"]
    assert "Phân biệt" in result["answer"]
    assert "Nhận diện" in result["answer"]
    assert "Đề xuất" in result["answer"]
    assert "Hiểu vì sao" in result["answer"]
    assert "counter" not in result["metadata"]["answer_evidence_ids"]


def test_section_overview_prefers_context_to_an_individual_dialogue():
    doc = {
        "document_id": "scenario", "title": "Workshop", "page_count": 5,
        "sections": [{"section_id": "s", "title": "Tình huống: Vai trò bị vi phạm", "start_page": 3, "end_page": 3}],
        "pages": [_page(3,
            _element(3, "heading", "heading", "Tình huống: Vai trò bị vi phạm", "s"),
            _element(3, "context", "text", "BỐI CẢNH: Nhóm đang thực hiện Sprint Goal và cần phân biệt quyền quyết định của Product Owner và Developers.", "s"),
            _element(3, "dialogue", "text", "NAM (nhắn Huy) Tôi không hiểu tại sao hôm qua anh lại thay đổi nhiệm vụ của tôi và bắt tôi phải hoàn thành ngay lập tức, dù kế hoạch đã được chốt trước cuộc họp.", "s"),
        )],
    }
    candidates = _heading_candidates(doc)
    assert candidates[0][0] == "Tình huống: Vai trò bị vi phạm"
    assert [x["evidence_id"] for x in candidates[0][1]] == ["heading", "context"]


def test_section_summary_prefers_relevant_short_context_to_long_generic_paragraph():
    """Section importance is determined by its subject, not raw text length."""
    indexer = HierarchicalIndexer()
    indexer.index({
        "document_id": "technical", "title": "Engineering guide", "page_count": 3,
        "sections": [
            {"section_id": "security", "title": "Security threat model",
             "start_page": 2, "end_page": 2},
            {"section_id": "deployment", "title": "Deployment readiness",
             "start_page": 3, "end_page": 3},
        ],
        "pages": [_page(2,
            _element(2, "security-heading", "heading", "Security threat model", "security"),
            _element(2, "security-body", "text",
                     "The security threat model identifies malicious inputs and access control risks.",
                     "security"),
            _element(2, "boilerplate", "text",
                     "The organization reserves the right to revise this document "
                     "without prior notice, and readers should consult the most current "
                     "release for complete information about the documentation process, "
                     "publication schedule, access conditions, and organizational policies.",
                     "security"),
        ), _page(3, _element(3, "deploy-heading", "heading", "Deployment readiness", "deployment"),
                 _element(3, "deploy-body", "text",
                          "Deployment readiness checks verify the application's runtime requirements and monitoring configuration.",
                          "deployment"))],
    })
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Summarize the entire document", document_id="technical"
    )
    assert result["grounding_status"] == "grounded"
    assert "malicious inputs" in result["answer"]
    assert "reserves the right" not in result["answer"]
    assert "security-body" in result["metadata"]["answer_evidence_ids"]
    assert "boilerplate" not in result["metadata"]["answer_evidence_ids"]


def test_split_heading_without_body_is_not_echoed_as_its_own_description():
    """All source heading blocks remain cited without duplicating their suffix."""
    indexer = HierarchicalIndexer()
    indexer.index({
        "document_id": "slides", "title": "Training material", "page_count": 3,
        "sections": [],
        "pages": [
            _page(1, _element(1, "first", "heading", "Practical techniques for"),
                  _element(1, "first-tail", "heading", "team coordination")),
            _page(3, _element(3, "second", "heading", "Summary of findings")),
        ],
    })
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Summarize the entire document", document_id="slides"
    )
    assert result["grounding_status"] == "grounded"
    assert result["answer"].count("team coordination") == 1
    assert {"first", "first-tail"} <= set(result["metadata"]["answer_evidence_ids"])


def test_long_document_chooses_supported_topics_across_its_sections():
    """Sampling should not discard all useful sections between fixed indices."""
    indexer = HierarchicalIndexer()
    informative_pages = {2, 5, 8, 11}
    pages = []
    for number in range(1, 13):
        elements = [_element(number, f"h{number}", "heading",
                             f"Process phase {number} responsibilities")]
        if number in informative_pages:
            elements.append(_element(
                number, f"body{number}", "text",
                f"Process phase {number} responsibilities include reviewing "
                f"the evidence, coordinating the work, and validating "
                f"the results with the delivery team.",
            ))
        pages.append(_page(number, *elements))
    indexer.index({
        "document_id": "workflow", "title": "Operations process", "page_count": 12,
        "sections": [], "pages": pages,
    })
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Summarize the entire document", document_id="workflow"
    )
    ids = set(result["metadata"]["answer_evidence_ids"])
    assert result["grounding_status"] == "grounded"
    assert all(f"body{number}" in ids for number in informative_pages)
    assert len([claim for claim in result["claims"] if claim["claim_id"].startswith("summary:topic:")]) == 8


def test_summary_does_not_use_exercise_instructions_as_section_explanation():
    indexer = HierarchicalIndexer()
    indexer.index({
        "document_id": "workshop", "title": "Agile delivery", "page_count": 3,
        "sections": [
            {"section_id": "roles", "title": "1. Bản đồ vai trò", "start_page": 1, "end_page": 1},
            {"section_id": "planning", "title": "2. Sprint planning", "start_page": 2, "end_page": 2},
        ],
        "pages": [
            _page(1,
                _element(1, "roles-heading", "heading", "1. Bản đồ vai trò", "roles"),
                _element(1, "prompt", "text", "Trong một dự án, ai có quyền quyết định những yêu cầu nào được ưu tiên?", "roles"),
                _element(1, "instruction", "text",
                         "Mỗi cá nhân tự viết 3 câu trả lời này vào giấy, tự đánh giá "
                         "phán đoán của mình rồi thảo luận với các bạn trong lớp.", "roles"),
            ),
            _page(2,
                _element(2, "planning-heading", "heading", "2. Sprint planning", "planning"),
                _element(2, "planning-explanation", "text",
                         "Sprint planning establishes a Sprint Goal and helps the delivery team plan the work.", "planning"),
            ),
        ],
    })
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Tóm tắt toàn bộ PDF", document_id="workshop"
    )
    assert result["grounding_status"] == "grounded"
    assert "Bản đồ vai trò" in result["answer"]
    assert "Sprint Goal" in result["answer"]
    assert "Mỗi cá nhân" not in result["answer"]
    assert "ai có quyền" not in result["answer"]
    assert "instruction" not in result["metadata"]["answer_evidence_ids"]
    assert "prompt" not in result["metadata"]["answer_evidence_ids"]


def test_summary_does_not_present_table_cell_as_section_explanation():
    indexer = HierarchicalIndexer()
    indexer.index({
        "document_id": "rules", "title": "Team roles", "page_count": 2,
        "sections": [
            {"section_id": "roles", "title": "Role responsibility matrix", "start_page": 1, "end_page": 1},
            {"section_id": "summary", "title": "Review principles", "start_page": 2, "end_page": 2},
        ],
        "pages": [
            _page(1,
                _element(1, "matrix-heading", "heading", "Role responsibility matrix", "roles"),
                _element(1, "isolated-cell", "text",
                         "Direct stakeholder requests and unapproved backlog changes", "roles"),
                _element(1, "role-table", "table",
                         "Role | Allowed | Disallowed\nDeveloper | Own implementation | "
                         "Direct stakeholder requests and unapproved backlog changes", "roles"),
            ),
            _page(2,
                _element(2, "review-heading", "heading", "Review principles", "summary"),
                _element(2, "review-body", "text",
                         "Teams review accountability during each sprint retrospective.", "summary"),
            ),
        ],
    })
    result = QueryPipeline(HybridRetrievalService(indexer)).run(
        "Summarize the entire document", document_id="rules"
    )
    assert result["grounding_status"] == "grounded"
    assert "Role responsibility matrix" in result["answer"]
    assert "unapproved backlog changes" not in result["answer"]
    assert "isolated-cell" not in result["metadata"]["answer_evidence_ids"]
    assert "role-table" in result["metadata"]["answer_evidence_ids"]
