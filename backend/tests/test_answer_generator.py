from app.reasoning.generator import GroundedAnswerGenerator


def test_numbered_question_extracts_matching_item_from_best_evidence():
    evidence = [
        {
            "evidence_id": "programming",
            "page": 2,
            "type": "text",
            "score": 0.38,
            "content": (
                "13. Thử truyền một Point vào phương thức. "
                "14. Tạo một danh sách ArrayList<Point> và tìm điểm lớn nhất. "
                "15. Tạo một mảng các Line."
            ),
        },
        {
            "evidence_id": "theory",
            "page": 1,
            "type": "text",
            "score": 0.55,
            "content": (
                "13. Tại sao cần nhiều phương thức khởi tạo? "
                "14. Biến static là gì? Ứng dụng của static trong bài toán đoạn thẳng (LINE)? "
                "15. Tại sao các điểm đỉnh dùng khởi tạo không tham số?"
            ),
        },
    ]

    result = GroundedAnswerGenerator().generate(
        "Câu hỏi lý thuyết số 14 hỏi về nội dung gì?", evidence
    )

    assert result["answer"] == (
        "14. Biến static là gì? Ứng dụng của static trong bài toán đoạn thẳng (LINE)?"
    )


def test_answer_request_reports_when_document_only_contains_the_question():
    evidence = [
        {
            "evidence_id": "questions",
            "page": 1,
            "type": "text",
            "score": 0.8,
            "content": (
                "1. Phương thức khởi tạo (constructor) là gì? Nó có đặc điểm gì so với "
                "phương thức thông thường? 2. Trình bày sự khác biệt giữa các constructor."
            ),
        }
    ]

    result = GroundedAnswerGenerator().generate(
        "Câu hỏi số 1 là gì và đáp án đúng là gì?", evidence
    )

    assert "1. Phương thức khởi tạo (constructor) là gì?" in result["answer"]
    assert "không cung cấp đáp án" in result["answer"].lower()


def test_natural_language_query_selects_relevant_numbered_item_instead_of_whole_chunk():
    evidence = [
        {
            "evidence_id": "theory",
            "page": 1,
            "type": "text",
            "score": 0.72,
            "content": (
                "13. Tại sao cần nhiều phương thức khởi tạo khác nhau trong một lớp? "
                "14. Biến static là gì? Ứng dụng của static trong bài toán đoạn thẳng (LINE)? "
                "15. Tại sao các điểm đỉnh dùng khởi tạo không tham số?"
            ),
        },
        {
            "evidence_id": "programming",
            "page": 2,
            "type": "text",
            "score": 0.61,
            "content": (
                "13. Thử truyền một Point vào phương thức. "
                "14. Tạo một danh sách ArrayList<Point> và tìm điểm lớn nhất. "
                "15. Tạo một mảng các Line."
            ),
        },
    ]

    result = GroundedAnswerGenerator().generate(
        "Biến static là gì và được ứng dụng thế nào trong bài toán Line?", evidence
    )

    assert result["answer"] == (
        "14. Biến static là gì? Ứng dụng của static trong bài toán đoạn thẳng (LINE)?"
    )


def test_generator_trusts_top_item_level_evidence_after_reranking():
    evidence = [
        {
            "evidence_id": "theory-14",
            "page": 1,
            "type": "text",
            "level": "item",
            "score": 0.92,
            "content": "14. Biến static là gì? Ứng dụng của static trong bài toán Line?",
        },
        {
            "evidence_id": "programming-6",
            "page": 2,
            "type": "text",
            "level": "item",
            "score": 0.70,
            "content": "6. Viết phương thức trong lớp Line để trả về đoạn thẳng dài hơn.",
        },
    ]

    result = GroundedAnswerGenerator().generate(
        "Trong phần lý thuyết, mục nào nói về biến dùng chung cho cả lớp Line?",
        evidence,
    )

    assert result["answer"].startswith("14. Biến static")
