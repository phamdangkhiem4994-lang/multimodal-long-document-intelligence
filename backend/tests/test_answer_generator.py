from app.reasoning.generator import GroundedAnswerGenerator


def test_table_answer_includes_requested_matching_footnote_with_provenance():
    box = {'x0': 100, 'y0': 120, 'x1': 150, 'y1': 132}
    evidence = [
        {'evidence_id': 'table', 'document_id': 'report', 'page': 11, 'type': 'table',
         'content': 'Chỉ tiêu | 2024\nCổ tức tiền mặt (*) | 2.741',
         'metadata': {'rows': [['Chỉ tiêu', '2024'], ['Cổ tức tiền mặt (*)', '2.741']],
                      'unit': 'tỷ VNĐ', 'cell_bboxes': [[None, None], [None, box]]}},
        {'evidence_id': 'note', 'document_id': 'report', 'page': 11, 'type': 'text',
         'content': 'Chú thích (*): Gồm cổ tức còn lại của năm trước và tạm ứng năm hiện tại.'},
        {'evidence_id': 'wrong', 'document_id': 'other', 'page': 11, 'type': 'text',
         'content': 'Chú thích (*): Khoản chi khác.'},
        {'evidence_id': 'other-page', 'document_id': 'report', 'page': 12, 'type': 'text',
         'content': 'Chú thích (*): Nội dung khác.'},
    ]
    generator = GroundedAnswerGenerator()
    result = generator.generate('Cổ tức tiền mặt năm 2024 là bao nhiêu và chú thích gồm những gì?', evidence)
    assert '2.741 tỷ VNĐ' in result['answer']
    assert 'Gồm cổ tức còn lại' in result['answer']
    assert result['metadata']['answer_evidence_ids'] == ['table', 'note']
    assert result['metadata']['selected_cells'][0]['bbox'] == box
    assert result['pages'] == [11]

    amount_only = generator.generate('Cổ tức tiền mặt năm 2024 là bao nhiêu?', evidence)
    assert amount_only['metadata']['answer_evidence_ids'] == ['table']
    assert 'Chú thích' not in amount_only['answer']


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


def test_who_question_prefers_ocr_dialogue_speaker_who_issues_request():
    evidence = [
        {
            "evidence_id": "page-6-summary-table",
            "page": 6,
            "type": "table",
            "score": 0.98,
            "provenance": ["pdf_native:table"],
            "content": "Yêu cầu Huy code API endpoint cho Wishlist.",
        },
        {
            "evidence_id": "page-6-ocr-dialogue",
            "page": 6,
            "type": "text",
            "score": 0.72,
            "provenance": ["ocr:tesseract"],
            "content": (
                "NAM Sáng nay tụi mình đã plan, mày làm UI trước, tao làm API.\n"
                "MINH Huy, hôm nay bạn code phần API endpoint cho Wishlist trước nhé."
            ),
        },
    ]

    result = GroundedAnswerGenerator().generate(
        "Ở trang 6, ai là người ra yêu cầu Huy code API endpoint cho Wishlist?",
        evidence,
    )

    assert result["answer"].lower().startswith("minh")
    assert "api endpoint" in result["answer"].lower()


def test_yes_no_question_synthesizes_negative_stance_from_subject_dialogue():
    evidence = [
        {
            "evidence_id": "page-18-question",
            "page": 18,
            "type": "text",
            "score": 0.82,
            "provenance": ["ocr:tesseract"],
            "content": "LINH An, bạn có thể pair programming với Bình thay vì làm thay không?",
        },
        {
            "evidence_id": "page-18-answer",
            "page": 18,
            "type": "text",
            "score": 0.78,
            "provenance": ["ocr:tesseract"],
            "content": (
                "AN Làm thay thì nhanh hơn, đảm bảo chất lượng hơn. "
                "SM không nên can thiệp quá sâu."
            ),
        },
    ]

    result = GroundedAnswerGenerator().generate(
        "Ở tình huống 3B trang 18, An có đồng ý pair programming với Bình hay không?",
        evidence,
    )

    assert result["answer"].lower().startswith("không")
    assert "an" in result["answer"].lower()
    assert "làm thay" in result["answer"].lower()


def test_yes_no_question_uses_ocr_stance_when_speaker_label_is_separate():
    evidence = [
        {
            "evidence_id": "page-18-question",
            "page": 18,
            "type": "paragraph",
            "score": 0.86,
            "provenance": ["ocr:tesseract"],
            "content": "LINH An, bạn có thể pair programming với Bình thay vì làm thay không?",
        },
        {
            "evidence_id": "page-18-speaker",
            "page": 18,
            "type": "paragraph",
            "score": 0.71,
            "provenance": ["ocr:tesseract"],
            "content": "AN",
        },
        {
            "evidence_id": "page-18-answer",
            "page": 18,
            "type": "paragraph",
            "score": 0.73,
            "provenance": ["ocr:tesseract"],
            "content": "Làm thay thì nhanh hơn, đảm bảo chất lượng hơn. SM không nên can thiệp quá sâu.",
        },
    ]

    result = GroundedAnswerGenerator().generate(
        "Ở tình huống 3B trang 18, An có đồng ý pair programming với Bình hay không?",
        evidence,
    )

    assert result["answer"].lower().startswith("không")
    assert "an" in result["answer"].lower()
    assert "làm thay" in result["answer"].lower()


def test_count_question_keeps_direct_ocr_fact_instead_of_generic_heading():
    evidence = [
        {
            "evidence_id": "page-22-heading",
            "page": 22,
            "type": "heading",
            "score": 0.96,
            "provenance": ["pdf_native:block"],
            "content": "TÌNH HUỐNG XỬ LÝ NHIỀU SỰ VIỆC",
        },
        {
            "evidence_id": "page-22-ocr-fact",
            "page": 22,
            "type": "text",
            "score": 0.70,
            "provenance": ["ocr:tesseract"],
            "content": "Sáng nay 5 sự việc\nxảy ra cùng lúc.",
        },
    ]

    result = GroundedAnswerGenerator().generate(
        "Ở tình huống trang 22, có bao nhiêu sự việc xảy ra cùng lúc?",
        evidence,
    )

    assert result["answer"] == "Sáng nay 5 sự việc xảy ra cùng lúc."


def test_visual_percentage_question_does_not_ground_chart_heading_without_value():
    evidence = [
        {
            "evidence_id": "chart-heading",
            "page": 53,
            "type": "text",
            "score": 0.95,
            "content": "Tỷ trọng doanh thu theo ngành của Dịch vụ CNTT cho thị trường nước ngoài",
        }
    ]

    result = GroundedAnswerGenerator().generate(
        "Trong biểu đồ tỷ trọng doanh thu theo ngành, Logistic chiếm bao nhiêu phần trăm?",
        evidence,
    )

    assert result["grounding_status"] == "unsupported"


def test_visual_billion_vnd_question_does_not_ground_chart_heading_without_value():
    evidence = [
        {
            "evidence_id": "chart-heading",
            "page": 51,
            "type": "text",
            "score": 0.95,
            "content": "Cơ cấu doanh thu theo khối Cơ cấu lợi nhuận trước thuế theo khối",
        }
    ]

    result = GroundedAnswerGenerator().generate(
        "Khối Viễn thông đóng góp bao nhiêu tỷ VNĐ và bao nhiêu phần trăm doanh thu 2024?",
        evidence,
    )

    assert result["grounding_status"] == "unsupported"


def test_formula_question_does_not_ground_section_heading_without_expression():
    evidence = [
        {
            "evidence_id": "metric-heading",
            "page": 7,
            "type": "text",
            "score": 0.9,
            "content": "Phần chỉ số đánh giá gồm Precision, Recall và F1-score.",
        }
    ]

    result = GroundedAnswerGenerator().generate(
        "Công thức F1 theo Precision P và Recall R được viết thế nào?",
        evidence,
    )

    assert result["grounding_status"] == "unsupported"
