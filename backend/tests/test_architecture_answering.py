"""Regression cases using wording from a Vietnamese Neo4j architecture paper."""

from app.reasoning.generator import GroundedAnswerGenerator


def test_enumerated_modules_win_over_summary_with_more_query_overlap():
    question = 'Hệ thống tra cứu kiến thức Cơ sở dữ liệu trên Neo4j có những module chính nào?'
    evidence = [
        {'evidence_id': 'overview', 'page': 8, 'type': 'text', 'score': 0.99,
         'content': 'Nghiên cứu xây dựng hệ thống tra cứu kiến thức Cơ sở dữ liệu trên Neo4j, hỗ trợ truy vấn.'},
        {'evidence_id': 'architecture', 'page': 2, 'type': 'text', 'score': 0.31,
         'content': ('Hệ thống gồm bốn module chính: (1) KG Construction, (2) Graph Storage '
                     '(Neo4j), (3) Semantic Query Engine và (4) User Interface (UI), '
                     'tổ chức theo mô hình client–server với RESTful API.')},
    ]
    result = GroundedAnswerGenerator().generate(question, evidence)
    assert all(term in result['answer'] for term in (
        'KG Construction', 'Graph Storage', 'Semantic Query Engine', 'User Interface'))
    assert '(3) Semantic Query Engine;' in result['answer']
    assert 'tổ chức theo mô hình' not in result['answer']
    assert result['metadata']['answer_evidence_ids'] == ['architecture']
    assert result['pages'] == [2]


def test_enumerated_components_spanning_adjacent_blocks_keep_both_citations():
    evidence = [
        {'evidence_id': 'doc:page:2:block:9', 'document_id': 'doc', 'page': 2,
         'type': 'text', 'content': 'Hệ thống gồm bốn module chính: (1) KG Construction, (2) Graph Storage (Neo4j), (3)'},
        {'evidence_id': 'doc:page:2:block:10', 'document_id': 'doc', 'page': 2,
         'type': 'text', 'content': 'Semantic Query Engine và (4) User Interface (UI), tổ chức theo mô hình client–server.'},
    ]
    result = GroundedAnswerGenerator().generate('Hệ thống gồm những module chính nào?', evidence)
    assert '(3) Semantic Query Engine' in result['answer']
    assert '(4) User Interface' in result['answer']
    assert result['metadata']['answer_evidence_ids'] == [item['evidence_id'] for item in evidence]


def test_three_tier_response_routing_identifies_intermediate_application_api():
    question = ('Trong hình kiến trúc, sau khi Neo4j trả kết quả truy vấn, '
                'hệ thống chuyển kết quả đến đâu trước khi hiển thị cho người dùng?')
    evidence = [
        {'evidence_id': 'distractor', 'page': 5, 'type': 'text', 'score': 0.99,
         'content': 'Kết quả truy vấn Neo4j được đóng gói dưới dạng JSON để hiển thị cho người dùng.'},
        {'evidence_id': 'three-tier', 'page': 3, 'type': 'text', 'score': 0.3,
         'content': ('Ứng dụng triển khai theo kiến trúc web ba lớp. Bao gồm: '
                     '(i) lớp giao diện người dùng nhập câu hỏi và xem kết quả; '
                     '(ii) lớp dịch vụ ứng dụng hiện thực API /api/search để xử lý '
                     'ngôn ngữ và tương tác với cơ sở dữ liệu đồ thị; '
                     '(iii) lớp dữ liệu Neo4j lưu trữ KG và xử lý truy vấn Cypher.')},
    ]
    result = GroundedAnswerGenerator().generate(question, evidence)
    assert 'dịch vụ ứng dụng' in result['answer'].casefold()
    assert 'API' in result['answer']
    assert result['answer'].find('API') < result['answer'].casefold().find('giao diện')
    assert result['metadata']['answer_evidence_ids'] == ['three-tier']
    assert result['pages'] == [3]


def test_routing_must_not_infer_api_when_only_database_and_ui_are_documented():
    question = 'Sau khi Neo4j trả kết quả, kết quả chuyển đến đâu trước khi hiển thị?'
    evidence = [
        {'evidence_id': 'ui-only', 'page': 3, 'type': 'text',
         'content': 'Neo4j trả kết quả JSON và hiển thị dữ liệu trên giao diện.'}
    ]
    result = GroundedAnswerGenerator().generate(question, evidence)
    assert 'API' not in result['answer']
    assert 'dịch vụ ứng dụng' not in result['answer'].casefold()


def test_three_tier_routing_accepts_pdf_line_breaks_inside_layer_names():
    evidence = [{'evidence_id': 'three-tier', 'document_id': 'doc', 'page': 3,
                 'type': 'text', 'content': (
                     'Kiến trúc web ba lớp: (i) lớp giao diện \nngười dùng; '
                     '(ii) lớp dịch vụ ứng dụng hiện thực API /api/search; '
                     '(iii) lớp dữ liệu Neo4j lưu trữ dữ liệu và xử lý truy vấn.') }]
    result = GroundedAnswerGenerator().generate(
        'Sau khi Neo4j trả kết quả truy vấn, kết quả đến đâu trước khi hiển thị?', evidence)
    direct_route = GroundedAnswerGenerator._three_tier_response_route(
        'Sau khi Neo4j trả kết quả truy vấn, kết quả đến đâu trước khi hiển thị?', evidence)
    assert direct_route is not None
    assert direct_route[1] == ['three-tier']
    assert 'dịch vụ ứng dụng' in result['answer']
    assert result['pages'] == [3]
    assert result['metadata']['answer_evidence_ids'] == ['three-tier']
