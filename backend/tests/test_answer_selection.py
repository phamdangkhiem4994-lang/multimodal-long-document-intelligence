import pymupdf

from app.ingestion.layout import extract_tables
from app.reasoning.generator import GroundedAnswerGenerator
from app.retrieval.reranker import CandidateReranker


def test_borderless_table_preserves_year_columns_and_cell_boxes():
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((60, 60), 'Unit: million USD')
        for text, x in [('Indicator', 60), ('2023', 270), ('2024', 360)]:
            page.insert_text((x, 90), text)
        for y, label, a, b in [(115, 'Revenue', '88.100', '110.750'), (140, 'Cost', '60.200', '71.450')]:
            for text, x in [(label, 60), (a, 270), (b, 360)]:
                page.insert_text((x, y), text)
        tables = extract_tables(page)
    table = next(t for t in tables if any('Revenue' in str(row) for row in t['metadata']['rows']))
    assert table['metadata']['rows'][0] == ['Indicator', '2023', '2024']
    assert table['metadata']['rows'][1] == ['Revenue', '88.100', '110.750']
    assert table['metadata']['cell_bboxes'][1][2]['x0'] >= 350


def test_generator_answers_years_from_matching_row_not_caption_or_other_metric():
    evidence = [
        {'evidence_id': 'h', 'page': 1, 'type': 'heading', 'score': 1,
         'content': 'Revenue 2023 2024 financial results'},
        {'evidence_id': 't', 'page': 1, 'type': 'table', 'score': .4,
         'content': 'Indicator | 2023 | 2024\nCost | 60.200 | 71.450\nRevenue | 88.100 | 110.750',
         'metadata': {'rows': [['Indicator', '2023', '2024'], ['Cost', '60.200', '71.450'],
                               ['Revenue', '88.100', '110.750']], 'unit': 'million USD'}},
    ]
    result = GroundedAnswerGenerator().generate('What is revenue in 2023 and 2024, in million USD?', evidence)
    assert '2023: 88.100' in result['answer']
    assert '2024: 110.750' in result['answer']
    assert 'million USD' in result['answer']
    assert '60.200' not in result['answer']
    assert result['metadata']['answer_evidence_ids'] == ['t']


def test_fact_query_reranking_prefers_data_over_matching_heading():
    candidates = [
        {'evidence_id': 'h', 'type': 'heading', 'content': 'Revenue 2024', 'component_scores': {'fusion': .9}},
        {'evidence_id': 't', 'type': 'table', 'content': 'Revenue | 2024 | 110.750 million USD',
         'metadata': {'rows': [['Indicator', '2024'], ['Revenue', '110.750']]},
         'component_scores': {'fusion': .6}},
    ]
    result = CandidateReranker().rerank('What is revenue in 2024?', candidates, 2)
    assert result[0]['evidence_id'] == 't'


def test_generator_prefers_explanatory_body_over_matching_heading():
    result = GroundedAnswerGenerator().generate('What modules does the retrieval system include?', [
        {'evidence_id': 'h', 'page': 1, 'type': 'heading', 'content': 'Retrieval system modules'},
        {'evidence_id': 'b', 'page': 2, 'type': 'text', 'content': 'The retrieval system includes storage, query engine and user interface.'},
    ])
    assert 'storage' in result['answer']
    assert result['metadata']['answer_evidence_ids'] == ['b']


def test_service_revenue_question_does_not_use_group_total_revenue():
    result = GroundedAnswerGenerator().generate('Doanh thu dịch vụ chuyển đổi số năm 2024 là bao nhiêu?', [
        {'evidence_id': 'total', 'page': 1, 'type': 'table',
         'content': 'Tổng doanh thu | 2023 | 2024\nTổng doanh thu | 52.618 | 62.849',
         'metadata': {'rows': [['Chỉ tiêu', '2023', '2024'], ['Tổng doanh thu', '52.618', '62.849']]}},
        {'evidence_id': 'service', 'page': 2, 'type': 'text',
         'content': 'Doanh thu dịch vụ chuyển đổi số năm 2024 đạt 14.340 tỷ VNĐ.'},
    ])
    assert '14.340' in result['answer']
    assert '62.849' not in result['answer']


def test_experiment_row_selection_distinguishes_hop_depth():
    result = GroundedAnswerGenerator().generate('Ở Bảng 3, câu hỏi 3-hop có F1-score và thời gian là bao nhiêu?', [
        {'evidence_id': 't', 'page': 7, 'type': 'table', 'caption': 'Bảng 3. Thực nghiệm',
         'content': '1-hop | 98 | 100\n2-hop | 90 | 130\n3-hop | 79 | 210',
         'metadata': {'rows': [['Loại câu hỏi', 'F1-score (%)', 'Thời gian TB (ms)'],
                              ['1-hop', '98', '100'], ['2-hop', '90', '130'], ['3-hop', '79', '210']]}}
    ])
    assert '79' in result['answer'] and '210' in result['answer']
    assert '98' not in result['answer'] and '130' not in result['answer']


def test_borderless_experiment_table_recovers_metric_columns():
    with pymupdf.open() as document:
        page = document.new_page()
        for text, x in [('Method', 60), ('Precision', 250), ('Recall', 350), ('F1-score', 450)]:
            page.insert_text((x, 90), text)
        for y, label, values in [(115, 'Baseline', ['60', '50', '55']), (140, 'Proposed', ['93', '89', '91'])]:
            for text, x in [(label, 60), *list(zip(values, [250, 350, 450]))]:
                page.insert_text((x, y), text)
        tables = extract_tables(page)
    table = next(t for t in tables if t['metadata']['rows'][0][-1] == 'F1-score')
    assert table['metadata']['rows'][2][-1] == '91'


def test_visual_retrieval_keeps_caption_as_locator_even_when_caption_is_not_answer():
    result = CandidateReranker().rerank('Biểu đồ doanh thu theo ngành thể hiện gì?', [
        {'evidence_id': 'caption', 'type': 'caption', 'content': 'Biểu đồ doanh thu theo ngành',
         'component_scores': {'fusion': .9}},
        {'evidence_id': 'other', 'type': 'text', 'content': 'Doanh thu theo ngành được ghi nhận theo nguyên tắc kế toán.',
         'component_scores': {'fusion': .6}},
    ], 2)
    assert result[0]['evidence_id'] == 'caption'


def test_component_question_selects_enumerated_modules_not_general_system_summary():
    result = GroundedAnswerGenerator().generate('Hệ thống tra cứu kiến thức trên Neo4j có những module chính nào?', [
        {'evidence_id': 'summary', 'page': 1, 'type': 'text',
         'content': 'Hệ thống tra cứu kiến thức trên Neo4j có những module chính để cải thiện chất lượng truy vấn.'},
        {'evidence_id': 'list', 'page': 2, 'type': 'text',
         'context_path': ['Hệ thống tra cứu kiến thức Neo4j'],
         'content': 'Hệ thống gồm ba module: (1) lưu trữ, (2) xử lý truy vấn, (3) giao diện.'},
    ])
    assert '(1) lưu trữ' in result['answer']
    assert result['metadata']['answer_evidence_ids'] == ['list']
