import pymupdf

from app.ingestion.layout import extract_tables
from app.reasoning.answer_selection import matrix_lookup, select_table_growth
from app.reasoning.generator import GroundedAnswerGenerator
from app.retrieval.reranker import CandidateReranker


def test_unrelated_dated_header_is_not_a_grounded_answer():
    evidence = [{'evidence_id': 'header', 'page': 1, 'type': 'text',
                 'content': 'DACN QA / 08\u00ad10\u00ad2026\n1'}]
    result = GroundedAnswerGenerator().generate('Workspace upload recovery QA fixture là gì?', evidence)
    assert result['grounding_status'] == 'unsupported'
    assert result['metadata']['answer_evidence_ids'] == []


def test_matrix_lookup_preserves_grid_coordinates_and_multiple_entities():
    box = {'x0': 100, 'y0': 120, 'x1': 150, 'y1': 132}
    evidence = [{'evidence_id': 'matrix', 'page': 8, 'type': 'table',
                 'provenance': ['pdf_native:table'], 'metadata': {
                     'column_headers': ['', 'Device 1', 'Device 2', 'Device 10'],
                     'matrix_column_headers': True,
                     'rows': [['Range (km)', '90', '120', '999'], ['Drive', 'FWD', 'AWD', 'RWD']],
                     'cell_bboxes': [[None, box, box, box], [None, box, box, box]],
                 }}]
    recognized, answer = matrix_lookup('What are the Range and Drive of Device 1 and Device 2?', evidence)
    assert recognized and answer
    text, evidence_id, cells = answer
    assert evidence_id == 'matrix' and '90 km' in text and '120 km' in text
    assert '999' not in text and 'Device 10' not in text
    assert [(cell['row_index'], cell['column_index']) for cell in cells] == [(0, 1), (1, 1), (0, 2), (1, 2)]
    assert all(cell['bbox'] == box and cell['page'] == 8 and cell['provenance'] == ['pdf_native:table'] for cell in cells)
    evidence[0]['metadata']['rows'][1][2] = ''
    assert matrix_lookup('What are the Range and Drive of Device 1 and Device 2?', evidence) == (True, None)


def test_matrix_lookup_rejects_conflicting_values_and_supports_row_orientation():
    box = {'x0': 100, 'y0': 120, 'x1': 150, 'y1': 132}
    evidence = [{'evidence_id': 'row-matrix', 'page': 9, 'type': 'table', 'metadata': {
        'rows': [['Product', 'Range (km)', 'Drive'], ['Alpha 1', '100', 'AWD']],
        'cell_bboxes': [[None, None, None], [None, box, box]],
    }}]
    query = 'What are the Range and Drive of Alpha 1?'
    recognized, answer = matrix_lookup(query, evidence)
    assert recognized and answer and '100 km' in answer[0]
    assert [(cell['row_index'], cell['column_index']) for cell in answer[2]] == [(1, 1), (1, 2)]
    other = {**evidence[0], 'evidence_id': 'conflicting-matrix', 'metadata': {
        **evidence[0]['metadata'], 'rows': [['Product', 'Range (km)', 'Drive'], ['Alpha 1', '200', 'AWD']],
    }}
    assert matrix_lookup(query, [*evidence, other]) == (True, None)


def test_unrelated_retrieved_paragraphs_do_not_become_a_grounded_fallback():
    evidence = [
        {'evidence_id': 'header', 'page': 1, 'type': 'text',
         'content': 'DACN QA / 08\u00ad10\u00ad2026\n1'},
        {'evidence_id': 'body', 'page': 1, 'type': 'text',
         'content': 'Mục tiêu: Tìm bằng chứng và dẫn nguồn chính xác. Mã hồ sơ: DACN-482.'},
    ]
    result = GroundedAnswerGenerator().generate('Workspace upload recovery QA fixture là gì?', evidence)
    assert result['grounding_status'] == 'unsupported'
    assert result['metadata']['answer_evidence_ids'] == []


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


def test_year_row_lookup_returns_only_requested_value_and_cell():
    box = {'x0': 100, 'y0': 120, 'x1': 150, 'y1': 132}
    evidence = [{
        'evidence_id': 't', 'page': 1, 'type': 'table',
        'content': 'Year | Revenue\n2024 | 100 million\n2025 | 130 million',
        'metadata': {'rows': [['Year', 'Revenue'], ['2024', '100 million'], ['2025', '130 million']],
                     'cell_bboxes': [[None, None], [None, None], [None, box]]},
    }]
    result = GroundedAnswerGenerator().generate('Revenue 2025 là bao nhiêu?', evidence)
    assert result['answer'] == 'Doanh thu năm 2025 là 130 triệu.'
    assert result['pages'] == [1]
    assert result['metadata']['answer_evidence_ids'] == ['t']
    assert result['metadata']['selected_cells'] == [{
        'evidence_id': 't', 'page': 1, 'row_index': 2, 'column_index': 1,
        'header': 'Revenue', 'label': '2025', 'value': '130', 'unit': 'million', 'bbox': box,
    }]


def test_year_row_lookup_rejects_conflicts_and_unmatched_scope():
    from app.reasoning.answer_selection import select_year_row

    first = {'evidence_id': 't', 'page': 1, 'type': 'table', 'metadata': {
        'rows': [['Year', 'Revenue'], ['2025', '130 million']]}}
    second = {'evidence_id': 'u', 'page': 2, 'type': 'table', 'metadata': {
        'rows': [['Year', 'Revenue'], ['2025', '150 million']]}}
    assert select_year_row('Revenue 2025 là bao nhiêu?', [first, second]) is None
    assert select_year_row('Doanh thu dịch vụ năm 2025 là bao nhiêu?', [first]) is None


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


def test_compound_claim_question_selects_support_for_each_clause():
    result = GroundedAnswerGenerator().generate(
        'Đóng góp dùng đồ thị để khắc phục hạn chế của tra cứu từ khóa có được kết quả '
        'thực nghiệm hỗ trợ không, và khi suy luận sâu hơn thì hiệu năng thay đổi ra sao?',
        [
            {
                'evidence_id': 'dataset',
                'page': 6,
                'type': 'text',
                'score': 0.95,
                'content': (
                    'Để đánh giá hiệu quả hệ thống, nhóm nghiên cứu xây dựng tập 50 câu hỏi '
                    'được phân loại theo độ sâu suy luận.'
                ),
            },
            {
                'evidence_id': 'comparison',
                'page': 2,
                'type': 'text',
                'score': 0.70,
                'content': (
                    'Đánh giá thực nghiệm cho thấy KG đạt F1-score 92%, trong khi phương pháp '
                    'tra cứu từ khóa chỉ đạt 57%.'
                ),
            },
            {
                'evidence_id': 'depth',
                'page': 7,
                'type': 'text',
                'score': 0.65,
                'content': (
                    'Phân tích theo độ sâu suy luận cho thấy F1 lần lượt đạt 97% ở 1-hop, '
                    '91% ở 2-hop và 81% ở 3-hop.'
                ),
            },
        ],
    )

    assert all(value in result['answer'] for value in ('92%', '57%', '97%', '91%', '81%'))
    assert 'tập 50 câu hỏi' not in result['answer']
    assert result['metadata']['answer_evidence_ids'] == ['comparison', 'depth']


def test_compound_claim_answer_trims_unrelated_trailing_claims():
    result = GroundedAnswerGenerator().generate(
        'Đóng góp dùng đồ thị để khắc phục hạn chế của tra cứu từ khóa có được kết quả '
        'thực nghiệm hỗ trợ không, và khi suy luận sâu hơn thì hiệu năng thay đổi ra sao?',
        [
            {
                'evidence_id': 'comparison',
                'page': 2,
                'type': 'text',
                'score': 0.70,
                'content': (
                    'Nghiên cứu triển khai đồ thị tri thức và đánh giá thực nghiệm cho thấy '
                    'KG đạt F1-score 92%, trong khi tra cứu từ khóa đạt 57%, và độ chính xác '
                    'khoảng 88% cho các truy vấn multi-hop, qua đó cho thấy tiềm năng ứng dụng.'
                ),
            },
            {
                'evidence_id': 'depth',
                'page': 7,
                'type': 'text',
                'score': 0.65,
                'content': (
                    'Phân tích theo độ sâu suy luận cho thấy F1 lần lượt đạt 97% ở 1-hop, '
                    '91% ở 2-hop và 81% ở 3-hop, phản ánh xu hướng suy giảm hiệu năng do '
                    'Bi-MM khó nhận diện đầy đủ thực thể; độ chính xác suy luận đa bước đạt 88%.'
                ),
            },
        ],
    )

    assert all(value in result['answer'] for value in ('92%', '57%', '97%', '91%', '81%'))
    assert 'độ chính xác khoảng 88%' not in result['answer']
    assert 'tiềm năng ứng dụng' not in result['answer']
    assert 'Bi-MM' not in result['answer']
    assert 'độ chính xác suy luận đa bước' not in result['answer']
    assert '57% của tra cứu từ khóa. Phân tích theo độ sâu suy luận' in result['answer']
    assert result['metadata']['answer_evidence_ids'] == ['comparison', 'depth']


def test_compound_claim_prefers_direct_keyword_baseline_value_over_relative_summary():
    result = GroundedAnswerGenerator().generate(
        'Đóng góp dùng đồ thị để khắc phục hạn chế của tra cứu từ khóa có được kết quả '
        'thực nghiệm hỗ trợ không, và khi suy luận sâu hơn thì hiệu năng thay đổi ra sao?',
        [
            {
                'evidence_id': 'comparison-summary',
                'page': 2,
                'type': 'text',
                'score': 0.95,
                'content': (
                    'Kết quả thực nghiệm của đóng góp dùng đồ thị tri thức (KG) trên nền tảng '
                    'Neo4j hỗ trợ tra cứu môn Cơ sở dữ liệu đạt F1-score 92%, cao hơn khoảng '
                    '35% so với tìm kiếm từ khóa.'
                ),
            },
            {
                'evidence_id': 'comparison-direct',
                'page': 2,
                'type': 'text',
                'score': 0.55,
                'content': (
                    'Hệ thống truy xuất ngữ nghĩa dựa trên KG đạt F1-score 92%, trong khi '
                    'phương pháp tra cứu từ khóa đạt khoảng 57%.'
                ),
            },
            {
                'evidence_id': 'depth',
                'page': 7,
                'type': 'text',
                'score': 0.65,
                'content': (
                    'Phân tích theo độ sâu suy luận cho thấy F1 lần lượt đạt 97% ở 1-hop, '
                    '91% ở 2-hop và 81% ở 3-hop.'
                ),
            },
        ],
    )

    assert '92%' in result['answer']
    assert '57%' in result['answer']
    assert 'cao hơn khoảng 35%' not in result['answer']
    assert all(value in result['answer'] for value in ('97%', '91%', '81%'))
    assert result['metadata']['answer_evidence_ids'] == ['comparison-direct', 'depth']


def test_realistic_paper_claim_evidence_prefers_direct_baseline_caption():
    result = GroundedAnswerGenerator().generate(
        'Đóng góp dùng đồ thị để khắc phục hạn chế của tra cứu từ khóa có được kết quả '
        'thực nghiệm hỗ trợ không, và khi suy luận sâu hơn thì hiệu năng thay đổi ra sao?',
        [
            {
                'evidence_id': 'paper-page-8-summary',
                'page': 8,
                'type': 'text',
                'score': 0.95,
                'content': (
                    'Nghiên cứu đã xây dựng và triển khai thành công đồ thị tri thức (KG) '
                    'trên nền tảng Neo4j hỗ trợ tra cứu môn Cơ sở dữ liệu, đạt F1-score 92% '
                    '(cao hơn khoảng 35% so với tìm kiếm từ khóa) và độ chính xác khoảng 88% '
                    'cho các truy vấn multi-hop, qua đó cho thấy tiềm năng ứng dụng trong các '
                    'hệ thống hỗ trợ học tập tiếng Việt cho ngành CNTT.'
                ),
            },
            {
                'evidence_id': 'paper-page-7-comparison-caption',
                'page': 7,
                'type': 'caption',
                'score': 0.55,
                'content': (
                    'Bảng 2 tóm tắt kết quả so sánh giữa hai phương pháp. Kết quả đo đạc cho '
                    'thấy hệ thống truy xuất ngữ nghĩa dựa trên KG đạt độ chính xác trung bình '
                    '92% trên 50 câu hỏi, trong khi phương pháp tra cứu từ khóa chỉ đạt khoảng '
                    '57%.'
                ),
            },
            {
                'evidence_id': 'paper-page-7-hop-depth',
                'page': 7,
                'type': 'text',
                'score': 0.65,
                'content': (
                    'Phân tích theo độ sâu suy luận (Bảng 3) cho thấy F1 lần lượt đạt 97% '
                    '(1-hop), 91% (2-hop) và 81% (3-hop).'
                ),
            },
        ],
    )

    assert all(value in result['answer'] for value in ('92%', '57%', '97%', '91%', '81%'))
    assert 'KG đạt 92% so với 57% của tra cứu từ khóa.' in result['answer']
    assert 'trên 50 câu hỏi' not in result['answer']
    assert 'cao hơn khoảng 35%' not in result['answer']
    assert '88%' not in result['answer']
    assert 'tiềm năng ứng dụng' not in result['answer']


def test_explicit_baseline_compression_keeps_primary_metric_when_left_side_has_extra_percentage():
    query = (
        'Đóng góp dùng đồ thị để khắc phục hạn chế của tra cứu từ khóa có được kết quả '
        'thực nghiệm hỗ trợ không?'
    )
    span = (
        'Kết quả thực nghiệm cho thấy KG đạt F1-score 92% và độ chính xác truy vấn 88%, '
        'trong khi phương pháp tra cứu từ khóa chỉ đạt 57%.'
    )

    answer = GroundedAnswerGenerator._compress_explicit_baseline_endpoint_pair(query, span)

    assert answer == 'KG đạt 92% so với 57% của tra cứu từ khóa.'


def test_generator_calculates_percentage_point_difference_from_matching_table_rows():
    result = GroundedAnswerGenerator().generate(
        'Bảng 2 cho thấy F1 của truy xuất dựa trên KG cao hơn tìm kiếm từ khóa bao nhiêu điểm phần trăm?',
        [
            {
                'evidence_id': 'table-2',
                'page': 7,
                'type': 'table',
                'caption': 'Bảng 2. So sánh hiệu năng truy xuất',
                'content': (
                    'Phương pháp | Precision (%) | Recall (%) | F1-score (%)\n'
                    'KG | 93 | 91 | 92\n'
                    'Tìm kiếm từ khóa | 61 | 54 | 57\n'
                    'Hybrid khác | 90 | 86 | 88'
                ),
                'metadata': {
                    'rows': [
                        ['Phương pháp', 'Precision (%)', 'Recall (%)', 'F1-score (%)'],
                        ['KG', '93', '91', '92'],
                        ['Tìm kiếm từ khóa', '61', '54', '57'],
                        ['Hybrid khác', '90', '86', '88'],
                    ],
                    'cell_bboxes': [
                        [None, None, None, None],
                        [None, None, None, {'x0': 400, 'y0': 120, 'x1': 430, 'y1': 135}],
                        [None, None, None, {'x0': 400, 'y0': 140, 'x1': 430, 'y1': 155}],
                        [None, None, None, None],
                    ],
                },
            }
        ],
    )

    assert result['answer'] == '92% so với 57%, cao hơn 35 điểm phần trăm.'
    assert result['metadata']['answer_evidence_ids'] == ['table-2']
    assert [(cell['label'], cell['value']) for cell in result['metadata']['selected_cells']] == [
        ('KG', '92'),
        ('Tìm kiếm từ khóa', '57'),
    ]
    assert result['metadata']['calculation'] == {
        'operation': 'subtract',
        'unit': 'percentage_point',
        'left': {'evidence_id': 'table-2', 'page': 7, 'value': '92'},
        'right': {'evidence_id': 'table-2', 'page': 7, 'value': '57'},
        'result': '35',
    }


def test_generator_calculates_absolute_and_relative_growth_from_year_columns():
    result = GroundedAnswerGenerator().generate(
        (
            'Dựa vào bảng tài chính giai đoạn 2020–2024, doanh thu FPT năm 2024 '
            'tăng bao nhiêu tỷ VNĐ và bao nhiêu phần trăm so với 2023?'
        ),
        [
            {
                'evidence_id': 'financial-table',
                'page': 11,
                'type': 'table',
                'caption': 'Kết quả kinh doanh giai đoạn 2020–2024',
                'content': (
                    'Chỉ tiêu | 2023 | 2024\n'
                    'Tổng doanh thu | 52.618 | 62.849\n'
                    'Lợi nhuận trước thuế | 9.203 | 11.071'
                ),
                'metadata': {
                    'unit': 'tỷ VNĐ',
                    'rows': [
                        ['Chỉ tiêu', '2023', '2024'],
                        ['Tổng doanh thu', '52.618', '62.849'],
                        ['Lợi nhuận trước thuế', '9.203', '11.071'],
                    ],
                    'cell_bboxes': [
                        [None, None, None],
                        [None, {'x0': 200}, {'x0': 300}],
                        [None, None, None],
                    ],
                },
            }
        ],
    )

    assert result['answer'] == 'Tăng 10.231 tỷ VNĐ, tương ứng khoảng 19,4%.'
    assert result['metadata']['answer_evidence_ids'] == ['financial-table']
    assert [(cell['header'], cell['label'], cell['value']) for cell in result['metadata']['selected_cells']] == [
        ('2024', 'Tổng doanh thu', '62.849'),
        ('2023', 'Tổng doanh thu', '52.618'),
    ]
    assert result['metadata']['calculation'] == [
        {
            'operation': 'subtract',
            'unit': 'tỷ VNĐ',
            'left': {'evidence_id': 'financial-table', 'page': 11, 'value': '62.849'},
            'right': {'evidence_id': 'financial-table', 'page': 11, 'value': '52.618'},
            'result': '10.231',
        },
        {
            'operation': 'relative_growth',
            'unit': 'percent',
            'left': {'evidence_id': 'financial-table', 'page': 11, 'value': '62.849'},
            'right': {'evidence_id': 'financial-table', 'page': 11, 'value': '52.618'},
            'result': '19.4',
        },
    ]


def test_generator_infers_previous_year_and_synthesizes_growth_driver_from_prose():
    result = GroundedAnswerGenerator().generate(
        (
            'Đối chiếu bảng doanh thu giai đoạn 2020–2024 với phân tích kết quả theo khối: '
            'doanh thu 2024 tăng bao nhiêu phần trăm và khối nào được xác định là động lực dẫn dắt?'
        ),
        [
            {
                'evidence_id': 'financial-table',
                'page': 11,
                'type': 'table',
                'caption': 'Kết quả kinh doanh giai đoạn 2020–2024',
                'content': (
                    'Chỉ tiêu | 2023 | 2024\n'
                    'Tổng doanh thu | 52.618 | 62.849\n'
                    'Lợi nhuận trước thuế | 9.203 | 11.071'
                ),
                'metadata': {
                    'unit': 'tỷ VNĐ',
                    'rows': [
                        ['Chỉ tiêu', '2023', '2024'],
                        ['Tổng doanh thu', '52.618', '62.849'],
                        ['Lợi nhuận trước thuế', '9.203', '11.071'],
                    ],
                },
            },
            {
                'evidence_id': 'segment-analysis',
                'page': 51,
                'type': 'text',
                'content': (
                    'Khối Công nghệ tiếp tục là động lực dẫn dắt, với tăng trưởng doanh thu '
                    '24,4% trong năm 2024.'
                ),
            },
        ],
    )

    assert '19,4%' in result['answer']
    assert 'Khối Công nghệ' in result['answer']
    assert '24,4%' in result['answer']
    assert result['metadata']['answer_evidence_ids'] == ['financial-table', 'segment-analysis']
    assert [(cell['header'], cell['value']) for cell in result['metadata']['selected_cells']] == [
        ('2024', '62.849'),
        ('2023', '52.618'),
    ]
    assert [calc['operation'] for calc in result['metadata']['calculation']] == [
        'subtract',
        'relative_growth',
    ]


def test_table_growth_explicit_baseline_overrides_previous_year_inference():
    evidence = [
        {
            'evidence_id': 'financial-table',
            'page': 11,
            'type': 'table',
            'content': 'Chỉ tiêu | 2022 | 2023 | 2024\nDoanh thu | 40 | 50 | 60',
            'metadata': {
                'unit': 'tỷ VNĐ',
                'rows': [
                    ['Chỉ tiêu', '2022', '2023', '2024'],
                    ['Doanh thu', '40', '50', '60'],
                ],
            },
        }
    ]

    selected = select_table_growth(
        'Doanh thu năm 2024 tăng bao nhiêu phần trăm so với 2022?', evidence
    )

    assert selected is not None
    _, _, cells, calculations = selected
    assert [cell['header'] for cell in cells] == ['2024', '2022']
    assert calculations[1]['result'] == '50'


def test_table_growth_does_not_infer_non_adjacent_previous_year_column():
    evidence = [
        {
            'evidence_id': 'financial-table',
            'page': 11,
            'type': 'table',
            'content': 'Chỉ tiêu | 2022 | 2024\nDoanh thu | 40 | 60',
            'metadata': {
                'unit': 'tỷ VNĐ',
                'rows': [
                    ['Chỉ tiêu', '2022', '2024'],
                    ['Doanh thu', '40', '60'],
                ],
            },
        }
    ]

    assert select_table_growth(
        'Doanh thu 2024 tăng bao nhiêu phần trăm?', evidence
    ) is None


def test_table_growth_does_not_infer_with_duplicate_target_header():
    evidence = [
        {
            'evidence_id': 'financial-table',
            'page': 11,
            'type': 'table',
            'content': 'Chỉ tiêu | 2023 | 2024 | 2024\nDoanh thu | 50 | 60 | 61',
            'metadata': {
                'unit': 'tỷ VNĐ',
                'rows': [
                    ['Chỉ tiêu', '2023', '2024', '2024'],
                    ['Doanh thu', '50', '60', '61'],
                ],
            },
        }
    ]

    assert select_table_growth(
        'Doanh thu 2024 tăng bao nhiêu phần trăm?', evidence
    ) is None


def test_table_growth_does_not_infer_from_zero_or_wrong_metric_baseline():
    zero_baseline = {
        'evidence_id': 'zero-baseline',
        'page': 11,
        'type': 'table',
        'content': 'Chỉ tiêu | 2023 | 2024\nDoanh thu | 0 | 60',
        'metadata': {
            'unit': 'tỷ VNĐ',
            'rows': [
                ['Chỉ tiêu', '2023', '2024'],
                ['Doanh thu', '0', '60'],
            ],
        },
    }
    wrong_metric = {
        'evidence_id': 'wrong-metric',
        'page': 12,
        'type': 'table',
        'content': 'Chỉ tiêu | 2023 | 2024\nLợi nhuận | 50 | 60',
        'metadata': {
            'unit': 'tỷ VNĐ',
            'rows': [
                ['Chỉ tiêu', '2023', '2024'],
                ['Lợi nhuận', '50', '60'],
            ],
        },
    }

    question = 'Doanh thu 2024 tăng bao nhiêu phần trăm?'
    assert select_table_growth(question, [zero_baseline]) is None
    assert select_table_growth(question, [wrong_metric]) is None


def test_generator_does_not_divide_by_zero_for_relative_growth():
    result = GroundedAnswerGenerator().generate(
        'Doanh thu năm 2024 tăng bao nhiêu phần trăm so với 2023?',
        [
            {
                'evidence_id': 'zero-baseline',
                'page': 11,
                'type': 'table',
                'content': 'Chỉ tiêu | 2023 | 2024\nDoanh thu | 0 | 10',
                'metadata': {
                    'unit': 'tỷ VNĐ',
                    'rows': [
                        ['Chỉ tiêu', '2023', '2024'],
                        ['Doanh thu', '0', '10'],
                    ],
                },
            }
        ],
    )

    assert result['grounding_status'] == 'unsupported'
    assert 'calculation' not in result['metadata']


def test_generator_synthesizes_table_calculation_with_explanation_from_another_page():
    result = GroundedAnswerGenerator().generate(
        'Bảng 2 cho thấy F1 của KG cao hơn tìm kiếm từ khóa bao nhiêu điểm phần trăm, '
        'và phần thảo luận giải thích nguyên nhân chính của lỗi nhận diện thực thể là gì?',
        [
            {
                'evidence_id': 'table-2',
                'page': 7,
                'type': 'table',
                'caption': 'Bảng 2. So sánh hiệu năng truy xuất',
                'content': (
                    'Phương pháp | Precision (%) | Recall (%) | F1-score (%)\n'
                    'KG | 93 | 91 | 92\n'
                    'Tìm kiếm từ khóa | 61 | 54 | 57\n'
                    'Hybrid khác | 90 | 86 | 88'
                ),
                'metadata': {
                    'rows': [
                        ['Phương pháp', 'Precision (%)', 'Recall (%)', 'F1-score (%)'],
                        ['KG', '93', '91', '92'],
                        ['Tìm kiếm từ khóa', '61', '54', '57'],
                        ['Hybrid khác', '90', '86', '88'],
                    ],
                },
            },
            {
                'evidence_id': 'discussion',
                'page': 8,
                'type': 'text',
                'content': (
                    'Lỗi nhận diện thực thể chủ yếu do thuật toán Bi-MM phụ thuộc vào từ điển; '
                    'các câu hỏi có biểu đạt tự nhiên phức tạp khiến hệ thống không nhận diện '
                    'đủ thực thể và phải chuyển sang chế độ keyword fallback.'
                ),
            },
        ],
    )

    assert result['answer'].startswith('92% so với 57%, cao hơn 35 điểm phần trăm.')
    assert 'Bi-MM phụ thuộc vào từ điển' in result['answer']
    assert '88%' not in result['answer']
    assert result['metadata']['answer_evidence_ids'] == ['table-2', 'discussion']
    assert [(cell['label'], cell['value']) for cell in result['metadata']['selected_cells']] == [
        ('KG', '92'),
        ('Tìm kiếm từ khóa', '57'),
    ]
    assert result['metadata']['calculation']['result'] == '35'
