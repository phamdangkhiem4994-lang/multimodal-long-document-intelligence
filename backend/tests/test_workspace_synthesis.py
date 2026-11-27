from app.reasoning.workspace_synthesis import compare_documents, document_lookup_question


def result(document_id, value, *, grounded=True):
    statement = 'The company publishes its audited annual financial statements.'
    evidence = {'document_id': document_id, 'evidence_id': 'same-id', 'page': 1,
                'content': statement, 'bbox': {'x0': 1, 'y0': 2, 'x1': 3, 'y1': 4},
                'type': 'text', 'provenance': ['native']}
    fact = {'metric': 'Revenue', 'period': '2025', 'unit': 'VND', 'value': value,
            'source_refs': [{'document_id': document_id, 'evidence_id': 'same-id', 'page': 1}]}
    return {'document_id': document_id, 'answer': {
        'grounding_status': 'grounded' if grounded else 'unsupported',
        'answer': statement, 'evidence': [evidence], 'metadata': {
            'answer_evidence_ids': ['same-id'], 'synthesis': {'status': 'supported', 'facts': [fact]}}}}


def test_compare_identical_page_and_evidence_ids_across_documents():
    comparison = compare_documents([result('first', '120'), result('second', '180'), result('missing', '0', grounded=False)])
    assert comparison['supported_document_ids'] == ['first', 'second']
    assert comparison['missing_document_ids'] == ['missing']
    sources = comparison['common_statements'][0]['sources']
    assert [source['evidence'][0]['document_id'] for source in sources] == ['first', 'second']
    assert sources[0]['evidence'][0]['bbox']['x0'] == 1
    metric = comparison['comparisons'][0]
    assert not metric['same_value']
    assert [item['value'] for item in metric['values']] == ['120', '180']
    assert metric['numeric_summary'] == {'minimum': '120', 'maximum': '180', 'difference': '60',
                                        'minimum_document_ids': ['first'], 'maximum_document_ids': ['second']}


def test_excludes_uncited_statement_and_foreign_fact():
    first, second = result('first', '120'), result('second', '180')
    second['answer']['evidence'][0]['content'] = 'Unrelated content.'
    second['answer']['metadata']['synthesis']['facts'][0]['source_refs'][0]['document_id'] = 'first'
    comparison = compare_documents([first, second])
    assert comparison['common_statements'] == []
    assert comparison['comparisons'] == []


def test_semantic_related_passages_keep_distinct_text_and_document_sources():
    first = result('first', '120')
    second = result('second', '180')
    passage = 'The organization releases audited financial reports every year.'
    second['answer']['answer'] = passage
    second['answer']['evidence'][0]['content'] = passage
    second['answer']['evidence'][0]['page'] = 4
    second['answer']['metadata']['synthesis']['facts'] = []
    comparison = compare_documents([first, second], lambda texts: [[1, 0], [0.99, 0.1]])
    assert comparison['common_statements'] == []
    passages = comparison['related_statements'][0]['passages']
    assert passages[1]['text'] == passage
    assert [item['document_id'] for item in passages] == ['first', 'second']
    assert passages[1]['evidence'][0]['page'] == 4
    assert compare_documents([first, second], lambda texts: [[1, 0], [0, 1]])['related_statements'] == []
    assert compare_documents([first, second])['related_statements'] == []


def test_cross_document_lookup_preserves_intra_document_comparison():
    assert document_lookup_question('So sánh doanh thu năm 2025 giữa các tài liệu đã chọn') == 'doanh thu năm 2025 là bao nhiêu?'
    assert document_lookup_question('Compare Revenue in 2025 in million VND across documents') == 'What was Revenue in 2025 in million VND?'
    original = 'So sánh doanh thu năm 2025 với năm 2024 giữa các tài liệu'
    assert document_lookup_question(original) == original


def table_result(identity, rows, cell):
    evidence = {'document_id': identity, 'evidence_id': 'table', 'page': 2, 'type': 'table',
                'metadata': {'unit': 'million VND', 'rows': rows}}
    return {'document_id': identity, 'answer': {'grounding_status': 'grounded', 'answer': '',
            'evidence': [evidence], 'metadata': {'answer_evidence_ids': ['table'],
            'selected_cells': [{'evidence_id': 'table', 'page': 2, 'unit': 'million VND', **cell}]}}}


def test_compares_both_table_orientations_and_avoids_ambiguous_numbers():
    first = table_result('first', [['Metric', '2025'], ['Revenue', '1.234']],
                         {'row_index': 1, 'column_index': 1, 'label': 'Revenue', 'header': '2025', 'value': '1.234'})
    second = table_result('second', [['Revenue', 'Year'], ['1200', '2025']],
                          {'row_index': 1, 'column_index': 0, 'label': '2025', 'header': 'Revenue', 'value': '1200'})
    metric = compare_documents([first, second])['comparisons'][0]
    assert metric['numeric_summary'] is None
    first['answer']['evidence'][0]['metadata']['rows'][1][1] = '1.200,00'
    first['answer']['metadata']['selected_cells'][0]['value'] = '1.200,00'
    metric = compare_documents([first, second])['comparisons'][0]
    assert metric['same_value']
    assert float(metric['numeric_summary']['difference']) == 0


def test_rejects_fact_citing_wrong_page():
    first, second = result('first', '120'), result('second', '180')
    second['answer']['metadata']['synthesis']['facts'][0]['source_refs'][0]['page'] = 3
    assert compare_documents([first, second])['comparisons'] == []


def test_normalizes_matching_units_and_converts_scales():
    first, second = result('first', '120'), result('second', '180')
    first['answer']['metadata']['synthesis']['facts'][0]['unit'] = 'triệu đồng'
    second['answer']['metadata']['synthesis']['facts'][0]['unit'] = 'million:vnd'
    assert compare_documents([first, second])['comparisons'][0]['numeric_summary']['difference'] == '60'
    second['answer']['metadata']['synthesis']['facts'][0]['unit'] = 'billion:vnd'
    comparison = compare_documents([first, second])['comparisons'][0]
    assert comparison['unit'] == 'vnd'
    assert comparison['numeric_summary']['difference'] == '179880000000'
    assert comparison['values'][0]['original_unit'] == 'million:vnd'
    assert comparison['values'][1]['original_value'] == '180'
    second['answer']['metadata']['synthesis']['facts'][0]['unit'] = 'billion:usd'
    assert compare_documents([first, second])['comparisons'] == []


def test_ambiguous_raw_values_are_not_converted_across_scales():
    first = table_result('first', [['Metric', '2025'], ['Revenue', '1.234']],
                         {'row_index': 1, 'column_index': 1, 'label': 'Revenue', 'header': '2025', 'value': '1.234'})
    second = result('second', '180')
    assert compare_documents([first, second])['comparisons'] == []
