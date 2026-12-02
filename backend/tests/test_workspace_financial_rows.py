import pymupdf

from app.reasoning.workspace_financial_rows import _facts_on_page, _request, exact_financial_answer, normalize_financial_comparison
from app.reasoning.workspace_synthesis import compare_documents


def line(x0, y, x1, text):
    return pymupdf.Rect(x0, y, x1, y + 10), text


def sample():
    lines = [line(10, 10, 230, 'cho năm tài chính kết thúc ngày 31 tháng 12 năm 2024'),
             line(240, 25, 310, 'Đơn vị tính: triệu VND'),
             line(200, 40, 235, 'Năm nay'), line(270, 40, 310, 'Năm trước'),
             line(20, 70, 180, '3. Doanh thu thuần về bán hàng và cung cấp dịch vụ'),
             line(195, 70, 235, '189.068.040'), line(270, 70, 310, '161.427.568'),
             line(400, 25, 470, 'Đơn vị tính: USD')]
    evidence = {'document_id': 'vg', 'evidence_id': 'table', 'page': 1, 'type': 'table',
                'bbox': {'x0': 10, 'y0': 65, 'x1': 315, 'y1': 100},
                'metadata': {'rows': [['10', '3. Doanh thu thuần về bán hàng và cung cấp dịch vụ', '189.068.040', '161.427.568']]}}
    return lines, evidence


def test_relative_fiscal_year_uses_local_unit_and_exact_cell():
    lines, evidence = sample()
    facts = _facts_on_page(evidence, lines, 'doanh thu thuần', '2024')
    assert len(facts) == 1
    assert facts[0]['value'] == '189.068.040'
    assert facts[0]['unit'] == 'million:vnd'
    assert facts[0]['source_refs'][0]['bbox'] == {'x0': 195, 'y0': 70, 'x1': 235, 'y1': 80}
    assert _facts_on_page(evidence, lines, 'doanh thu thuần', '2023')[0]['value'] == '161.427.568'


def test_financial_header_can_cover_lower_rows_without_using_the_percentage_column():
    item = {
        'document_id': 'vg', 'evidence_id': 'table', 'page': 63, 'type': 'table',
        'bbox': {'x0': 10, 'y0': 50, 'x1': 330, 'y1': 330},
        'metadata': {'rows': [['Lợi nhuận sau thuế', '5.276', '2.056 157%']]},
    }
    lines = [
        line(155, 34, 201, '2024 (tỷ đồng)'), line(214, 34, 260, '2023 (tỷ đồng)'),
        line(20, 305, 100, 'Lợi nhuận sau thuế'), line(172, 305, 201, '5.276'),
        line(231, 305, 260, '2.056'), line(290, 305, 320, '157%'),
    ]
    a = _facts_on_page(item, lines, 'lợi nhuận sau thuế', '2024', report_numbers=True)
    b = _facts_on_page(item, lines, 'lợi nhuận sau thuế', '2023', report_numbers=True)
    assert [(facts[0]['value'], facts[0]['unit']) for facts in (a, b)] == [
        ('5.276', 'billion:vnd'), ('2.056', 'billion:vnd'),
    ]


def test_relative_year_without_fiscal_date_or_with_conflicting_units_is_rejected():
    lines, evidence = sample()
    assert not _facts_on_page(evidence, lines[1:], 'doanh thu thuần', '2024')
    lines.append(line(100, 25, 170, 'Đơn vị tính: USD'))
    assert not _facts_on_page(evidence, lines, 'doanh thu thuần', '2024')


def test_missing_cited_value_and_multi_period_request_are_rejected():
    lines, evidence = sample()
    evidence['metadata']['rows'][0][2] = '100'
    assert not _facts_on_page(evidence, lines, 'doanh thu thuần', '2024')
    assert _request('So sánh doanh thu năm 2024 và năm 2023 giữa các tài liệu') is None


def test_named_comparison_requires_two_unambiguous_selected_titles():
    question = 'So sánh doanh thu thuần năm 2024 của Vingroup và FPT?'
    documents = [{'title': 'Báo cáo Vingroup 2024'}, {'title': 'FPT - BCTC 2024'}]
    assert normalize_financial_comparison(question, documents) == 'So sánh doanh thu thuần năm 2024 giữa các tài liệu'
    assert normalize_financial_comparison(question, [documents[0], {'title': 'FPT Vingroup'}]) == question
    assert normalize_financial_comparison(question, documents[:1]) == question
    assert normalize_financial_comparison(question, [*documents, {'title': 'Other'}]) == question


def test_exact_answer_preserves_source_and_rejects_ambiguous_rows(tmp_path, monkeypatch):
    from app.reasoning import workspace_financial_rows as financial
    from app.models.answer import Answer

    path = tmp_path / 'report.pdf'
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.new_page()
        pdf.save(path)
    document = {'document_id': 'vg', 'source_path': str(path)}
    lines, evidence = sample()
    evidence['content'] = 'Revenue table'
    monkeypatch.setattr(financial, '_lines', lambda page: lines)
    question = 'So sánh doanh thu thuần năm 2024 giữa các tài liệu'
    result = exact_financial_answer(question, document, [evidence, {**evidence, 'document_id': 'other', 'page': 2}])
    assert result['grounding_status'] == 'grounded'
    assert Answer.model_validate(result)
    fact = result['metadata']['synthesis']['facts'][0]
    assert fact['value'] == '189068040'
    assert fact['raw_value'] == '189.068.040'
    assert fact['source_refs'][0]['bbox'] == {'x0': 195, 'y0': 70, 'x1': 235, 'y1': 80}
    assert fact['source_refs'][0]['document_id'] == 'vg'
    assert compare_documents([{'document_id': 'vg', 'answer': result}])['supported_document_ids'] == ['vg']
    assert exact_financial_answer(question, document, [evidence, {**evidence, 'evidence_id': 'other-page', 'page': 2}]) is None
    assert exact_financial_answer(question, document, []) is None
    assert exact_financial_answer('So sánh doanh thu năm 2024 và 2023 giữa các tài liệu', document, [evidence]) is None
    lines.append(line(20, 110, 180, 'Doanh thu thuần'))
    assert exact_financial_answer(question, document, [evidence]) is None


def test_exact_year_comparison_proves_both_cells(tmp_path, monkeypatch):
    from app.reasoning import workspace_financial_rows as financial
    from app.models.answer import Answer

    path = tmp_path / 'report.pdf'
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(path)
    lines, evidence = sample()
    evidence['content'] = 'Revenue table'
    monkeypatch.setattr(financial, '_lines', lambda page: lines)
    document = {'document_id': 'vg', 'source_path': str(path)}
    question = 'Doanh thu thuần năm 2024 tăng bao nhiêu so với năm 2023?'
    result = exact_financial_answer(question, document, [evidence], allow_single_period=False)
    assert Answer.model_validate(result)
    synthesis = result['metadata']['synthesis']
    assert [fact['period'] for fact in synthesis['facts']] == ['2024', '2023']
    assert [fact['value'] for fact in synthesis['facts']] == ['189068040', '161427568']
    assert [calc['result'] for calc in synthesis['calculations']] == ['27640472', '17.1']
    refs = synthesis['claims'][0]['source_refs']
    assert refs[0]['bbox']['x0'] == 195 and refs[1]['bbox']['x0'] == 270
    assert all(ref['document_id'] == 'vg' for ref in refs)
    reverse = exact_financial_answer('So sánh doanh thu thuần năm 2023 và 2024', document, [evidence])
    assert reverse['metadata']['synthesis']['calculations'][0]['result'] == '-27640472'
    assert 'Giảm' in reverse['answer']
    assert exact_financial_answer('So sánh doanh thu thuần năm 2024 và 2022', document, [evidence]) is None
    assert exact_financial_answer('So sánh doanh thu thuần năm 2024 giữa các tài liệu', document, [evidence], allow_single_period=False) is None
