import pymupdf
import pytest
from app.ingestion.aligned_tables import extract_aligned_tables
from app.reasoning.generator import GroundedAnswerGenerator


def table(identifier, rows, caption='', unit=''):
    return {'evidence_id': identifier, 'page': 1, 'type': 'table', 'caption': caption,
            'content': '\n'.join(' | '.join(row) for row in rows),
            'metadata': {'rows': rows, 'unit': unit}}


def test_text_answer_honors_requested_year_even_when_other_year_ranks_first():
    result = GroundedAnswerGenerator().generate('What is revenue in 2024?', [
        {'evidence_id': 'old', 'page': 1, 'type': 'text', 'content': 'Revenue in 2023 was 100 million USD.'},
        {'evidence_id': 'new', 'page': 2, 'type': 'text', 'content': 'Revenue in 2024 was 900 million USD.'},
    ])
    assert '900' in result['answer'] and '100' not in result['answer']


def test_year_table_also_honors_hop_row():
    result = GroundedAnswerGenerator().generate('Ở Bảng 3, câu hỏi 3-hop năm 2024 có F1-score là bao nhiêu?', [
        table('t', [['Loại câu hỏi', '2023', '2024'], ['1-hop', '98', '99'], ['2-hop', '89', '90'], ['3-hop', '79', '80']], 'Bảng 3. F1-score')])
    assert '80' in result['answer'] and '99' not in result['answer']


def test_year_table_honors_explicit_caption_number():
    result = GroundedAnswerGenerator().generate('What is revenue in 2024 in Table 3?', [
        table('wrong', [['Indicator', '2024'], ['Revenue', '100']], 'Table 2'),
        table('right', [['Indicator', '2024'], ['Revenue', '900']], 'Table 3')])
    assert '900' in result['answer'] and '100' not in result['answer']


def test_year_table_honors_requested_unit():
    result = GroundedAnswerGenerator().generate('What is revenue in 2024 in million USD?', [
        table('vnd', [['Indicator', '2024'], ['Revenue', '62000']], unit='billion VND'),
        table('usd', [['Indicator', '2024'], ['Revenue', '2500']], unit='million USD')])
    assert '2500 million USD' in result['answer'] and '62000' not in result['answer']


def test_hop_row_honors_method_qualifier():
    result = GroundedAnswerGenerator().generate('Ở Bảng 3, phương pháp Proposed cho câu hỏi 3-hop có F1-score là bao nhiêu?', [
        table('t', [['Loại câu hỏi', 'F1-score (%)'], ['Baseline 3-hop', '55'], ['Proposed 3-hop', '91']], 'Bảng 3. Thực nghiệm')])
    assert '91' in result['answer'] and '55' not in result['answer']


@pytest.mark.parametrize('header_label', ['Indicator', 'Category'])
def test_adjacent_borderless_tables_do_not_share_rows_or_bbox(header_label):
    with pymupdf.open() as document:
        page = document.new_page()
        for y, cells in [(90, [header_label, '2023', '2024']), (115, ['Revenue', '100', '200']),
                         (140, ['Cost', '60', '80']), (165, [header_label, '2023', '2024']),
                         (190, ['Profit', '40', '120']), (215, ['Margin', '40', '60'])]:
            for x, value in zip([60, 270, 360], cells):
                page.insert_text((x, y), value)
        tables = extract_aligned_tables(page)
    assert len(tables) == 2
    assert [row[0] for row in tables[0]['metadata']['rows']] == [header_label, 'Revenue', 'Cost']
    assert tables[0]['bbox']['y1'] < tables[1]['bbox']['y0']


def test_borderless_table_reconstructs_multiline_header_and_wrapped_row():
    with pymupdf.open() as document:
        page = document.new_page()
        for x, value in [(205, 'Precision'), (285, 'Recall'), (355, 'F1-score'),
                         (430, 'Time response avg')]:
            page.insert_text((x, 100), value)
        page.insert_text((60, 106), 'Method')
        for x, value in [(217, '(%)'), (294, '(%)'), (370, '(%)'), (466, '(ms)')]:
            page.insert_text((x, 112), value)

        page.insert_text((60, 124), 'Keyword search')
        page.insert_text((430, 124), 'Unstable')
        for x, value in [(215, '64'), (292, '51'), (368, '57')]:
            page.insert_text((x, 130), value)
        page.insert_text((60, 136), '(baseline)')
        page.insert_text((430, 136), '(depends on user)')

        for x, value in [(60, 'KG retrieval'), (215, '94'), (292, '90'),
                         (368, '92'), (466, '150')]:
            page.insert_text((x, 148), value)
        tables = extract_aligned_tables(page)

    assert len(tables) == 1
    assert tables[0]['metadata']['rows'] == [
        ['Method', 'Precision (%)', 'Recall (%)', 'F1-score (%)', 'Time response avg (ms)'],
        ['Keyword search (baseline)', '64', '51', '57', 'Unstable (depends on user)'],
        ['KG retrieval', '94', '90', '92', '150'],
    ]
    assert all(cell is not None for row in tables[0]['metadata']['cell_bboxes'] for cell in row)


@pytest.mark.parametrize('query,caption,unit', [
    ('What is revenue in 2024 in Table 3?', 'Table 2', ''),
    ('What is revenue in 2024 in million USD?', '', 'billion VND'),
])
def test_rejected_table_does_not_reenter_answer_through_fallback(query, caption, unit):
    result = GroundedAnswerGenerator().generate(query, [
        table('wrong', [['Indicator', '2024'], ['Revenue', '100']], caption, unit)])
    assert result['grounding_status'] == 'unsupported'
    assert '100' not in result['answer']


def test_shared_method_caption_does_not_override_row_qualifier():
    result = GroundedAnswerGenerator().generate('Ở Bảng 3, phương pháp Proposed cho câu hỏi 3-hop có F1-score là bao nhiêu?', [
        table('t', [['Loại câu hỏi', 'F1-score (%)'], ['Baseline 3-hop', '55'], ['Proposed 3-hop', '91']], 'Bảng 3. Baseline vs Proposed')])
    assert '91' in result['answer'] and '55' not in result['answer']


def test_component_list_of_another_system_does_not_override_matching_subject():
    result = GroundedAnswerGenerator().generate('What modules does the retrieval system include?', [
        {'evidence_id': 'billing', 'page': 1, 'type': 'text', 'content': 'The billing system has modules: (1) invoicing, (2) tax calculation.'},
        {'evidence_id': 'retrieval', 'page': 2, 'type': 'text', 'content': 'The retrieval system modules include storage, query engine and user interface.'}])
    assert 'storage' in result['answer'] and 'invoicing' not in result['answer']
