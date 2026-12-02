"""Scoping and deep-row recall for ownership questions in long reports."""

from app.indexing.indexer import HierarchicalIndexer
from app.query.pipeline import QueryPipeline
from app.retrieval.service import HybridRetrievalService


QUESTION = (
    "Tỷ lệ biểu quyết và tỷ lệ lợi ích của Công ty Cổ phần Sản xuất "
    "Thiết bị Sao Bắc là bao nhiêu?"
)
ENTITY = "Công ty Cổ phần Sản xuất Thiết bị Sao Bắc"


def _table(element_id: str, voting: str, interest: str) -> dict:
    return {
        "element_id": element_id,
        "type": "table",
        "page": 171,
        "bbox": {"x0": 10, "y0": 20, "x1": 450, "y1": 600},
        "content": f"{ENTITY} | {voting} | {interest} " + "phụ lục " * 1500,
        "metadata": {
            "rows": [["59", ENTITY, "Sao Bắc", voting, interest, "", ""]],
            "column_headers": [
                "STT", "Tên công ty", "Tên viết tắt", "Tỷ lệ biểu quyết",
                "Tỷ lệ lợi ích", "Trụ sở", "Ngành nghề",
            ],
            "cell_bboxes": [[{"x0": n * 12.0} for n in range(7)]],
        },
    }


def test_ownership_recall_recovers_table_beyond_lexical_top_k_and_keeps_region():
    index = HierarchicalIndexer()
    # A short exact-token sentence systematically outranks a long PDF table
    # under Okapi BM25 length normalization, even if the table has the row.
    distractors = [
        {"element_id": f"text-{n}", "type": "text", "page": n + 1,
         "content": QUESTION}
        for n in range(90)
    ]
    index.index({"document_id": "annual", "elements": [*distractors, _table("actual", "99,90", "50,62")]})
    index.index({"document_id": "other", "elements": [_table("other-entity", "20,00", "30,00")]})

    assert "actual" not in {hit["id"] for hit in index.search_text(QUESTION, k=40, document_id="annual")}
    result = HybridRetrievalService(index).search(QUESTION, top_k=5, document_id="annual")

    chosen = next(item for item in result.evidence if item["evidence_id"] == "actual")
    assert chosen["document_id"] == "annual"
    assert chosen["page"] == 171
    assert chosen["bbox"] == {"x0": 10, "y0": 20, "x1": 450, "y1": 600}
    assert chosen["metadata"]["cell_bboxes"][0][3]["x0"] == 36.0
    assert "ownership_row" in chosen["provenance"]
    assert "other-entity" not in {item["evidence_id"] for item in result.evidence}


def test_ownership_row_recall_requires_exact_legal_name():
    index = HierarchicalIndexer()
    wrong = _table("different-company", "99,90", "50,62")
    wrong["metadata"]["rows"][0][1] = "Công ty Cổ phần Đầu tư Thiết bị Sao Bắc"
    index.index({"document_id": "annual", "elements": [wrong]})

    result = HybridRetrievalService(index).search(QUESTION, document_id="annual")
    assert "ownership_row" not in result.metadata["sources"]


def _ownership_row(identity, name, interest, page):
    table = _table(identity, '99,50', interest)
    table['page'] = page
    table['content'] = f'1 | {name} | 99,50 | {interest}'
    table['metadata']['rows'][0][1] = name
    return table


def test_ownership_lookup_does_not_treat_words_inside_the_legal_name_as_topic_filters():
    name = 'Công ty TNHH Kinh doanh Thương mại và Dịch vụ Sao Bắc'
    table = _ownership_row('exact', name, '50,36', 5)
    index = HierarchicalIndexer()
    index.index({'document_id': 'annual', 'elements': [table]})
    answer = QueryPipeline(HybridRetrievalService(index)).run(
        f'{name} (Sao Bắc Trading) có tỷ lệ biểu quyết và tỷ lệ lợi ích bao nhiêu?',
        document_id='annual',
    )
    assert answer['grounding_status'] == 'grounded'
    assert '99,50%' in answer['answer'] and '50,36%' in answer['answer']
    assert [cell['column_index'] for cell in answer['metadata']['selected_cells']] == [3, 4]


def test_ownership_comparison_uses_the_same_metric_from_two_exact_rows_and_cites_both():
    index = HierarchicalIndexer()
    index.index({'document_id': 'annual', 'elements': [
        _ownership_row('alpha', 'Công ty Thiết bị Alpha Canada Inc.', '50,65', 5),
        _ownership_row('beta', 'Công ty Thiết bị Beta India Private Limited', '50,94', 6),
        _ownership_row('decoy', 'Công ty Thiết bị Beta France Private Limited', '90,00', 6),
    ]})
    answer = QueryPipeline(HybridRetrievalService(index)).run(
        'So sánh tỷ lệ lợi ích của Thiết bị Alpha Canada Inc. và Thiết bị Beta India Private Limited. '
        'Công ty nào cao hơn và bao nhiêu điểm phần trăm?',
        document_id='annual', top_k=1,
    )
    assert answer['grounding_status'] == 'grounded'
    assert answer['pages'] == [5, 6]
    assert 'Beta India Private Limited cao hơn 0,29 điểm phần trăm' in answer['answer']
    assert {cell['evidence_id'] for cell in answer['metadata']['selected_cells']} == {'alpha', 'beta'}
    assert all(cell['column_index'] == 4 and cell['bbox'] for cell in answer['metadata']['selected_cells'])
    assert answer['metadata']['synthesis']['calculations'][0]['validation_status'] == 'valid'
    missing = QueryPipeline(HybridRetrievalService(index)).run(
        'So sánh tỷ lệ lợi ích của Thiết bị Alpha Canada Inc. và Thiết bị Beta Germany Private Limited. '
        'Công ty nào cao hơn và bao nhiêu điểm phần trăm?',
        document_id='annual', top_k=1,
    )
    assert missing['grounding_status'] == 'unsupported'
    assert missing['metadata']['answer_evidence_ids'] == []


def test_anonymous_label_identity_requires_an_explicit_name_mapping_in_the_table():
    question = 'Trong bảng so sánh doanh số, hãng A có tên thương hiệu thật là gì theo chính bảng đó?'
    for headers, rows, grounded in [
        (['Hãng', 'Doanh số'], [['Hãng A', '10'], ['Hãng B', '20']], False),
        (['Ký hiệu', 'Tên thương hiệu'], [['Hãng A', 'Sao Bắc'], ['Hãng B', 'Sao Nam']], True),
    ]:
        index = HierarchicalIndexer()
        index.index({'document_id': 'annual', 'elements': [{
            'element_id': 'sales', 'page': 4, 'type': 'table',
            'content': 'Bảng so sánh doanh số | ' + str(rows), 'metadata': {'rows': [headers, *rows]},
        }]})
        answer = QueryPipeline(HybridRetrievalService(index)).run(question, document_id='annual')
        assert answer['grounding_status'] == ('grounded' if grounded else 'unsupported')
        assert answer['metadata']['answer_evidence_ids'] == (['sales'] if grounded else [])
        if grounded:
            assert 'Sao Bắc' in answer['answer']
