import math

from app.indexing.lexical import BM25Index


def test_lexical_document_frequencies_track_replacement_and_query_counts():
    index = BM25Index()
    index.add('a', 'revenue revenue')
    index.add('b', 'cost')
    index.add('a', 'cost growth')
    results = index.search('growth growth', 2)
    assert results[0]['id'] == 'a'
    # Only a contains "growth"; length normalization uses the current
    # corpus (a=2 tokens, b=1 token), not the replaced a document.
    length_factor = 1 - index.b + index.b * 2 / 1.5
    expected = 2 * math.log(2) * (index.k1 + 1) / (1 + index.k1 * length_factor)
    assert math.isclose(results[0]['score'], expected)
    assert all(item['score'] == 0 for item in index.search('revenue', 2))


def test_bm25_saturates_document_term_frequency():
    index = BM25Index()
    index.add('one', 'apple')
    index.add('three', 'apple apple apple')
    index.add('unrelated', 'banana')
    result = {hit['id']: hit['score'] for hit in index.search('apple', 3)}
    assert result['three'] > result['one'] > 0
    # More occurrences help, but the boost saturates instead of being 3x.
    assert result['three'] < 3 * result['one']


def test_bm25_normalizes_document_length():
    index = BM25Index()
    index.add('short', 'apple')
    index.add('long', 'apple ' + 'filler ' * 20)
    results = index.search('apple')
    assert [result['id'] for result in results[:2]] == ['short', 'long']
    assert results[0]['score'] > results[1]['score']


def test_bm25_replacement_rebuilds_frequency_and_length_without_ghost_terms():
    index = BM25Index()
    index.add('first', 'apple apple apple')
    index.add('second', 'banana')
    index.add('first', 'banana')
    assert index.search('apple')[0]['score'] == 0
    assert index._total_length == 2
    assert index._document_frequency['apple'] == 0
    assert all(hit['score'] > 0 for hit in index.search('banana'))


def test_bm25_handles_empty_index_and_empty_documents():
    index = BM25Index()
    assert index.search('apple') == []
    index.add('empty', '')
    assert index.search('apple')[0]['score'] == 0
    index.add('filled', 'apple')
    assert index.search('apple')[0]['id'] == 'filled'


def test_lexical_query_uses_index_statistics_without_retokenizing_corpus():
    index = BM25Index()
    index.add('a', 'revenue revenue')
    index.add('b', 'cost')
    calls = []
    original = index._tokens

    def track(text):
        calls.append(text)
        return original(text)

    index._tokens = track
    result = index.search('revenue', 2)
    assert result[0]['id'] == 'a'
    assert calls == ['revenue']


def test_coverage_recall_uses_distinct_query_terms_and_cached_document_tokens():
    index = BM25Index()
    for number in range(45):
        index.add(f'short-{number}', 'revenue 2024 profit')
        index.add(f'margin-{number}', 'margin')
    index.add('complete-long', 'revenue 2024 profit margin ' + 'filler ' * 200)

    assert 'complete-long' not in [hit['id'] for hit in index.search('revenue 2024 profit margin', 40)]
    original = index._tokens
    calls = []

    def track(text):
        calls.append(text)
        return original(text)

    index._tokens = track
    results = index.search_coverage('revenue 2024 profit margin', 40)
    assert results[0] == {'id': 'complete-long', 'score': 1.0}
    assert calls == ['revenue 2024 profit margin']
