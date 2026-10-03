import math

from app.indexing.lexical import BM25Index


def test_lexical_document_frequencies_track_replacement_and_query_counts():
    index = BM25Index()
    index.add('a', 'revenue revenue')
    index.add('b', 'cost')
    index.add('a', 'cost growth')
    results = index.search('growth growth', 2)
    assert results[0]['id'] == 'a'
    assert math.isclose(results[0]['score'], 2 * math.log(2))
    assert all(item['score'] == 0 for item in index.search('revenue', 2))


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
