import pytest

from app.evaluation.benchmark import evaluate_cases


def test_benchmark_scores_alternate_answers_and_keeps_failures_in_denominator():
    class Pipeline:
        def run(self, question, **kwargs):
            if question == 'broken':
                raise RuntimeError('inference failed')
            return {'answer': 'Năm sự việc', 'pages': [22], 'evidence': [],
                    'metadata': {'generator': 'offline-template'}}

    cases = [
        {'id': 'ok', 'document_id': 'd', 'question': 'count',
         'answers': ['5 sự việc', 'Năm sự việc'], 'pages': [22]},
        {'id': 'fail', 'document_id': 'd', 'question': 'broken',
         'answers': ['anything'], 'pages': [6]},
    ]
    report = evaluate_cases(Pipeline(), cases)
    assert report['summary']['exact_match'] == 0.5
    assert report['summary']['token_f1'] == 0.5
    assert report['summary']['page_hit_rate'] == 0.5
    assert report['summary']['failed_cases'] == 1
    assert report['rows'][0]['generator'] == 'offline-template'
    assert report['rows'][1]['error'] == 'inference failed'


def test_benchmark_rejects_unlabelled_cases_before_running():
    with pytest.raises(ValueError, match='answers'):
        evaluate_cases(None, [{'id': 'x', 'document_id': 'd', 'question': 'q'}])
