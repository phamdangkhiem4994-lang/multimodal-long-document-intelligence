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


def test_unanswerable_case_measures_abstention_without_rewarding_page_scores():
    class Pipeline:
        def run(self, question, **kwargs):
            return {'answer': 'Không đủ bằng chứng.', 'grounding_status': 'unsupported',
                    'pages': [], 'evidence': [], 'metadata': {}}

    report = evaluate_cases(Pipeline(), [{
        'id': 'unknown', 'document_id': 'd', 'question': 'unknown metric',
        'answers': ['Không đủ bằng chứng.'], 'pages': [], 'answerable': False,
        'category': 'unanswerable',
    }])
    assert report['summary']['abstention_accuracy'] == 1.0
    assert report['summary']['page_hit_rate'] is None
    assert report['by_category']['unanswerable']['cases'] == 1


def test_multihop_case_requires_all_evidence_pages_for_full_coverage():
    class Pipeline:
        def run(self, question, **kwargs):
            return {'answer': 'a', 'pages': [11], 'evidence': [], 'metadata': {}}

    report = evaluate_cases(Pipeline(), [{
        'id': 'multi', 'document_id': 'd', 'question': 'q',
        'answers': ['a'], 'pages': [11, 51], 'category': 'multihop',
    }])
    assert report['rows'][0]['all_pages_covered'] == 0.0
    assert report['by_category']['multihop']['page_recall'] == 0.5
