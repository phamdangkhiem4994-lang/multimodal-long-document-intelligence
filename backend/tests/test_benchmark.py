import pytest

from app.evaluation import benchmark as benchmark_module
from app.evaluation.benchmark import evaluate_cases
from app.query.pipeline import QueryPipeline
from app.retrieval.service import RetrievalResult


def test_page_rank_metrics_use_evidence_positions_without_double_counting_pages():
    import math

    class Retriever:
        def search(self, question, *, top_k, document_id):
            return RetrievalResult(evidence=[
                {'evidence_id': 'irrelevant', 'page': 9},
                {'evidence_id': 'first-relevant', 'page': 2},
                {'evidence_id': 'same-page-again', 'page': 2},
                {'evidence_id': 'second-relevant', 'page': 4},
            ])

    class Pipeline:
        retriever = Retriever()

        def run(self, question, **kwargs):
            return {'answer': 'yes', 'pages': [2], 'evidence': [], 'metadata': {}}

    report = evaluate_cases(Pipeline(), [{
        'id': 'ranked', 'document_id': 'doc', 'question': 'question',
        'answers': ['yes'], 'pages': [2, 4], 'category': 'ranked',
    }], top_k=4, measure_retrieval=True)
    row = report['rows'][0]
    assert row['retrieval_ranked_pages'] == [9, 2, 2, 4]
    assert row['retrieval_page_recall_at_k'] == 1.0
    assert row['retrieval_page_mrr_at_k'] == 0.5
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    ideal = 1 + 1 / math.log2(3)
    assert row['retrieval_page_ndcg_at_k'] == pytest.approx(dcg / ideal)
    assert report['summary']['retrieval_page_recall_at_k'] == 1.0


def test_unavailable_retriever_yields_null_rank_metrics_without_changing_answer():
    class Pipeline:
        def run(self, question, **kwargs):
            return {'answer': 'yes', 'pages': [2], 'evidence': [], 'metadata': {}}

    report = evaluate_cases(Pipeline(), [{
        'id': 'no-retriever', 'document_id': 'doc', 'question': 'q',
        'answers': ['yes'], 'pages': [2],
    }], measure_retrieval=True)
    assert report['rows'][0]['retrieval_page_recall_at_k'] is None
    assert report['summary']['retrieval_page_mrr_at_k'] is None
    assert report['summary']['exact_match'] == 1.0


def test_retriever_error_is_reported_separately_from_answer_failure():
    class Retriever:
        def search(self, question, **kwargs):
            raise RuntimeError('retrieval offline')

    class Pipeline:
        retriever = Retriever()

        def run(self, question, **kwargs):
            return {'answer': 'yes', 'pages': [2], 'evidence': [], 'metadata': {}}

    report = evaluate_cases(Pipeline(), [{
        'id': 'retrieval-error', 'document_id': 'doc', 'question': 'q',
        'answers': ['yes'], 'pages': [2],
    }], measure_retrieval=True)
    assert report['rows'][0]['retrieval_error'] == 'retrieval offline'
    assert report['rows'][0]['retrieval_page_recall_at_k'] is None
    assert report['summary']['exact_match'] == 1.0


@pytest.mark.parametrize('invalid', [
    {'answer': ['yes'], 'pages': [2]},
    {'answer': 'yes', 'pages': [2.0]},
    {'answer': 'yes', 'pages': [True]},
    {'answer': 'yes', 'pages': [-2]},
])
def test_malformed_pipeline_values_cannot_score_as_correct(invalid):
    class Pipeline:
        def run(self, question, **kwargs):
            return {**invalid, 'evidence': [], 'metadata': {}}

    report = evaluate_cases(Pipeline(), [{
        'id': 'case', 'document_id': 'doc', 'question': 'q',
        'answers': ['yes'], 'pages': [2],
    }])
    assert report['summary']['failed_cases'] == 1
    assert report['summary']['exact_match'] == 0.0
    assert report['summary']['page_hit_rate'] == 0.0
    assert report['rows'][0]['error']


def test_benchmark_visual_renderer_uses_runtime_scale_for_formula_crops():
    formula = {'provenance': ['visual:evidence_crop', 'formula_label_anchor']}
    vector_formula = {'type': 'formula', 'provenance': ['visual:vector_formula_region']}
    diagram = {'provenance': ['visual:evidence_crop', 'explicit_figure_caption']}
    normal = {'provenance': ['visual:evidence_crop', 'bbox_anchor']}

    assert benchmark_module._evidence_render_scale(formula) == 3.0
    assert benchmark_module._evidence_render_scale(vector_formula) == 3.0
    assert benchmark_module._evidence_render_scale(diagram) == 1.0
    assert benchmark_module._evidence_render_scale(normal) == 1.5


def test_benchmark_uses_local_model_family_for_visual_provider(tmp_path):
    (tmp_path / 'config.json').write_text('{"model_type":"siglip"}', encoding='utf-8')
    assert benchmark_module._visual_model_provider(tmp_path) == 'siglip'
    (tmp_path / 'config.json').write_text('{"model_type":"clip"}', encoding='utf-8')
    assert benchmark_module._visual_model_provider(tmp_path) == 'clip'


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


def test_generic_answerability_benchmark_covers_answerable_partial_and_unanswerable():
    answerable_evidence = {
        'evidence_id': 'revenue-2025',
        'document_id': 'generic-report',
        'page': 3,
        'type': 'text',
        'content': 'Revenue in 2025 reached 130 million USD.',
        'score': 0.9,
    }
    partial_evidence = {
        'evidence_id': 'revenue-2024',
        'document_id': 'generic-report',
        'page': 4,
        'type': 'text',
        'content': 'Revenue in 2024 reached 100 million USD.',
        'score': 0.9,
    }

    class ScenarioRetriever:
        def search(self, query, top_k=5, document_id=None):
            lowered = query.casefold()
            if '2025 revenue' in lowered:
                evidence = [answerable_evidence]
            elif '2024 revenue' in lowered:
                evidence = [partial_evidence]
            else:
                evidence = []
            return RetrievalResult(
                query=query,
                evidence=evidence,
                metadata={'visual_intent': False},
            )

        def expand(self, items):
            return list(items)

    report = evaluate_cases(
        QueryPipeline(ScenarioRetriever()),
        [
            {
                'id': 'answerable',
                'document_id': 'generic-report',
                'question': 'What was the 2025 revenue?',
                'answers': ['Revenue in 2025 reached 130 million USD.'],
                'pages': [3],
                'category': 'answerable',
            },
            {
                'id': 'partial',
                'document_id': 'generic-report',
                'question': 'What was the 2024 revenue, and what was the 2025 profit?',
                'answers': ['Not enough evidence for the 2025 profit.'],
                'pages': [],
                'answerable': False,
                'category': 'partially_answerable',
            },
            {
                'id': 'unanswerable',
                'document_id': 'generic-report',
                'question': 'What was the 2030 operating margin?',
                'answers': ['Not enough evidence.'],
                'pages': [],
                'answerable': False,
                'category': 'unanswerable',
            },
        ],
    )

    rows = {row['id']: row for row in report['rows']}
    assert rows['answerable']['grounding_status'] == 'grounded'
    assert rows['partial']['grounding_status'] == 'unsupported'
    assert rows['unanswerable']['grounding_status'] == 'unsupported'
    assert report['by_category']['partially_answerable']['abstention_accuracy'] == 1.0
    assert report['by_category']['unanswerable']['abstention_accuracy'] == 1.0
