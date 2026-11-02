"""Offline QA evaluation; answer overlap scores are not semantic accuracy.

Repeatable PowerShell invocations from the repository root:
  $env:PYTHONPATH='backend'
  python -m app.evaluation.benchmark --dataset docs/evaluation/slides-regression.json --mode text_only --variant proposed --measure-retrieval --output workspace/benchmarks/proposed-text
  python -m app.evaluation.benchmark --dataset docs/evaluation/slides-regression.json --mode text_only --variant without_bm25 --measure-retrieval --output workspace/benchmarks/without-bm25-text

Each invocation rebuilds its own index. Compare matching dataset hashes, model
files and modes. BM25Index uses Okapi BM25 document TF and length normalization.
The decomposition ablation suppresses subquery retrieval; the production query
pipeline still uses clause parsing for structured answer selection.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import sys
import threading
import time
from pathlib import Path
from statistics import mean

import numpy as np

from .metrics import exact_match, token_f1, recall_at_k, reciprocal_rank, ndcg_at_k


def _visual_model_provider(model_path: Path) -> str:
    """Use the offline model's own config, not the benchmark mode's name."""
    config = json.loads((model_path / 'config.json').read_text(encoding='utf-8'))
    model_type = str(config.get('model_type', '')).lower()
    if model_type.startswith('siglip'):
        return 'siglip'
    if model_type.startswith('clip'):
        return 'clip'
    raise ValueError(f'Unsupported local visual model_type: {model_type!r}')


def _evidence_render_scale(evidence: dict) -> float:
    provenance = evidence.get('provenance') or []
    if ('formula_label_anchor' in provenance
            or 'visual:vector_formula_region' in provenance):
        return 3.0
    if 'explicit_figure_caption' in provenance:
        return 1.0
    return 1.5


class MemorySampler:
    """Sample process RSS. Missing telemetry is null, never zero."""

    def __enter__(self):
        self.peak = None
        self.stop = threading.Event()
        try:
            import psutil
            self.process = psutil.Process()
        except ImportError:
            self.process = None
        self.sample()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        if self.process is not None:
            value = self.process.memory_info().rss / 1024**2
            self.peak = max(self.peak or 0, value)

    def loop(self):
        while not self.stop.wait(0.05):
            self.sample()

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.sample()


def evaluate_cases(pipeline, cases, *, top_k=5, measure_retrieval=False):
    if not cases or top_k < 1:
        raise ValueError('Need nonempty cases and positive top_k')
    seen_ids = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError('Each case must be an object')
        for field in ('id', 'document_id', 'question', 'answers'):
            if not case.get(field):
                raise ValueError(f'Case requires nonempty {field}')
        if case['id'] in seen_ids:
            raise ValueError(f'Duplicate case id: {case["id"]}')
        seen_ids.add(case['id'])
        if not isinstance(case['answers'], list) or not all(
            isinstance(answer, str) and answer.strip() for answer in case['answers']
        ):
            raise ValueError('answers must be a nonempty list of strings')
        pages = case.get('pages')
        if not isinstance(pages, list) or any(type(page) is not int or page < 1 for page in pages):
            raise ValueError('pages must be a list of positive PDF page numbers')
        if case.get('answerable', True) and not pages:
            raise ValueError('Answerable cases require evidence pages')
        if type(case.get('answerable', True)) is not bool:
            raise ValueError('answerable must be a boolean')
        if 'claims' in case and (not isinstance(case['claims'], list) or
                                 not all(isinstance(item, dict) for item in case['claims'])):
            raise ValueError('claims must be a list of claim objects')
    rows = []
    with MemorySampler() as memory:
        for case in cases:
            start = time.perf_counter()
            error = None
            retrieval_error = None
            ranked_pages = None
            if measure_retrieval and case.get('answerable', True):
                retriever = getattr(pipeline, 'retriever', None)
                if retriever is not None and callable(getattr(retriever, 'search', None)):
                    try:
                        hits = retriever.search(
                            case['question'], top_k=top_k, document_id=case['document_id']
                        ).evidence
                        ranked_pages = [int(hit.get('page') or 0) for hit in hits[:top_k]]
                    except Exception as exc:
                        retrieval_error = str(exc)
            try:
                kwargs = {'document_id': case['document_id'], 'top_k': top_k}
                if 'claims' in case:
                    kwargs['claims'] = case['claims']
                result = pipeline.run(case['question'], **kwargs)
                if not isinstance(result, dict):
                    raise ValueError('Pipeline response must be an object')
                if not isinstance(result.get('answer', ''), str):
                    raise ValueError('Pipeline answer must be a string')
                if not isinstance(result.get('pages', []), (list, tuple, set)):
                    raise ValueError('Pipeline pages must be a collection')
                if any(type(page) is not int or page < 1
                       for page in result.get('pages', [])):
                    raise ValueError('Pipeline pages must contain positive integers')
                if not isinstance(result.get('evidence', []), list):
                    raise ValueError('Pipeline evidence must be a list')
                if not isinstance(result.get('metadata', {}), dict):
                    raise ValueError('Pipeline metadata must be an object')
                if any(not isinstance(item, dict) for item in result.get('evidence', [])):
                    raise ValueError('Pipeline evidence items must be objects')
            except Exception as exc:
                result = {}
                error = str(exc)
            latency = time.perf_counter() - start
            answer = result.get('answer', '')
            pages = set(result.get('pages', []))
            metadata = result.get('metadata') or {}
            gold_pages = set(case['pages'])
            answerable = case.get('answerable', True)
            ranked_unique = []
            if ranked_pages is not None:
                ranked_unique = [str(page) if page > 0 and page not in ranked_pages[:index] else f'unlabelled:{index}'
                                 for index, page in enumerate(ranked_pages)]
            gold_ranked = {str(page) for page in gold_pages}
            page_retrieval_scores = (
                (recall_at_k(ranked_unique, gold_ranked, top_k),
                 reciprocal_rank(ranked_unique, gold_ranked),
                 ndcg_at_k(ranked_unique, gold_ranked, top_k))
                if ranked_pages is not None and answerable else (None, None, None)
            )
            rows.append({
                'id': case['id'], 'question': case['question'], 'answer': answer,
                'category': case.get('category', 'unspecified'),
                'grounding_status': result.get('grounding_status'),
                'abstention_accuracy': float(not error and result.get('grounding_status') == 'unsupported') if not answerable else None,
                'exact_match': max(exact_match(answer, ref) for ref in case['answers']) if not error else 0.0,
                'token_f1': max(token_f1(answer, ref) for ref in case['answers']) if not error else 0.0,
                'page_hit_rate': float(not error and bool(pages & gold_pages)) if answerable else None,
                'page_precision': (len(pages & gold_pages) / len(pages) if pages and not error else 0.0) if answerable else None,
                'page_recall': (len(pages & gold_pages) / len(gold_pages) if not error else 0.0) if answerable else None,
                'all_pages_covered': float(not error and gold_pages <= pages) if answerable else None,
                'latency_seconds': latency, 'generator': metadata.get('generator'),
                'fallback': metadata.get('multimodal_fallback'), 'error': error,
                'predicted_pages': sorted(pages),
                'evidence_ids': [item.get('evidence_id') for item in result.get('evidence', [])
                                 if item.get('evidence_id')],
                'retrieval_ranked_pages': ranked_pages,
                'retrieval_page_recall_at_k': page_retrieval_scores[0],
                'retrieval_page_mrr_at_k': page_retrieval_scores[1],
                'retrieval_page_ndcg_at_k': page_retrieval_scores[2],
                'retrieval_error': retrieval_error,
            })
    def summarize(group):
        summary = {'cases': len(group),
            'failed_cases': sum(row['error'] is not None for row in group),
            'vlm_cases': sum(row['generator'] == 'local-vlm' for row in group),
            'latency_mean_seconds': mean(row['latency_seconds'] for row in group),
            'latency_p95_seconds': float(np.percentile([row['latency_seconds'] for row in group], 95))}
        for key in ('exact_match', 'token_f1', 'page_hit_rate', 'page_precision',
                    'page_recall', 'all_pages_covered', 'abstention_accuracy',
                    'retrieval_page_recall_at_k', 'retrieval_page_mrr_at_k',
                    'retrieval_page_ndcg_at_k'):
            values = [row[key] for row in group if row[key] is not None]
            summary[key] = mean(values) if values else None
        return summary

    summary = summarize(rows)
    summary['retrieval_metric_level'] = 'gold_pages / ranked evidence' if measure_retrieval else None
    summary['query_process_peak_rss_mb'] = memory.peak
    return {'rows': rows, 'summary': summary, 'by_category': {
        category: summarize([row for row in rows if row['category'] == category])
        for category in sorted({row['category'] for row in rows})}}


def main():
    parser = argparse.ArgumentParser(description='Benchmark offline, each mode in a fresh process')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--mode', choices=['text_only', 'ocr_text', 'ocr_vlm', 'visual_vlm'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--vlm-model', type=Path)
    parser.add_argument('--visual-model', type=Path)
    parser.add_argument('--top-k', type=int, default=5)
    from .variants import (VARIANTS, VariantIndexer, VariantRetriever,
                           VariantQueryPipeline, effective_variant, variant_configuration)
    parser.add_argument('--variant', choices=sorted(VARIANTS),
                        help='Evaluation-only baseline/ablation; omit for legacy behavior')
    parser.add_argument('--measure-retrieval', action='store_true',
                        help='Measure first-stage retrieval against gold PDF pages (extra search per case)')
    parser.add_argument('--vector-store', choices=['numpy', 'faiss'],
                        help='Exact dense-vector backend; when using --variant it must match the variant')
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error('--top-k must be positive')
    selected = VARIANTS.get(args.variant)
    if selected and selected.visual_backend == 'colpali_colqwen':
        parser.error('ColPali/ColQwen retrieval is not implemented in this runtime')
    if args.variant == 'baseline_b' and args.mode != 'visual_vlm':
        parser.error('baseline_b requires visual_vlm and a CLIP visual model')
    if 'vlm' in args.mode and (not args.vlm_model or not args.vlm_model.is_dir()):
        parser.error('VLM mode requires an existing --vlm-model directory')
    if args.mode == 'visual_vlm' and (not args.visual_model or not args.visual_model.is_dir()):
        parser.error('visual_vlm requires an existing --visual-model directory')
    if selected and args.vector_store and args.vector_store != selected.vector_backend:
        parser.error(f'{args.variant} requires --vector-store {selected.vector_backend}')
    vector_provider = (selected.vector_backend if selected else (args.vector_store or 'numpy'))

    from app.ingestion.pipeline import DocumentIngestionPipeline
    from app.ingestion.ocr import create_ocr
    from app.indexing.text_embeddings import HashingTextEmbedder
    from app.indexing.visual_embeddings import create_visual_embedder
    from app.reasoning.multimodal_reasoner import create_multimodal_reasoner
    from app.indexing.indexer import HierarchicalIndexer
    from app.query.pipeline import QueryPipeline
    from app.retrieval.service import HybridRetrievalService
    import pymupdf

    dataset_bytes = args.dataset.read_bytes()
    dataset = json.loads(dataset_bytes)
    if (not isinstance(dataset, dict) or not isinstance(dataset.get('documents'), dict)
            or not dataset['documents'] or not isinstance(dataset.get('cases'), list)
            or not dataset['cases']):
        parser.error('Dataset requires nonempty documents mapping and cases list')
    cases = copy.deepcopy(dataset['cases'])
    seen_case_ids = set()
    for case in cases:
        if (not isinstance(case, dict)
                or not isinstance(case.get('id'), str) or not case['id'].strip()
                or not isinstance(case.get('document'), str) or not case['document'].strip()):
            parser.error('Each dataset case requires nonempty string id and document')
        if case['id'] in seen_case_ids:
            parser.error(f'Duplicate dataset case id: {case["id"]}')
        seen_case_ids.add(case['id'])
        if case['document'] not in dataset['documents']:
            parser.error(f'Case {case["id"]} uses unknown document: {case["document"]}')
    if any(not isinstance(source, str) or not source.strip()
           for source in dataset['documents'].values()):
        parser.error('Document paths must be nonempty strings')
    if args.variant == 'without_verification' and not any(
        isinstance(case, dict) and case.get('claims') for case in cases
    ):
        parser.error('without_verification requires cases with caller-supplied claims')
    visual_provider = _visual_model_provider(args.visual_model) if args.mode == 'visual_vlm' else 'none'
    try:
        effective = (effective_variant(selected, mode=args.mode, visual_provider=visual_provider)
                     if selected else None)
    except ValueError as exc:
        parser.error(str(exc))
    active_visual_provider = (visual_provider if effective is None or effective.visual_retrieval
                              else 'none')
    visual = create_visual_embedder(active_visual_provider,
                                   model_path=args.visual_model, device='cpu')
    index_options = dict(
        embedder=HashingTextEmbedder() if effective is None or effective.dense_text else None,
        visual_embedder=visual, vector_store_provider=vector_provider,
    )
    indexer = (VariantIndexer(effective, **index_options) if effective
               else HierarchicalIndexer(**index_options))
    ocr = create_ocr('auto') if args.mode != 'text_only' else None
    if args.mode != 'text_only' and ocr is None:
        parser.error('OCR mode requires local Tesseract')
    document_ids = {}
    document_hashes = {}
    ingest_start = time.perf_counter()
    for name, source in dataset['documents'].items():
        source = (args.dataset.parent / source).resolve()
        print(f'Ingesting {name}: {source.name}', flush=True)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        expected_hash = dataset.get('document_hashes', {}).get(name)
        if expected_hash and digest != expected_hash:
            raise ValueError(f'Document SHA256 mismatch: {name}')
        document_hashes[name] = digest
        document = DocumentIngestionPipeline(ocr=ocr).ingest(source)
        if args.mode != 'text_only' and document['metadata']['processing_status'] != 'ready':
            raise RuntimeError(f'OCR ingestion incomplete: {source}')
        indexer.index(document)
        document_ids[name] = document['document_id']
        print(f'Indexed {name}: {document["page_count"]} pages', flush=True)
    for case in cases:
        case['document_id'] = document_ids[case.pop('document')]

    def load_image(item):
        source = indexer.documents[item['document_id']]['source_path']
        with pymupdf.open(source) as pdf:
            page = pdf[item['page'] - 1]
            bbox = item['bbox']
            rect = pymupdf.Rect(
                float(bbox.get('x0', 0.0)),
                float(bbox.get('y0', 0.0)),
                float(bbox.get('x1', 0.0)),
                float(bbox.get('y1', 0.0)),
            ) & page.rect
            if rect.is_empty or rect.width <= 0 or rect.height <= 0:
                return None
            scale = _evidence_render_scale(item)
            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale),
                clip=rect,
                alpha=False,
            )
            return pixmap.tobytes('png')

    reasoner = create_multimodal_reasoner('local-vlm' if 'vlm' in args.mode else 'none',
        model_path=args.vlm_model, device='auto', image_loader=load_image, max_new_tokens=64)
    cuda = None
    if 'vlm' in args.mode:
        import torch
        if torch.cuda.is_available():
            cuda = torch.cuda
            cuda.reset_peak_memory_stats()
    ingest_seconds = time.perf_counter() - ingest_start
    pipeline = (
        VariantQueryPipeline(VariantRetriever(indexer, effective), effective,
                             multimodal_reasoner=reasoner)
        if effective else
        QueryPipeline(HybridRetrievalService(indexer), multimodal_reasoner=reasoner)
    )
    report = evaluate_cases(pipeline, cases, top_k=args.top_k,
                            measure_retrieval=args.measure_retrieval)
    report['summary']['torch_cuda_peak_allocated_mb'] = cuda.max_memory_allocated() / 1024**2 if cuda else None
    report['summary']['torch_cuda_peak_reserved_mb'] = cuda.max_memory_reserved() / 1024**2 if cuda else None
    report['configuration'] = {
        'mode': args.mode, 'top_k': args.top_k, 'dataset': str(args.dataset.resolve()),
        'measure_retrieval': args.measure_retrieval,
        'vector_store_provider': vector_provider,
        'dataset_sha256': hashlib.sha256(dataset_bytes).hexdigest(),
        'document_sha256': document_hashes,
        'document_ids': document_ids,
        'text_embedding': 'hashing:384' if effective is None or effective.dense_text else 'disabled',
        'reranker': 'heuristic' if effective is None or effective.reranker else 'fusion-only',
        'variant': args.variant or 'legacy',
        'variant_requested': variant_configuration(selected) if selected else None,
        'variant_effective': variant_configuration(effective) if effective else None,
        'command': [sys.executable, '-m', 'app.evaluation.benchmark', *sys.argv[1:]],
        'limitations': [
            'EM/F1 are token/character overlap, not semantic accuracy.',
            'BM25Index uses Okapi BM25; lexical fusion weights need evaluation on held-out documents.',
            'Claim verification toggle concerns caller-supplied claims only.',
            'Decomposition ablation suppresses clause retrieval, not structured answer clause parsing.',
            'Hierarchy ablation removes section context and derived item-level children.',
            'A mode without visual embeddings disables visual retrieval for all variants.',
            'Retrieval metrics, if enabled, use an additional first-stage search.',
        ],
        'ocr_language': getattr(ocr, 'language', None),
        'ocr_dpi': getattr(ocr, 'dpi', None),
        'ocr_policy': 'skip strips <2pt; full-page for >8 image regions',
        'omp_thread_limit': os.environ.get('OMP_THREAD_LIMIT'),
        'visual_model': str(args.visual_model) if args.visual_model else None,
        'visual_provider': active_visual_provider,
        'vlm_model': str(args.vlm_model) if args.vlm_model else None,
        'platform': platform.platform(), 'ingest_and_index_seconds': ingest_seconds,
        'latency_policy': 'first query includes lazy model load; no warmup',
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    with (args.output / 'cases.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report['rows'][0]))
        writer.writeheader()
        writer.writerows(report['rows'])
    print(json.dumps(report['summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
