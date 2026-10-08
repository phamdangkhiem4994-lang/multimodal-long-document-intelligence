"""Offline QA evaluation; answer overlap scores are not semantic accuracy."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import threading
import time
from pathlib import Path
from statistics import mean

import numpy as np

from .metrics import exact_match, token_f1


def _evidence_render_scale(evidence: dict) -> float:
    provenance = evidence.get('provenance') or []
    if 'formula_label_anchor' in provenance:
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


def evaluate_cases(pipeline, cases, *, top_k=5):
    if not cases or top_k < 1:
        raise ValueError('Need nonempty cases and positive top_k')
    for case in cases:
        for field in ('id', 'document_id', 'question', 'answers'):
            if not case.get(field):
                raise ValueError(f'Case requires nonempty {field}')
        if not isinstance(case['answers'], list) or not all(
            isinstance(answer, str) and answer.strip() for answer in case['answers']
        ):
            raise ValueError('answers must be a nonempty list of strings')
        pages = case.get('pages')
        if not isinstance(pages, list) or any(type(page) is not int or page < 1 for page in pages):
            raise ValueError('pages must be a list of positive PDF page numbers')
        if case.get('answerable', True) and not pages:
            raise ValueError('Answerable cases require evidence pages')
    rows = []
    with MemorySampler() as memory:
        for case in cases:
            start = time.perf_counter()
            error = None
            try:
                result = pipeline.run(case['question'], document_id=case['document_id'], top_k=top_k)
            except Exception as exc:
                result = {}
                error = str(exc)
            latency = time.perf_counter() - start
            answer = result.get('answer', '')
            pages = set(result.get('pages', []))
            metadata = result.get('metadata', {})
            gold_pages = set(case['pages'])
            answerable = case.get('answerable', True)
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
                'evidence_ids': [item['evidence_id'] for item in result.get('evidence', [])],
            })
    def summarize(group):
        summary = {'cases': len(group),
            'failed_cases': sum(row['error'] is not None for row in group),
            'vlm_cases': sum(row['generator'] == 'local-vlm' for row in group),
            'latency_mean_seconds': mean(row['latency_seconds'] for row in group),
            'latency_p95_seconds': float(np.percentile([row['latency_seconds'] for row in group], 95))}
        for key in ('exact_match', 'token_f1', 'page_hit_rate', 'page_precision',
                    'page_recall', 'all_pages_covered', 'abstention_accuracy'):
            values = [row[key] for row in group if row[key] is not None]
            summary[key] = mean(values) if values else None
        return summary

    summary = summarize(rows)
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
    parser.add_argument('--vector-store', choices=['numpy', 'faiss'], default='numpy',
                        help='Exact dense-vector search backend (no downloading)')
    args = parser.parse_args()
    if 'vlm' in args.mode and (not args.vlm_model or not args.vlm_model.is_dir()):
        parser.error('VLM mode requires an existing --vlm-model directory')
    if args.mode == 'visual_vlm' and (not args.visual_model or not args.visual_model.is_dir()):
        parser.error('visual_vlm requires an existing --visual-model directory')

    from app.ingestion.pipeline import DocumentIngestionPipeline
    from app.ingestion.ocr import create_ocr
    from app.indexing.indexer import HierarchicalIndexer
    from app.indexing.text_embeddings import HashingTextEmbedder
    from app.indexing.visual_embeddings import create_visual_embedder
    from app.reasoning.multimodal_reasoner import create_multimodal_reasoner
    from app.query.pipeline import QueryPipeline
    from app.retrieval.service import HybridRetrievalService
    import pymupdf

    dataset_bytes = args.dataset.read_bytes()
    dataset = json.loads(dataset_bytes)
    cases = copy.deepcopy(dataset['cases'])
    visual = create_visual_embedder('clip' if args.mode == 'visual_vlm' else 'none',
                                   model_path=args.visual_model, device='cpu')
    indexer = HierarchicalIndexer(embedder=HashingTextEmbedder(), visual_embedder=visual,
                                  vector_store_provider=args.vector_store)
    ocr = create_ocr('auto') if args.mode != 'text_only' else None
    if args.mode != 'text_only' and ocr is None:
        parser.error('OCR mode requires local Tesseract')
    document_ids = {}
    ingest_start = time.perf_counter()
    for name, source in dataset['documents'].items():
        source = (args.dataset.parent / source).resolve()
        print(f'Ingesting {name}: {source.name}', flush=True)
        expected_hash = dataset.get('document_hashes', {}).get(name)
        if expected_hash and hashlib.sha256(source.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f'Document SHA256 mismatch: {name}')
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
    report = evaluate_cases(QueryPipeline(HybridRetrievalService(indexer), multimodal_reasoner=reasoner),
                            cases, top_k=args.top_k)
    report['summary']['torch_cuda_peak_allocated_mb'] = cuda.max_memory_allocated() / 1024**2 if cuda else None
    report['summary']['torch_cuda_peak_reserved_mb'] = cuda.max_memory_reserved() / 1024**2 if cuda else None
    report['configuration'] = {
        'mode': args.mode, 'top_k': args.top_k, 'dataset': str(args.dataset.resolve()),
        'vector_store_provider': args.vector_store,
        'dataset_sha256': hashlib.sha256(dataset_bytes).hexdigest(),
        'document_sha256': document_ids,
        'text_embedding': 'hashing:384', 'reranker': 'heuristic',
        'ocr_language': getattr(ocr, 'language', None),
        'ocr_dpi': getattr(ocr, 'dpi', None),
        'ocr_policy': 'skip strips <2pt; full-page for >8 image regions',
        'omp_thread_limit': os.environ.get('OMP_THREAD_LIMIT'),
        'visual_model': str(args.visual_model) if args.visual_model else None,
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
