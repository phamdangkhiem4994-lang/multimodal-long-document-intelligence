"""Offline QA evaluation; answer overlap scores are not semantic accuracy."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import platform
import threading
import time
from pathlib import Path
from statistics import mean

import numpy as np

from .metrics import exact_match, token_f1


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
        for field in ('id', 'document_id', 'question', 'answers', 'pages'):
            if not case.get(field):
                raise ValueError(f'Case requires nonempty {field}')
        if not isinstance(case['answers'], list) or not all(
            isinstance(answer, str) and answer.strip() for answer in case['answers']
        ):
            raise ValueError('answers must be a nonempty list of strings')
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
            rows.append({
                'id': case['id'], 'question': case['question'], 'answer': answer,
                'exact_match': max(exact_match(answer, ref) for ref in case['answers']) if not error else 0.0,
                'token_f1': max(token_f1(answer, ref) for ref in case['answers']) if not error else 0.0,
                'page_hit_rate': float(bool(pages & set(case['pages']))) if not error else 0.0,
                'page_precision': len(pages & set(case['pages'])) / len(pages) if pages else 0.0,
                'page_recall': len(pages & set(case['pages'])) / len(set(case['pages'])),
                'latency_seconds': latency, 'generator': metadata.get('generator'),
                'fallback': metadata.get('multimodal_fallback'), 'error': error,
                'predicted_pages': sorted(pages),
                'evidence_ids': [item['evidence_id'] for item in result.get('evidence', [])],
            })
    return {'rows': rows, 'summary': {
        **{key: mean(row[key] for row in rows) for key in (
            'exact_match', 'token_f1', 'page_hit_rate', 'page_precision', 'page_recall')},
        'cases': len(rows), 'failed_cases': sum(row['error'] is not None for row in rows),
        'vlm_cases': sum(row['generator'] == 'local-vlm' for row in rows),
        'latency_mean_seconds': mean(row['latency_seconds'] for row in rows),
        'latency_p95_seconds': float(np.percentile([row['latency_seconds'] for row in rows], 95)),
        'query_process_peak_rss_mb': memory.peak,
    }}


def main():
    parser = argparse.ArgumentParser(description='Benchmark offline, each mode in a fresh process')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--mode', choices=['text_only', 'ocr_text', 'ocr_vlm', 'visual_vlm'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--vlm-model', type=Path)
    parser.add_argument('--visual-model', type=Path)
    parser.add_argument('--top-k', type=int, default=5)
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

    dataset = json.loads(args.dataset.read_text(encoding='utf-8'))
    cases = copy.deepcopy(dataset['cases'])
    visual = create_visual_embedder('clip' if args.mode == 'visual_vlm' else 'none',
                                   model_path=args.visual_model, device='cpu')
    indexer = HierarchicalIndexer(embedder=HashingTextEmbedder(), visual_embedder=visual)
    ocr = create_ocr('auto') if args.mode != 'text_only' else None
    if args.mode != 'text_only' and ocr is None:
        parser.error('OCR mode requires local Tesseract')
    document_ids = {}
    ingest_start = time.perf_counter()
    for name, source in dataset['documents'].items():
        source = (args.dataset.parent / source).resolve()
        document = DocumentIngestionPipeline(ocr=ocr).ingest(source)
        if args.mode != 'text_only' and document['metadata']['processing_status'] != 'ready':
            raise RuntimeError(f'OCR ingestion incomplete: {source}')
        indexer.index(document)
        document_ids[name] = document['document_id']
    for case in cases:
        case['document_id'] = document_ids[case.pop('document')]

    def load_image(item):
        source = indexer.documents[item['document_id']]['source_path']
        with pymupdf.open(source) as pdf:
            return indexer._render_region(pdf[item['page'] - 1], item['bbox'])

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
        'dataset_sha256': hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        'document_sha256': document_ids,
        'text_embedding': 'hashing:384', 'reranker': 'heuristic',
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
