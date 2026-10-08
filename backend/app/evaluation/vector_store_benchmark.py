"""Reproducible offline comparison of NumPy and exact FAISS cosine search."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from app.indexing.vector_store import create_vector_store


def compare_vector_stores(*, items: int = 3000, dimensions: int = 384,
                          queries: int = 80, k: int = 10, seed: int = 42) -> dict:
    if min(items, dimensions, queries, k) < 1 or k > items:
        raise ValueError("items, dimensions, queries and k must be positive; k <= items")

    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((items, dimensions), dtype=np.float32)
    query_vectors = rng.standard_normal((queries, dimensions), dtype=np.float32)
    ids = [str(item) for item in range(items)]
    results = {}
    ranked = {}
    for provider in ("numpy", "faiss"):
        store = create_vector_store(provider)
        start = time.perf_counter()
        for item_id, vector in zip(ids, vectors):
            store.add(item_id, vector.tolist())
        index_seconds = time.perf_counter() - start
        store.search(query_vectors[0].tolist(), k=k)  # Warm up search.
        times = []
        found = []
        for query in query_vectors:
            start = time.perf_counter()
            hits = store.search(query.tolist(), k=k)
            times.append((time.perf_counter() - start) * 1000)
            found.append(hits)
        ranked[provider] = found
        results[provider] = {
            "index_seconds": index_seconds,
            "search_mean_ms": float(np.mean(times)),
            "search_p50_ms": float(np.percentile(times, 50)),
            "search_p95_ms": float(np.percentile(times, 95)),
            "queries_per_second": 1000 * queries / sum(times),
        }

    expected = ranked["numpy"]
    actual = ranked["faiss"]
    return {
        "config": {"items": items, "dimensions": dimensions, "queries": queries,
                   "k": k, "seed": seed, "metric": "exact_cosine",
                   "data": "seeded_random_vectors", "platform": platform.platform()},
        "providers": results,
        "agreement": {
            "mean_recall_at_k": float(np.mean([
                len({hit["id"] for hit in gold} & {hit["id"] for hit in prediction}) / k
                for gold, prediction in zip(expected, actual)
            ])),
            "top1_agreement": float(np.mean([
                gold[0]["id"] == prediction[0]["id"]
                for gold, prediction in zip(expected, actual)
            ])),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=int, default=3000)
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--queries", type=int, default=80)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = compare_vector_stores(items=args.items, dimensions=args.dimensions,
                                   queries=args.queries, k=args.k, seed=args.seed)
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
