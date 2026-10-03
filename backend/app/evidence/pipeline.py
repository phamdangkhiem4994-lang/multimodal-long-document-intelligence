from __future__ import annotations

from .graph import EvidenceEdge, EvidenceGraph, EvidenceNode


def build_evidence_graph(items: list[dict]) -> EvidenceGraph:
    graph = EvidenceGraph()
    for item in items:
        graph.add_node(EvidenceNode(item["evidence_id"], item.get("type", "text"), item.get("content", ""), item))
    for item in items:
        source = item["evidence_id"]
        for target in item.get("related_evidence_ids", []):
            graph.add_edge(EvidenceEdge(source, target, "related", 1.0))
    return graph


def expand_and_rank_evidence(items: list[dict], seed_ids: list[str], hops: int = 1) -> list[dict]:
    graph = build_evidence_graph(items)
    order = graph.rerank(graph.expand(seed_ids, hops), seed_ids=seed_ids)
    lookup = {item["evidence_id"]: item for item in items}
    return [lookup[item] for item in order if item in lookup]
