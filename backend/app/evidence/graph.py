from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EvidenceNode:
    evidence_id: str
    kind: str
    content: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class EvidenceEdge:
    source: str
    target: str
    relation: str
    weight: float = 1.0


class EvidenceGraph:
    def __init__(self):
        self.nodes: dict[str, EvidenceNode] = {}
        self.edges: list[EvidenceEdge] = []

    def add_node(self, node: EvidenceNode):
        self.nodes[node.evidence_id] = node

    def add_edge(self, edge: EvidenceEdge):
        if edge.source in self.nodes and edge.target in self.nodes:
            self.edges.append(edge)

    def expand(self, seeds: list[str], hops: int = 1) -> list[str]:
        ordered = []
        found = set()
        for seed in seeds:
            if seed in self.nodes and seed not in found:
                found.add(seed)
                ordered.append(seed)

        frontier = list(ordered)
        for _ in range(max(hops, 0)):
            nxt = []
            frontier_set = set(frontier)
            for edge in self.edges:
                if edge.source in frontier_set and edge.target not in found:
                    found.add(edge.target)
                    ordered.append(edge.target)
                    nxt.append(edge.target)
            frontier = nxt
        return ordered

    def rerank(self, ids: list[str], seed_ids: list[str] | None = None) -> list[str]:
        seed_rank = {item: rank for rank, item in enumerate(seed_ids or [])}
        relation_scores = {item: 0.0 for item in ids}
        for edge in self.edges:
            if edge.target in relation_scores and edge.source in relation_scores:
                relation_scores[edge.target] = max(
                    relation_scores[edge.target], float(edge.weight)
                )

        original_rank = {item: rank for rank, item in enumerate(ids)}

        def rank_key(evidence_id: str) -> tuple[float, float, float, int]:
            if evidence_id in seed_rank:
                # Retrieval already did the expensive relevance ranking. Graph expansion
                # may append context, but must not move that context ahead of a direct hit.
                return (2.0, -float(seed_rank[evidence_id]), 0.0, -original_rank[evidence_id])

            node = self.nodes.get(evidence_id)
            retrieval_score = 0.0
            if node is not None:
                retrieval_score = float(node.metadata.get("score", 0.0) or 0.0)
            return (
                1.0,
                retrieval_score,
                relation_scores.get(evidence_id, 0.0),
                -original_rank[evidence_id],
            )

        return sorted(ids, key=rank_key, reverse=True)
