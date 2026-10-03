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
        found = set(seeds)
        frontier = set(seeds)
        for _ in range(max(hops, 0)):
            nxt = set()
            for edge in self.edges:
                if edge.source in frontier and edge.target not in found:
                    found.add(edge.target)
                    nxt.add(edge.target)
            frontier = nxt
        return list(found)

    def rerank(self, ids: list[str]) -> list[str]:
        scores = {item: 0.0 for item in ids}
        for edge in self.edges:
            if edge.target in scores and edge.source in scores:
                scores[edge.target] += edge.weight
        return sorted(ids, key=lambda x: scores[x], reverse=True)
