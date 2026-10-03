from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable


def _normalize_id(value: str | None) -> str:
    if not value:
        return ""
    value = value.strip()
    for prefix in ("evidence:", "evidence_", "ev:"):
        if value.startswith(prefix):
            return value[len(prefix) :]
    return value


@dataclass(frozen=True)
class EvidenceRelation:
    source: str
    target: str
    weight: float = 1.0


class EvidenceGraph:
    """Small graph layer used to expand and rank retrieved evidence.

    The graph only changes ordering metadata. Evidence payloads remain untouched.
    """

    def __init__(self, relations: Iterable[EvidenceRelation] = ()):
        self._edges: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for relation in relations:
            self.add_relation(relation.source, relation.target, relation.weight)

    def add_relation(self, source: str, target: str, weight: float = 1.0) -> None:
        source_id = _normalize_id(source)
        target_id = _normalize_id(target)
        if source_id and target_id:
            self._edges[source_id].append((target_id, float(weight)))

    def rank(self, evidence: list[dict], max_depth: int = 1) -> list[dict]:
        if not evidence:
            return []

        scores = {_normalize_id(item.get("evidence_id")): item.get("score", 0.0) or 0.0 for item in evidence}
        graph_bonus = defaultdict(float)
        frontier = set(scores)
        for _ in range(max_depth):
            next_frontier = set()
            for node in frontier:
                for target, weight in self._edges.get(node, []):
                    graph_bonus[target] = max(graph_bonus[target], weight)
                    next_frontier.add(target)
            frontier = next_frontier

        def key(item: dict) -> float:
            return float(scores.get(_normalize_id(item.get("evidence_id")), 0.0)) + graph_bonus.get(
                _normalize_id(item.get("evidence_id")), 0.0
            )

        return sorted(evidence, key=key, reverse=True)
