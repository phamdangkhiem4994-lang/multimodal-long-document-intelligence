from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant_ids) / len(relevant_ids)


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: set[str]) -> float:
    for rank, item_id in enumerate(ranked_ids, start=1):
        if item_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    gains = [1.0 if item_id in relevant_ids else 0.0 for item_id in ranked_ids[:k]]
    dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    return dcg / idcg if idcg else 0.0


def localization_accuracy(predicted: Iterable[int | str], relevant: set[int | str]) -> float:
    predicted_set = set(predicted)
    if not relevant:
        return 1.0 if not predicted_set else 0.0
    return 1.0 if predicted_set & relevant else 0.0


def exact_match(prediction: str, reference: str) -> float:
    return float(_normalize(prediction) == _normalize(reference))


def token_f1(prediction: str, reference: str) -> float:
    pred = _normalize(prediction).split()
    ref = _normalize(reference).split()
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def _numbers(text: str) -> list[float]:
    normalized = text.replace(",", "")
    return [float(value) for value in re.findall(r"[-+]?\d+(?:\.\d+)?", normalized)]


def numerical_accuracy(
    prediction: str,
    reference: str,
    *,
    relative_tolerance: float = 1e-3,
    absolute_tolerance: float = 1e-6,
) -> float:
    pred = _numbers(prediction)
    ref = _numbers(reference)
    if not ref:
        return exact_match(prediction, reference)
    if len(pred) < len(ref):
        return 0.0
    for expected in ref:
        if not any(
            math.isclose(value, expected, rel_tol=relative_tolerance, abs_tol=absolute_tolerance)
            for value in pred
        ):
            return 0.0
    return 1.0


def semantic_answer_score(prediction: str, reference: str) -> float:
    return token_f1(prediction, reference)


def citation_scores(predicted_ids: Iterable[str], relevant_ids: set[str]) -> tuple[float, float]:
    predicted = set(predicted_ids)
    precision = (
        1.0 if not relevant_ids else 0.0
        if not predicted
        else len(predicted & relevant_ids) / len(predicted)
    )
    recall = 1.0 if not relevant_ids else len(predicted & relevant_ids) / len(relevant_ids)
    return precision, recall


def claim_support_rate(statuses: Iterable[str]) -> float:
    values = list(statuses)
    if not values:
        return 0.0
    return sum(status in {"supported", "partially_supported"} for status in values) / len(values)


def page_evidence_accuracy(predicted_pages: Iterable[int], relevant_pages: set[int]) -> float:
    return localization_accuracy(predicted_pages, relevant_pages)
