from __future__ import annotations

import re
from typing import Any


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "by", "for",
    "from", "in", "is", "of", "on", "or", "that", "the", "this", "to",
    "was", "were", "with", "và", "là", "của", "ở", "trong", "cho", "với",
    "do", "được", "đã", "có", "một", "những", "các", "sau", "khi",
}

_CLAUSE_BOUNDARIES = {"and", "but", "however", "yet", "và", "nhưng"}
_NEGATION_SEQUENCES = (
    ("không", "phải"),
    ("không", "còn"),
    ("no", "longer"),
    ("không",),
    ("not",),
    ("never",),
)
_NEGATION_FILLERS = {"phải", "còn", "be", "being", "been", "a", "an", "the"}


def _evidence_text(item: dict[str, Any]) -> str:
    metadata = item.get("metadata", {}) or {}
    rows = metadata.get("rows", []) or []
    row_text = " ".join(
        str(cell)
        for row in rows
        for cell in row
        if cell is not None
    )
    return " ".join(
        part
        for part in (
            str(item.get("content", "") or ""),
            str(item.get("caption", "") or ""),
            " ".join(str(part) for part in item.get("context_path", []) or []),
            row_text,
        )
        if part
    )


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"\w+", text.casefold(), flags=re.UNICODE)
        if len(token) > 1 and not token.isdigit() and token not in _STOPWORDS
    }


def _term_sequence(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"\w+", text.casefold(), flags=re.UNICODE)
        if len(token) > 1 and not token.isdigit() and token not in _STOPWORDS
    ]


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return set(zip(tokens, tokens[1:]))


def _claim_phrases(tokens: list[str]) -> set[tuple[str, ...]]:
    return {(token,) for token in tokens} | set(_bigrams(tokens))


def _negated_phrases(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+|[.;,:!?]", text.casefold(), flags=re.UNICODE)
    negated: set[tuple[str, ...]] = set()

    for index in range(len(words)):
        matched_length = 0
        for sequence in _NEGATION_SEQUENCES:
            if tuple(words[index:index + len(sequence)]) == sequence:
                matched_length = len(sequence)
                break
        if not matched_length:
            continue

        scope: list[str] = []
        for token in words[index + matched_length:index + matched_length + 10]:
            if token in _CLAUSE_BOUNDARIES or token in ".;,:!?":
                break
            if (
                len(token) > 1
                and not token.isdigit()
                and token not in _STOPWORDS
                and token not in _NEGATION_FILLERS
            ):
                scope.append(token)

        if scope:
            negated.add((scope[0],))
        negated.update(_bigrams(scope[:5]))

    return negated


def _has_polarity_conflict(claim_text: str, source: str) -> bool:
    shared_phrases = _claim_phrases(_term_sequence(claim_text)) & _claim_phrases(
        _term_sequence(source)
    )
    if not shared_phrases:
        return False

    claim_negated = _negated_phrases(claim_text)
    source_negated = _negated_phrases(source)
    return any(
        (phrase in claim_negated) != (phrase in source_negated)
        for phrase in shared_phrases
    )


def _numbers(text: str) -> set[str]:
    return {
        token.replace(",", ".")
        for token in re.findall(r"(?<!\w)\d+(?:[.,]\d+)?", text)
    }


def _content_supports(claim_text: str, item: dict[str, Any]) -> bool:
    source = _evidence_text(item)
    if not source.strip():
        return False

    if _has_polarity_conflict(claim_text, source):
        return False

    claim_numbers = _numbers(claim_text)
    if claim_numbers and not claim_numbers.issubset(_numbers(source)):
        return False

    claim_tokens = _tokens(claim_text)
    if not claim_tokens:
        return bool(claim_numbers)

    source_tokens = _tokens(source)
    coverage = len(claim_tokens & source_tokens) / len(claim_tokens)
    threshold = 1.0 if len(claim_tokens) <= 2 else 0.5
    return coverage >= threshold


class ClaimVerifier:
    def verify(self, claims: list[dict], evidence: list[dict] | set[str]) -> list[dict]:
        legacy_ids = evidence if isinstance(evidence, set) else None
        evidence_by_id = (
            {}
            if legacy_ids is not None
            else {item["evidence_id"]: item for item in evidence}
        )
        results = []
        for claim in claims:
            requested_ids = list(claim.get("evidence_ids", []) or [])
            if legacy_ids is not None:
                linked = [evidence_id for evidence_id in requested_ids if evidence_id in legacy_ids]
            else:
                existing = [
                    evidence_id for evidence_id in requested_ids if evidence_id in evidence_by_id
                ]
                claim_text = str(claim.get("text", "") or "").strip()
                linked = (
                    existing
                    if not claim_text
                    else [
                        evidence_id
                        for evidence_id in existing
                        if _content_supports(claim_text, evidence_by_id[evidence_id])
                    ]
                )
            results.append({
                "claim_id": claim.get("claim_id"),
                "status": "supported" if linked else "unsupported",
                "evidence_ids": linked,
            })
        return results
