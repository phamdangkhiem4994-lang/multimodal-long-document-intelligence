from __future__ import annotations

import re
from typing import Any

from .answer_selection import focus_tokens


_REPORT_YEAR_PATTERNS = (
    r"\bbáo\s+cáo\s+thường\s+niên\s+((?:19|20)\d{2})\b",
    r"\bannual\s+report\s+((?:19|20)\d{2})\b",
)

_DIRECT_UNITS = {
    "GB": r"\bgb\b",
    "MB": r"\bmb\b",
    "KB": r"\bkb\b",
    "TB": r"\btb\b",
    "ms": r"\bms\b",
}

_YEAR_TOPIC_STOPWORDS = {
    "ở", "trang", "page", "trong", "của", "là", "và", "với", "các", "một",
    "những", "cho", "từ", "theo", "về", "có", "hay", "không", "năm", "bao",
    "nhiêu", "nào", "gì", "đó", "khi", "được", "như", "thì", "the", "a", "an",
    "is", "are", "was", "what", "which", "who", "where", "how", "in", "on",
    "of", "and", "for", "to", "does", "do", "include",
    "báo", "cáo", "thường", "niên", "annual", "report", "công", "bố",
    "published", "publish", "thực", "hiện", "đã", "kiểm", "toán",
}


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
            str(metadata.get("unit", "") or ""),
            row_text,
        )
        if part
    )


def _requested_years(query: str) -> list[str]:
    ignored: set[str] = set()
    for pattern in _REPORT_YEAR_PATTERNS:
        ignored.update(re.findall(pattern, query, flags=re.IGNORECASE))
    return list(
        dict.fromkeys(
            year
            for year in re.findall(r"\b(?:19|20)\d{2}\b", query)
            if year not in ignored
        )
    )


def _requested_direct_units(query: str) -> list[str]:
    lowered = query.casefold()
    if not any(
        phrase in lowered
        for phrase in ("bao nhiêu", "how much", "how many", "mức ", "amount")
    ):
        return []
    return [
        label
        for label, pattern in _DIRECT_UNITS.items()
        if re.search(pattern, lowered, flags=re.IGNORECASE)
    ]


def _requested_year_topic_phrases(query: str) -> list[str]:
    tokens = [
        token
        for token in re.findall(r"\w+", query.casefold(), flags=re.UNICODE)
        if (
            len(token) > 1
            and token not in _YEAR_TOPIC_STOPWORDS
            and not token.isdigit()
            and not re.fullmatch(r"(?:19|20)\d{2}", token)
        )
    ]
    if len(tokens) >= 2:
        return list(dict.fromkeys(
            f"{tokens[index]} {tokens[index + 1]}"
            for index in range(len(tokens) - 1)
        ))
    return tokens


def _matches_year_topic(source: str, topic_phrases: list[str]) -> bool:
    if not topic_phrases:
        return True
    normalized_source = " ".join(
        re.findall(r"\w+", source.casefold(), flags=re.UNICODE)
    )
    source_tokens = set(normalized_source.split())
    return any(
        phrase in normalized_source if " " in phrase else phrase in source_tokens
        for phrase in topic_phrases
    )


def _requested_measurement_markers(query: str, units: list[str]) -> list[str]:
    if not units:
        return []
    marker = re.search(r"\bmức\s+([\w-]+)", query, flags=re.IGNORECASE | re.UNICODE)
    if marker:
        value = marker.group(1).casefold()
        if value not in {"cao", "thấp", "tối", "đa", "minimum", "maximum"}:
            return [value]

    unit_tokens = {unit.casefold() for unit in units}
    acronyms = [
        token.casefold()
        for token in re.findall(r"\b[A-Z][A-Z0-9-]{2,}\b", query)
        if token.casefold() not in unit_tokens
    ]
    return acronyms[:1]


def _has_numeric_value(source: str, excluded_years: set[str]) -> bool:
    for token in re.findall(r"(?<!\w)[-+]?\d[\d.,]*(?:%|\b)", source):
        normalized = token.strip().rstrip("%")
        if re.fullmatch(r"(?:19|20)\d{2}", normalized):
            continue
        if normalized not in excluded_years:
            return True
    return False


def _compound_clauses(query: str) -> list[str]:
    clauses = [
        part.strip()
        for part in re.split(r",\s*và\s+|;\s*(?:và\s+)?", query, flags=re.IGNORECASE)
        if len(part.split()) >= 4
    ]
    return clauses if 1 < len(clauses) <= 3 else []


def _clause_requires_performance_signal(clause: str) -> bool:
    lowered = clause.casefold()
    metric_markers = (
        "hiệu năng",
        "performance",
        "f1",
        "precision",
        "recall",
        "accuracy",
        "độ chính xác",
        "latency",
        "độ trễ",
        "throughput",
        "tốc độ",
    )
    if any(marker in lowered for marker in metric_markers):
        return True
    asks_for_change = any(marker in lowered for marker in ("thay đổi", "tăng", "giảm", "cao hơn", "thấp hơn"))
    result_topic = any(marker in lowered for marker in ("kết quả", "hiệu quả", "điểm", "score"))
    return asks_for_change and result_topic


def _source_has_performance_signal(source: str) -> bool:
    lowered = source.casefold()
    metric_markers = (
        "hiệu năng",
        "performance",
        "f1",
        "precision",
        "recall",
        "accuracy",
        "độ chính xác",
        "latency",
        "độ trễ",
        "throughput",
        "tốc độ",
    )
    return any(marker in lowered for marker in metric_markers) or bool(re.search(r"\d[\d.,]*\s*%", source))


def _clause_has_support(clause: str, sources: list[str]) -> bool:
    wanted = focus_tokens(clause)
    if not wanted:
        return True
    required_overlap = max(1, min(3, (len(wanted) + 5) // 6))
    requires_performance = _clause_requires_performance_signal(clause)
    for source in sources:
        if len(wanted & focus_tokens(source)) < required_overlap:
            continue
        if requires_performance and not _source_has_performance_signal(source):
            continue
        return True
    return False


def assess_evidence_sufficiency(query: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    sources = [_evidence_text(item) for item in evidence]
    compound_clauses = _compound_clauses(query)
    requested_years = _requested_years(query)
    year_topic_phrases = _requested_year_topic_phrases(query)
    requested_units = _requested_direct_units(query)
    measurement_markers = _requested_measurement_markers(query, requested_units)
    missing: list[str] = []

    for year in requested_years:
        if not any(
            year in source
            and _has_numeric_value(source, set(requested_years))
            and _matches_year_topic(source, year_topic_phrases)
            for source in sources
        ):
            missing.append(f"năm {year}")

    for unit in requested_units:
        pattern = _DIRECT_UNITS[unit]
        if not any(
            re.search(pattern, source, flags=re.IGNORECASE)
            and _has_numeric_value(source, set(requested_years))
            and all(marker in source.casefold() for marker in measurement_markers)
            for source in sources
        ):
            if measurement_markers:
                missing.append(f"chỉ tiêu {measurement_markers[0].upper()} với đơn vị {unit}")
            else:
                missing.append(f"đơn vị {unit}")

    for index, clause in enumerate(compound_clauses, 1):
        if not _clause_has_support(clause, sources):
            missing.append(f"vế {index}")

    return {
        "sufficient": not missing,
        "missing": missing,
        "compound_clauses": compound_clauses,
        "requested_years": requested_years,
        "year_topic_phrases": year_topic_phrases,
        "requested_units": requested_units,
        "measurement_markers": measurement_markers,
    }


def unsupported_answer(query: str, assessment: dict[str, Any]) -> dict[str, Any]:
    missing = list(assessment.get("missing", []) or [])
    detail = ", ".join(missing) if missing else "thông tin được hỏi"
    return {
        "answer": f"Tài liệu chưa cung cấp đủ bằng chứng cho {detail}.",
        "grounding_status": "unsupported",
        "pages": [],
        "evidence": [],
        "metadata": {
            "query": query,
            "generator": "evidence-sufficiency",
            "answer_evidence_ids": [],
            "selected_cells": [],
            "evidence_sufficiency": assessment,
        },
    }
