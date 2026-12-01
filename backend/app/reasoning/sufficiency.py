from __future__ import annotations

import re
from typing import Any

from .answer_selection import (
    entity_percentage_request,
    focus_tokens,
    matrix_lookup,
    select_entity_percentage_cells,
    select_table_growth,
)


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

_QUANTITATIVE_COMPARISON_MARKERS = (
    "cao hơn",
    "thấp hơn",
    "higher than",
    "lower than",
    "more than",
    "less than",
)

_DIFFERENCE_MARKERS = (
    "chênh lệch",
    "difference",
)

_COMPARISON_SPLIT_PATTERN = re.compile(
    r"\b(?:cao\s+hơn|thấp\s+hơn|higher\s+than|lower\s+than|more\s+than|less\s+than|"
    r"so\s+với|compared\s+with|versus|vs\.?)\b",
    flags=re.IGNORECASE,
)

_COMPARISON_TRAILING_QUESTION_PATTERN = re.compile(
    r"\b(?:bao\s+nhiêu|how\s+much|how\s+many|by\s+how\s+many|"
    r"chênh\s+lệch|difference)\b",
    flags=re.IGNORECASE,
)

_METRIC_ALIAS_GROUPS = (
    ("f1", "f1-score", "f1 score"),
    ("precision",),
    ("recall",),
    ("accuracy", "độ chính xác"),
    ("latency", "độ trễ"),
    ("throughput", "thông lượng"),
    ("doanh thu", "revenue"),
    ("lợi nhuận", "profit"),
)

_COMPARISON_GENERIC_TOKENS = {
    "phương",
    "pháp",
    "method",
    "model",
    "mô",
    "hình",
    "bảng",
    "table",
    "cho",
    "thấy",
}

_METRIC_DESCRIPTOR_TOKENS = {
    "score",
    "metric",
    "value",
    "giá",
    "trị",
    "mức",
    "kết",
    "quả",
}

_OPERAND_NUMBER_PATTERN = re.compile(r"(?<!\w)[-+]?\d[\d.,]*(?:\s*%)?")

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
    query = re.sub(
        r'(?:giai\s+đoạn|period)\s*(?:19|20)\d{2}\s*[-–—]\s*(?:19|20)\d{2}',
        '',
        query,
        flags=re.IGNORECASE,
    )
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


def coordinated_action_clauses(query: str) -> list[str]:
    """Recognize shared-subject action questions without splitting noun lists."""
    if not re.match(r"\s*(?:how\s+(?:do|does|did|can|could|will)|làm\s+sao|như\s+thế\s+nào)", query, re.I):
        return []
    parts = re.split(
        r"\s+(?:and\s+(?=(?:help|enable|allow|prevent|reduce|improve|support|restore|recover|protect|ensure|maintain|increase|provide|avoid|detect|manage|create|save|retrieve)\b)|"
        r"và\s+(?=(?:giúp|hỗ trợ|ngăn|giảm|tăng|bảo vệ|khôi phục|đảm bảo|duy trì|cải thiện|phát hiện|quản lý|lưu|truy xuất)\b))",
        query.strip(), flags=re.I,
    )
    return parts if 1 < len(parts) <= 3 and all(len(focus_tokens(p)) >= 3 for p in parts) else []


def action_clause_supported(clause: str, span: str) -> bool:
    wanted = focus_tokens(clause)
    return len(wanted & focus_tokens(span)) >= max(2, (len(wanted) + 1) // 2)


def direct_year_question(query: str) -> tuple[str, str] | None:
    """Recognize an explicit metric/year lookup, without splitting unit lists."""
    match = re.fullmatch(
        r"\s*(?P<metric>[^,;?]+?)\s+năm\s+(?P<year>(?:19|20)\d{2})\s+"
        r"(?:là\s+)?bao\s+nhiêu\s*[?]?\s*", query, flags=re.I,
    )
    if not match or len(focus_tokens(match['metric'])) < 1:
        return None
    if re.search(r"\b(?:và|hoặc|so với|bao nhiêu)\b|\d", match['metric'], re.I):
        return None
    return match['metric'].strip(), match['year']


def compound_clauses(query: str) -> list[str]:
    lookups = re.split(r"\s*(?:,\s*)?\s+và\s+|;\s*(?:và\s+)?", query.strip(), flags=re.I)
    if 1 < len(lookups) <= 3 and all(direct_year_question(part) for part in lookups):
        return lookups
    clauses = [
        part.strip()
        for part in re.split(
            r",\s*và\s+|;\s*(?:và\s+)?|"
            r"\s+và\s+(?=(?:[\w-]+\s+){1,3}nào\b)|"
            r"\s+and\s+(?=(?:which|what|who|where|how)\b)",
            query,
            flags=re.IGNORECASE,
        )
        if len(part.split()) >= 4
    ]
    return clauses if 1 < len(clauses) <= 3 else coordinated_action_clauses(query)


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


def _interrogative_entity_constraint(clause: str) -> tuple[set[str], set[str]] | None:
    vietnamese = re.search(
        r"\b(?P<anchor>[\w-]+)\s+nào\b",
        clause,
        flags=re.IGNORECASE | re.UNICODE,
    )
    english = re.search(
        r"\b(?:which|what)\s+(?P<anchor>[\w-]+)\b",
        clause,
        flags=re.IGNORECASE | re.UNICODE,
    )
    match = vietnamese or english
    if not match:
        return None

    anchor_tokens = focus_tokens(match.group("anchor"))
    if not anchor_tokens:
        return None

    tail = clause[match.end() :]
    predicate = re.search(
        r"\b(?:là|as)\s+(.+?)(?:[?.!]|$)",
        tail,
        flags=re.IGNORECASE | re.UNICODE,
    )
    if not predicate:
        return None
    relation_tokens = focus_tokens(predicate.group(1))
    if not relation_tokens:
        return None
    return anchor_tokens, relation_tokens


def _requires_quantitative_comparison(query: str) -> bool:
    lowered = query.casefold()
    asks_quantity = any(
        marker in lowered
        for marker in ("bao nhiêu", "how much", "how many", "by how many")
    )
    asks_calculation = bool(
        re.search(r"\b(?:tính|calculate|compute)\b", lowered, flags=re.UNICODE)
    )
    if not (asks_quantity or asks_calculation):
        return False
    has_comparative = any(
        marker in lowered for marker in _QUANTITATIVE_COMPARISON_MARKERS
    )
    has_difference = any(marker in lowered for marker in _DIFFERENCE_MARKERS)
    has_between = bool(
        re.search(r"\b(?:giữa|between)\b", lowered, flags=re.UNICODE)
    )
    has_growth = any(
        marker in lowered for marker in ("tăng", "increase", "increased", "growth", "grew")
    )
    has_growth_comparison = has_growth and bool(_COMPARISON_SPLIT_PATTERN.search(query))
    has_inferred_growth_comparison = (
        has_growth
        and len(_requested_years(query)) == 1
        and any(marker in lowered for marker in ("phần trăm", "percent", "percentage", "%"))
    )
    return (
        has_comparative
        or has_difference
        or has_between
        or has_growth_comparison
        or has_inferred_growth_comparison
    )


def _comparison_side_texts(query: str) -> tuple[str, str] | None:
    split = _COMPARISON_SPLIT_PATTERN.search(query)
    if split:
        left = query[: split.start()].strip(" ,:;?")
        right = query[split.end() :].strip(" ,:;?")
        trailing = _COMPARISON_TRAILING_QUESTION_PATTERN.search(right)
        if trailing:
            right = right[: trailing.start()].strip(" ,:;?")

        ownership = re.search(
            r"\b(?:của|of)\s+([^,;?]+)$",
            left,
            flags=re.IGNORECASE | re.UNICODE,
        )
        if ownership:
            left = ownership.group(1).strip()
        else:
            right_words = re.findall(r"\w+", right, flags=re.UNICODE)
            if right_words:
                scope_word = re.escape(right_words[0])
                occurrences = list(
                    re.finditer(rf"\b{scope_word}\b", left, flags=re.IGNORECASE | re.UNICODE)
                )
                if occurrences:
                    left = left[occurrences[-1].start() :].strip()

        if left and right:
            return left, right

    between = re.search(
        r"\b(?:giữa|between)\s+(.+?)\s+(?:và|and)\s+(.+?)"
        r"(?=\s+(?:là|bao\s+nhiêu|how\s+much|how\s+many)|[?;]|$)",
        query,
        flags=re.IGNORECASE | re.UNICODE,
    )
    if between:
        return between.group(1).strip(), between.group(2).strip()
    return None


def _comparison_tokens(text: str) -> set[str]:
    values = set(focus_tokens(text))
    values.update(
        token.casefold()
        for token in re.findall(r"\b[A-Z]\b", text)
    )
    return values - _COMPARISON_GENERIC_TOKENS


def _comparison_side_tokens(query: str) -> tuple[set[str], set[str]] | None:
    sides = _comparison_side_texts(query)
    if not sides:
        return None
    left = _comparison_tokens(sides[0])
    right = _comparison_tokens(sides[1])
    shared = left & right
    left_unique = left - shared
    right_unique = right - shared
    return left_unique or left, right_unique or right


def _requested_metric_alias_groups(query: str) -> list[tuple[str, ...]]:
    lowered = query.casefold()
    return [
        aliases
        for aliases in _METRIC_ALIAS_GROUPS
        if any(alias in lowered for alias in aliases)
    ]


def _requested_metric_tokens(query: str) -> set[str]:
    if _requested_metric_alias_groups(query):
        return set()

    split = _COMPARISON_SPLIT_PATTERN.search(query)
    if split:
        metric_tokens = _comparison_tokens(query[: split.start()])
        sides = _comparison_side_texts(query)
        if sides:
            metric_tokens -= _comparison_tokens(sides[0])
        return {
            token
            for token in metric_tokens - _METRIC_DESCRIPTOR_TOKENS
            if len(token) > 1
        }

    between = re.search(
        r"\b(?:chênh\s+lệch|difference)\s+(?:về|in\s+)?(.+?)\s+"
        r"(?:giữa|between)\b",
        query,
        flags=re.IGNORECASE | re.UNICODE,
    )
    if between:
        return {
            token
            for token in _comparison_tokens(between.group(1)) - _METRIC_DESCRIPTOR_TOKENS
            if len(token) > 1
        }
    return set()


def _source_matches_requested_metric(source: str, query: str) -> bool:
    groups = _requested_metric_alias_groups(query)
    if groups:
        lowered = source.casefold()
        return all(any(alias in lowered for alias in aliases) for aliases in groups)
    metric_tokens = _requested_metric_tokens(query)
    if not metric_tokens:
        return True
    return metric_tokens <= _comparison_tokens(source)


def _query_operand_unit_markers(query: str) -> tuple[str, ...]:
    lowered = query.casefold()
    if "điểm phần trăm" in lowered or "percentage point" in lowered:
        return ("%", "phần trăm", "percent")
    for markers in (
        ("tỷ", "billion"),
        ("triệu", "million"),
        ("nghìn", "thousand"),
        ("gb",),
        ("mb",),
        ("tb",),
        ("kb",),
        ("ms",),
    ):
        if any(marker in lowered for marker in markers):
            return markers
    return ()


def _numeric_operand_present(text: str, query: str) -> bool:
    lowered = text.casefold()
    unit_markers = _query_operand_unit_markers(query)
    if unit_markers and not any(marker in lowered for marker in unit_markers):
        return False
    for match in _OPERAND_NUMBER_PATTERN.finditer(text):
        raw = match.group(0).strip()
        normalized = raw.rstrip("%").strip().replace(" ", "")
        if re.fullmatch(r"(?:19|20)\d{2}", normalized):
            continue
        prefix = text[max(0, match.start() - 12) : match.start()].casefold()
        if re.search(r"(?:trang|page)\s*$", prefix):
            continue
        return True
    return False


def _side_matches_text(side_tokens: set[str], text: str) -> bool:
    if not side_tokens:
        return False
    overlap = len(side_tokens & _comparison_tokens(text))
    required = 1 if len(side_tokens) <= 3 else 2
    return overlap >= required


def _table_supports_comparison_side(
    query: str,
    side_tokens: set[str],
    item: dict[str, Any],
) -> bool:
    rows = item.get("metadata", {}).get("rows", []) or []
    if len(rows) < 2:
        return False
    header = [str(cell or "").strip() for cell in rows[0]]
    metric_groups = _requested_metric_alias_groups(query)
    metric_tokens = _requested_metric_tokens(query)
    candidate_columns: list[int] = []
    if metric_groups:
        for col, field in enumerate(header[1:], 1):
            lowered = field.casefold()
            if all(any(alias in lowered for alias in aliases) for aliases in metric_groups):
                candidate_columns.append(col)
    elif metric_tokens:
        for col, field in enumerate(header[1:], 1):
            if metric_tokens <= _comparison_tokens(field):
                candidate_columns.append(col)
    else:
        candidate_columns = list(range(1, len(header)))
    if not candidate_columns:
        return False

    for row in rows[1:]:
        if not row or not _side_matches_text(side_tokens, str(row[0] or "")):
            continue
        for col in candidate_columns:
            if col >= len(row):
                continue
            declared_unit = str(item.get("metadata", {}).get("unit", "") or "")
            cell_context = " ".join(
                part
                for part in (str(row[col] or ""), header[col], declared_unit)
                if part
            )
            if _numeric_operand_present(cell_context, query):
                return True
    return False


def _prose_supports_comparison_side(
    query: str,
    side_tokens: set[str],
    item: dict[str, Any],
) -> bool:
    source = " ".join(
        part
        for part in (
            str(item.get("content", "") or ""),
            str(item.get("caption", "") or ""),
            " ".join(str(part) for part in item.get("context_path", []) or []),
        )
        if part
    )
    if not source:
        return False
    clauses = re.split(
        r"[;|\n]+|(?<=[.!?])\s+|,\s+|\b(?:trong\s+khi|while|whereas|cao\s+hơn|thấp\s+hơn|"
        r"higher\s+than|lower\s+than|so\s+với|compared\s+with|versus|vs\.?|và|and)\b",
        source,
        flags=re.IGNORECASE,
    )
    return any(
        _source_matches_requested_metric(clause, query)
        and _side_matches_text(side_tokens, clause)
        and _numeric_operand_present(clause, query)
        for clause in clauses
    )


def _table_has_year_column_operands(query: str, evidence: list[dict[str, Any]]) -> bool:
    years = _requested_years(query)
    if len(years) != 2:
        return False
    for item in evidence:
        if item.get("type") != "table":
            continue
        rows = item.get("metadata", {}).get("rows", []) or []
        if len(rows) < 2:
            continue
        header = [str(cell or "").strip() for cell in rows[0]]
        if not set(years) <= set(header) or any(header.count(year) != 1 for year in years):
            continue
        columns = [header.index(year) for year in years]
        for row in rows[1:]:
            if not row or len(row) <= max(columns):
                continue
            label = str(row[0] or "")
            if not _source_matches_requested_metric(label, query):
                continue
            declared_unit = str(item.get("metadata", {}).get("unit", "") or "")
            if all(
                _numeric_operand_present(
                    " ".join(part for part in (str(row[col] or ""), header[col], declared_unit) if part),
                    query,
                )
                for col in columns
            ):
                return True
    return False


def _has_two_comparison_operands(query: str, evidence: list[dict[str, Any]]) -> bool:
    growth_queries = [query, *compound_clauses(query)]
    if any(select_table_growth(candidate, evidence) is not None for candidate in growth_queries):
        return True
    if _table_has_year_column_operands(query, evidence):
        return True
    side_tokens = _comparison_side_tokens(query)
    if not side_tokens:
        return False
    supported = [False, False]
    for index, tokens_for_side in enumerate(side_tokens):
        for item in evidence:
            rows = item.get("metadata", {}).get("rows", []) or []
            if rows and item.get("type") == "table":
                if _table_supports_comparison_side(query, tokens_for_side, item):
                    supported[index] = True
                    break
                continue
            if _prose_supports_comparison_side(query, tokens_for_side, item):
                supported[index] = True
                break
    return all(supported)


def _clause_has_support(clause: str, sources: list[str]) -> bool:
    wanted = focus_tokens(clause)
    if not wanted:
        return True
    required_overlap = max(1, min(3, (len(wanted) + 5) // 6))
    requires_performance = _clause_requires_performance_signal(clause)
    entity_constraint = _interrogative_entity_constraint(clause)
    for source in sources:
        source_tokens = focus_tokens(source)
        if len(wanted & source_tokens) < required_overlap:
            continue
        if requires_performance and not _source_has_performance_signal(source):
            continue
        if entity_constraint:
            anchor_tokens, relation_tokens = entity_constraint
            if not anchor_tokens <= source_tokens:
                continue
            if relation_tokens:
                relation_overlap = len(relation_tokens & source_tokens)
                required_relation_overlap = (
                    len(relation_tokens)
                    if len(relation_tokens) <= 4
                    else max(2, (len(relation_tokens) + 1) // 2)
                )
                if relation_overlap < required_relation_overlap:
                    continue
        return True
    return False


def assess_evidence_sufficiency(query: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    sources = [_evidence_text(item) for item in evidence]
    clauses = compound_clauses(query)
    action_clauses = coordinated_action_clauses(query)
    requested_years = _requested_years(query)
    year_topic_phrases = _requested_year_topic_phrases(query)
    requested_units = _requested_direct_units(query)
    measurement_markers = _requested_measurement_markers(query, requested_units)
    comparison_required = _requires_quantitative_comparison(query)
    comparison_sides = _comparison_side_texts(query) if comparison_required else None
    missing: list[str] = []

    if entity_percentage_request(query) and select_entity_percentage_cells(query, evidence) is None:
        missing.append("đúng pháp nhân và cả hai tỷ lệ trong cùng hàng bảng")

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

    for index, clause in enumerate(clauses, 1):
        if action_clauses and clauses == action_clauses:
            supported = any(action_clause_supported(clause, span) for source in sources
                            for span in re.split(r"(?<=[.!?])\s+", source))
        else:
            supported = _clause_has_support(clause, sources)
        if not supported:
            missing.append(f"vế {index}")

    if comparison_required and not _has_two_comparison_operands(query, evidence):
        missing.append("hai toán hạng so sánh định lượng")

    matrix_requested, matrix_answer = matrix_lookup(query, evidence)
    if matrix_requested:
        if matrix_answer:
            # Exact entity/field intersections establish support even when the
            # surrounding prose uses synonyms or a date scopes the table.
            missing = []
        else:
            missing.append("các ô bảng đúng hàng và cột")

    return {
        "sufficient": not missing,
        "missing": missing,
        "compound_clauses": clauses,
        "requested_years": requested_years,
        "year_topic_phrases": year_topic_phrases,
        "requested_units": requested_units,
        "measurement_markers": measurement_markers,
        "comparison_required": comparison_required,
        "comparison_sides": list(comparison_sides) if comparison_sides else [],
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
