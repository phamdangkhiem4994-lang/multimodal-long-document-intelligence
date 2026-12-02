"""Resolve independent report facts and cite the exact supporting passages."""

from decimal import Decimal
import re

from .sufficiency import compound_clauses

_CAPITAL = "A-ZĐÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
_WORD = rf"[{_CAPITAL}][^\W\d_]*(?:-[^\W\d_]+)*"
_NAME = rf"{_WORD}(?:\s+{_WORD}){{0,3}}"
_QUANTITY = re.compile(
    r"\b(?:(gần|khoảng|hơn|trên)\s+)?"
    r"(\d{1,3}(?:\.\d{3})+|\d+(?:,\d+)?)\s*(nghìn|ngàn|triệu)?\s*(?:xe(?!\s+máy\b)|ô\s+tô)\b",
    re.I,
)
_FACTORY = re.compile(
    rf"(?i:\bnhà máy\s+lắp r[áắ]p\s+(?:tại|ở)\s+)"
    rf"({_NAME}(?:(?:\s*,\s*|\s+và\s+){_NAME})*)"
)
_START = re.compile(r"\bbắt đầu\s+(?:đi vào\s+)?sản xuất\b", re.I)
_YEARS = re.compile(r"\b(?:19|20)\d{2}\b")
_CO2 = re.compile(r"\bCO[2₂]\b", re.I)


def _sales_scope(clause):
    series = re.search(r"\bbao nhiêu\s+(?:chiếc\s+)?(ô tô điện|xe máy điện)\b", clause, re.I)
    company = (re.search(rf"\b({_NAME})\s+(?i:(?:đã\s+)?bán)\b", clause)
               or re.search(rf"(?i:\bdoanh số\s+(?:ô tô điện|xe máy điện)\s+)({_NAME})\s+(?i:với)\b", clause))
    return (company[1], series[1].casefold()) if company and series else None


def _prove_emissions(passage, clause, year):
    if not (_CO2.search(passage) and re.search(r"\b(?:giảm|tránh)\b", passage, re.I)
            and re.search(r"quá trình (?:sử dụng|tham gia giao thông)", passage, re.I)
            and not re.search(r"\b(?:không|chưa)\s+(?:giảm|tránh|tính)", passage, re.I)):
        return None
    value = re.search(r"\b(?:có thể đạt đến|ước tính|khoảng|gần)\s+(\d+(?:,\d+)?)\s+triệu\s+tấn\b", passage, re.I)
    return f"Báo cáo ước tính tránh khoảng {value[1]} triệu tấn CO₂ trong quá trình sử dụng." if value else None


def _delivery_scope(clause):
    company = re.search(rf"\b({_NAME})\s+(?i:(?:đã\s+)?(?:bàn\s+)?giao)\b", clause)
    market = re.search(rf"(?i:\b(?:tại|ở)\s+)({_NAME})", clause)
    if company and market and re.search(r"\bbao nhiêu\s+(?:xe\s+)?ô\s+tô\b", clause, re.I):
        return company[1], market[1]
    return None


def _prove_delivery(passage, clause, year):
    company, market = _delivery_scope(clause)
    for match in _QUANTITY.finditer(passage):
        before, after = passage[:match.start()], passage[match.end():]
        if not (re.search(r"\b(?:bàn\s+)?giao\s*$", before, re.I)
                or re.match(r"(?:\s+ô tô)?\s+(?:được\s+)?(?:bàn\s+)?giao\b", after, re.I)):
            continue
        if (not all(re.search(r"\b" + re.escape(name) + r"\b", passage, re.I) for name in (company, market))
                or re.search(r"\b(?:dự kiến|mục tiêu|sẽ)\b|\b(?:chưa|không)\s+(?:bàn\s+)?giao\b", passage, re.I)
                or not re.search(r"\bô\s+tô\b", passage, re.I)):
            continue
        qualifier, raw, scale = match.groups()
        scale = (scale or "").casefold()
        number = Decimal(raw.replace(".", "").replace(",", ".")) * {"nghìn": 1000, "ngàn": 1000, "triệu": 1000000}.get(scale, 1)
        if number != number.to_integral_value():
            continue
        count = f"{int(number):,}".replace(",", ".")
        count = f"{qualifier.casefold()} {count}" if qualifier else count
        return f"{company} giao {count} ô tô tại {market} năm {year}."
    return None


def _prove_locations(passage, clause, year):
    match = _FACTORY.search(passage)
    if not match:
        return None
    tail = passage[match.end():]
    start = _START.search(tail)
    if (not start or re.search(r"\b(?:không|chưa|hoãn)\b", tail[:start.end()], re.I)
            or not re.search(r"\b(?:sẽ|dự kiến|theo kế hoạch)\b", passage[:match.end() + start.start()], re.I)):
        return None
    names = re.split(r"\s*,\s*|\s+và\s+", match[1])
    if re.search(r"\b(?:hai|2)\s+(?:quốc gia|nước)\b", clause, re.I) and len(names) != 2:
        return None
    locations = ", ".join(names[:-1]) + " và " + names[-1] if len(names) > 1 else names[0]
    return f"Theo kế hoạch năm {year}, các nhà máy lắp ráp tại {locations} sẽ bắt đầu sản xuất."


def resolve_multi_source(question, retriever, document_id):
    """Resolve supported combinations of independently verifiable report facts."""
    contexts = getattr(retriever, "fact_contexts", None)
    clauses = compound_clauses(question)
    if not clauses and _CO2.search(question):
        clauses = re.split(r"\s*,?\s+và\s+(?=(?:báo cáo\s+ước tính\s+)?lượng\s+CO[2₂]\b)", question, flags=re.I)
    if not callable(contexts) or not document_id or len(clauses) != 2:
        return None
    chart_values = getattr(retriever, "labeled_chart_values", None)
    sales_scope = _sales_scope(clauses[0])
    chart_years = set(_YEARS.findall(clauses[0])) if sales_scope else set()
    resolvers = []
    for clause in clauses:
        years = set(_YEARS.findall(clause))
        if not years and _CO2.search(clause):
            years = chart_years
        if len(years) != 1:
            return None
        year = next(iter(years))
        if _delivery_scope(clause):
            resolvers.append((_QUANTITY, _prove_delivery, year))
        elif (re.search(r"\b(?:quốc gia|nước)\s+nào\b", clause, re.I)
              and "nhà máy" in clause.casefold() and _START.search(clause)):
            resolvers.append((_FACTORY, _prove_locations, year))
        elif clause == clauses[0] and sales_scope and callable(chart_values):
            resolvers.append((None, None, year))
        elif _CO2.search(clause) and "bao nhiêu" in clause.casefold() and "phát thải" in clause.casefold():
            resolvers.append((_CO2, _prove_emissions, year))
        else:
            return None
    if {prove for _, prove, _ in resolvers} not in ({_prove_delivery, _prove_locations}, {None, _prove_emissions}):
        return None

    requirements, claims, evidence = [], [], {}
    paragraphs = []
    for ordinal, (clause, (anchor, prove, year)) in enumerate(zip(clauses, resolvers), 1):
        matches = {}
        scoped_pages = retriever.requested_pages(clause)
        if prove is None:
            company, series = sales_scope
            for chart in chart_values(document_id, company, series, year, scoped_pages):
                amount = chart["metadata"]["chart_label_proof"]["value"]
                value = f"{int(amount.replace('.', '')):,}".replace(",", ".")
                matches.setdefault(f"{company} bán {value} {series} trong năm {year}.", [chart])
        for items in contexts(anchor, document_id, scoped_pages) if prove is not None else ():
            excerpt = " ".join(" ".join(item["content"].split()) for item in items)
            for passage in re.split(r"(?<=[.!?])\s+", excerpt):
                if set(_YEARS.findall(passage)) != {year}:
                    continue
                answer = prove(passage, clause, year)
                if answer and (answer not in matches or len(items) < len(matches[answer])):
                    matches[answer] = items
        supported = len(matches) == 1
        requirement_id = f"r{ordinal}"
        status = "supported" if supported else "unsupported"
        requirements.append({"requirement_id": requirement_id, "question_text": clause, "kind": "extractive",
                             "requested_years": [year], "document_scope": document_id, "status": status})
        claim = {"claim_id": f"s{ordinal}", "requirement_id": requirement_id, "text": "", "status": status,
                 "evidence_ids": [], "source_refs": [], "calculation_ids": []}
        if supported:
            answer, items = next(iter(matches.items()))
            paragraphs.append(answer)
            evidence.update((item["evidence_id"], item) for item in items)
            boxes = [item["bbox"] for item in items if item.get("bbox")]
            box = {key: bound(value[key] for value in boxes) for key, bound in
                   (("x0", min), ("y0", min), ("x1", max), ("y1", max))} if boxes else None
            claim.update(text=answer, evidence_ids=[item["evidence_id"] for item in items],
                         source_refs=[{"evidence_id": items[0]["evidence_id"], "document_id": document_id,
                                       "page": items[0]["page"], "bbox": box,
                                       "raw_value": items[0].get("metadata", {}).get("chart_label_proof", {}).get("value")}])
        else:
            claim["reason"] = "Có bằng chứng mâu thuẫn." if matches else "Chưa tìm thấy đoạn xác nhận đúng yêu cầu."
        claims.append(claim)

    missing = [f"vế {ordinal}" for ordinal, claim in enumerate(claims, 1) if claim["status"] != "supported"]
    status = "supported" if not missing else "partial" if paragraphs else "unsupported"
    if missing:
        paragraphs.append(f"Tài liệu chưa đủ bằng chứng cho {' và '.join(missing)}.")
    return {
        "answer": "\n\n".join(paragraphs), "grounding_status": "grounded" if evidence else "unsupported",
        "reasoning_type": "multi-source", "pages": sorted({item["page"] for item in evidence.values()}),
        "evidence": list(evidence.values()),
        "claims": [],
        "metadata": {
            "query": question, "generator": "multi-source", "answer_evidence_ids": list(evidence), "selected_cells": [],
            "retrieval": {"subqueries": clauses},
            "evidence_sufficiency": {"sufficient": not missing, "missing": missing},
            "synthesis": {"version": 1, "status": status, "requirements": requirements, "claims": claims,
                          "facts": [], "calculations": []},
        },
    }
