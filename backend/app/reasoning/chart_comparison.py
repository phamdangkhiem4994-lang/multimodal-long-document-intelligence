"""Answer chart comparisons only from verified labels on the requested series."""

import re
from decimal import Decimal, ROUND_HALF_UP

from .answer_selection import _normalized_label, explicit_comparison_baseline, requested_years
from .sufficiency import unsupported_answer
from .workspace_financial_rows import recover_report_revenue_total

_RATIO = re.compile(r"\b(?:bao nhiêu|mấy)\s+lần\b")
_CHANGE = re.compile(r"\b(?:tăng|giảm|thay đổi|chênh lệch)\b")
_VEHICLE_DIFFERENCE = re.compile(r"\b(?:nhiều hơn|ít hơn|cao hơn|thấp hơn|chênh lệch|tăng|giảm)\b")
_VEHICLE_YEAR_BASELINE = re.compile(r"\b(?:nhiều|ít|cao|thấp) hơn\s+(?:năm\s+)?((?:19|20)\d{2})\b")
_VEHICLE_LABEL = r"ô tô điện|ô tô xăng|xe máy điện"
_VEHICLES = re.compile(_VEHICLE_LABEL, re.I)
_COMPANY = re.compile(rf"(?i:{_VEHICLE_LABEL})\s+(?:(?i:của)\s+)?([A-ZĐ][\w.-]*)")
_COMPANY_WITH_YEAR = re.compile(
    rf"\b(?:{_VEHICLE_LABEL})\s+(?:của\s+)?([^\W\d_][\w.-]*)"
    r"(?:\s+(?:đã\s+)?bán)?\s+(?:năm\s+)?(?:19|20)\d{2}\b", re.I,
)
_SALES_CHART_COMPANY = re.compile(r"(?i:biểu đồ doanh số)\s+(?:(?i:của)\s+)?([A-ZĐ][\w.-]*)")
_SELLER = re.compile(r"\b([A-ZĐ][\w.-]*)\s+(?i:bán)\b")
_UNSPECIFIED_CHANGE = re.compile(
    r"\b(?:tăng|giảm|thay đổi|chênh lệch)\s+(?:khoảng\s+)?bao nhiêu"
    r"(?=\s*(?:[,;?.!]|$)|\s+(?:so với|theo|ở|tại)\b)"
)
_PREVIOUS_YEAR = re.compile(r"\bso với\s+(?:cùng kỳ\s+)?năm trước\b")
_SUM = re.compile(r"\b(?:cộng|gộp|tổng)\b")
_BREAKDOWN = re.compile(r"\b(?:lần lượt|liệt kê|từng năm|mỗi năm|từng loại)\b")
_SHARE_SERIES = re.compile(rf"({_VEHICLE_LABEL})(?:\s+năm\s+\d{{4}})?\s+chiếm\b")
_PRE_YEAR = re.compile(r"\btrước\s+(?:năm\s+)?((?:19|20)\d{2})\b")


def unavailable_report_sales(question, document):
    """An annual report cannot substantiate full-year actuals well after its own period."""
    requested = re.search(r"báo cáo thường niên\s+((?:19|20)\d{2})", question, re.I)
    actual = re.search(r"thực tế\s+(?:cả\s+)?năm\s+((?:19|20)\d{2})", question, re.I)
    title = _normalized_label(str(document.get("title") or "").replace("_", " "))
    if not (requested and actual and re.search(r"doanh số", question, re.I)
            and re.search(r"\b(?:annual report|bao cao thuong nien) " + requested[1] + r"\b", title)
            and int(actual[1]) > int(requested[1]) + 1):
        return None
    result = unsupported_answer(question, {"sufficient": False, "missing": [f"doanh số thực tế năm {actual[1]}"],
                                           "reason": "outside_annual_report_period"})
    result["answer"] = f"Báo cáo thường niên {requested[1]} không công bố doanh số thực tế năm {actual[1]}."
    return result


def _display(number):
    text = format(number, "f")
    return text.rstrip("0").rstrip(".").replace(".", ",") if "." in text else text


def _count(value):
    return int(value.replace(".", ""))


def _thousands(value):
    return f"{value:,}".replace(",", ".")


def _comparison_years(question, years, *, ratio=False, vehicle=False):
    baseline = explicit_comparison_baseline(question, ratio=ratio)
    if vehicle and not baseline and (match := _VEHICLE_YEAR_BASELINE.search(question)):
        baseline = match[1]
    if baseline:
        return years[::-1] if baseline == years[1] else years
    return years if ratio else sorted(years)


def _percent_change(baseline, target):
    return (Decimal(abs(target - baseline)) * 100 / baseline).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _requested_vehicle_series(question):
    for pattern in (
        rf"\bsố\s+(?:xe\s+)?({_VEHICLE_LABEL})\s+bán\b",
        rf"\bbao nhiêu\s+(?:(?:xe|chiếc)\s+)?({_VEHICLE_LABEL})\b",
        rf"\bdoanh số\s+(?:xe\s+)?({_VEHICLE_LABEL})\b",
    ):
        matches = set(re.findall(pattern, question))
        if matches:
            return next(iter(matches)) if len(matches) == 1 else None
    matches = set(_VEHICLES.findall(question))
    return next(iter(matches)) if len(matches) == 1 else None


def _vehicle_lookup(question, chart_values, document_id, pages, company, series, year):
    matches = list(chart_values(document_id, company, series, year, pages))
    if len(matches) != 1:
        return None
    item = matches[0]
    proof = item["metadata"]["chart_label_proof"]
    count = _thousands(_count(proof["value"]))
    period = f"Trước năm {year.split()[-1]}" if year.startswith("trước ") else f"Năm {year}"
    return _result(question, f"{period}, {company} bán {count} {series}.",
                   [(item, proof, f"{series} · {year}")])


def _uses_thousand_billions(item):
    # A few exported PDF fonts drop the initial đ from đồng in the text layer.
    return bool(re.search(r"\bnghin ty d?ong\b", _normalized_label(item.get("content") or "")))


def _result(question, text, sources, *, missing=()):
    evidence = []
    refs = []
    for item, proof, label in sources:
        index = len(evidence)
        identity = f"{item['evidence_id']}:comparison:{index}"
        evidence.append({**item, "evidence_id": identity, "bbox": proof["bbox"],
                         "content": f"{label}: {proof['value']}",
                         "caption": label,
                         "provenance": [*item.get("provenance", []),
                                        "verified_financial_cell" if item["type"] == "table" else "verified_chart_label"]})
        refs.append({"evidence_id": identity, "document_id": item["document_id"], "page": item["page"],
                     "bbox": proof["bbox"], "raw_value": proof["value"], "header": label})
    ids = [item["evidence_id"] for item in evidence]
    return {"answer": text, "grounding_status": "grounded", "reasoning_type": "structured",
            "pages": sorted({item["page"] for item in evidence}), "evidence": evidence, "claims": [],
            "metadata": {"query": question, "generator": "chart-comparison", "answer_evidence_ids": ids,
                         "synthesis": {"version": 1, "status": "partial" if missing else "supported", "requirements": [],
                                       "facts": [], "calculations": [],
                                       "claims": [{"claim_id": "s1", "text": text, "status": "supported",
                                                   "evidence_ids": ids, "source_refs": refs, "calculation_ids": []}]}}}


def _vehicle_labels(chart_values, document_id, pages, company, keys):
    charts = {}
    for series, year in keys:
        for item in chart_values(document_id, company, series, year, pages):
            proof = item["metadata"]["chart_label_proof"]
            charts.setdefault(item["evidence_id"], {})[series, year] = (item, proof, f"{series} · {year}")
    return charts


def _vehicle_set_operation(question, years, series, *, percent, count):
    if percent and "chiếm" in question and _SUM.search(question):
        return "share"
    explicit_sum = re.search(r"\b(?:cộng|gộp|tổng cộng)\b", question)
    completeness = bool(explicit_sum and re.search(r"\bđủ\s+(?:số|dữ liệu)\b", question))
    if ((len(series) > 1 and _SUM.search(question)) or (len(years) > 1 and explicit_sum)) and (percent or count or completeness):
        return "total_change" if len(years) > 1 and _VEHICLE_DIFFERENCE.search(question) else "total"
    # A chart name can mention two series while the actual question asks about only one.
    subject = re.split(r",\s*(?=năm\s+\d{4}|(?:vinfast\s+)?bán\b|số\s+)", question, maxsplit=1)[-1]
    asks_list = _BREAKDOWN.search(question) or (len(series) > 1 and "ghi rõ" in question) or (count and (
        len(set(_VEHICLES.findall(subject))) > 1
        or (len(years) > 1 and re.search(r"\b(?:và|các năm)\b", subject))))
    if asks_list and not percent and not _VEHICLE_DIFFERENCE.search(question) and (len(series) > 1 or len(years) > 1):
        return "list"
    return None


def _vehicle_set_answer(question, chart_values, document_id, pages, company, series, years, operation, *, percent):
    lowered = question.casefold()
    if operation == "share" and (denominator := re.search(r"\btrong tổng\b([^?.!]+)", lowered)):
        series = list(dict.fromkeys(_VEHICLES.findall(denominator[1].split(",")[0])))
    if not series or not years or len(years) > 5:
        return None
    if (operation == "share" and (len(years) != 1 or len(series) < 2)
            or operation == "total_change" and len(years) != 2):
        return None
    if operation == "total_change":
        years = _comparison_years(lowered, years, vehicle=True)
    keys = [(kind, year) for year in years for kind in series]
    charts = _vehicle_labels(chart_values, document_id, pages, company, keys)
    complete = [matches for matches in charts.values() if all(key in matches for key in keys)]
    if len(complete) == 1:
        matches = complete[0]
    elif operation == "list" and len(charts) == 1:
        matches = next(iter(charts.values()))
    else:
        return None
    counts = {key: _count(source[1]["value"]) for key, source in matches.items()}
    sources = [matches[key] for key in keys if key in matches]
    if operation == "list":
        missing = [f"{kind} năm {year}" for kind, year in keys if (kind, year) not in matches]
        lines = [f"Năm {year}, {company} bán {_thousands(counts[kind, year])} {kind}."
                 for kind, year in keys if (kind, year) in counts]
        if missing:
            lines.append("Biểu đồ thiếu nhãn số cho " + ", ".join(missing) + ".")
        return _result(question, "\n\n".join(lines), sources, missing=missing)
    if operation == "share":
        numerator = _SHARE_SERIES.search(lowered)
        total = sum(counts.values())
        if not numerator or numerator[1] not in series or total <= 0:
            return None
        number = counts[numerator[1], years[0]]
        share = (Decimal(number) * 100 / total).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        text = (f"Năm {years[0]}, {_thousands(number)} {numerator[1]} chiếm {_display(share)}% "
                f"trong tổng {_thousands(total)} xe thuộc các loại được hỏi.")
    else:
        totals = {year: sum(counts[kind, year] for kind in series) for year in years}
        labels = " và ".join(series)
        if operation == "total_change":
            previous, current = years
            baseline, target = totals[previous], totals[current]
            if percent and baseline <= 0:
                return None
            delta = target - baseline
            change = (f"{'tăng' if delta > 0 else 'giảm'} {_thousands(abs(delta))} xe" if delta else "không đổi")
            if percent:
                change += f" ({_display(_percent_change(baseline, target))}%)"
            text = (f"Tổng doanh số {labels} năm {current} là {_thousands(target)} xe, "
                    f"{change} so với {_thousands(baseline)} xe năm {previous}.")
        else:
            text = (f"Tổng doanh số {labels} của {company} trong năm {', '.join(years)} "
                    f"là {_thousands(sum(totals.values()))} xe.")
    return _result(question, text, sources)


def _vehicle_comparison(question, chart_values, document_id, pages, company, keys, *, percent=False):
    charts = _vehicle_labels(chart_values, document_id, pages, company, keys)
    complete = [matches for matches in charts.values() if all(key in matches for key in keys)]
    if len(complete) != 1:
        return None
    a, b = [complete[0][key] for key in keys]
    left, right = _count(a[1]["value"]), _count(b[1]["value"])
    if keys[0][0] == keys[1][0]:
        if percent and left <= 0:
            return None
        d = right - left
        movement = "không đổi" if not d else f"{'tăng' if d > 0 else 'giảm'} {_thousands(abs(d))} xe"
        if percent:
            movement += f" ({_display(_percent_change(left, right))}%)"
        text = (f"{company} bán {_thousands(left)} {keys[0][0]} năm {keys[0][1]} và {_thousands(right)} xe năm "
                f"{keys[1][1]}, {movement}.")
    elif percent:
        # The second, explicitly named series is the percentage denominator.
        if right <= 0:
            return None
        relation = "nhiều hơn" if left > right else "ít hơn"
        difference = ("hai chuỗi bán bằng nhau (0%)." if left == right else
                      f"{keys[0][0]} bán {relation} {keys[1][0]} {_display(_percent_change(right, left))}%.")
        text = (f"Năm {keys[0][1]}, {company} bán {_thousands(left)} {keys[0][0]} và {_thousands(right)} "
                f"{keys[1][0]}. {difference}")
    else:
        if left == right:
            comparison = "hai chuỗi bằng nhau."
        else:
            high, low = (keys[0][0], keys[1][0]) if left > right else (keys[1][0], keys[0][0])
            comparison = f"{high} bán nhiều hơn {low} {_thousands(abs(left - right))} chiếc."
        text = (f"Năm {keys[0][1]}, {company} bán {_thousands(left)} {keys[0][0]} và {_thousands(right)} "
                f"{keys[1][0]}; {comparison}")
    return _result(question, text, [a, b])


def _asset_comparison(question, report_values, document_id, pages, years, *, ratio, growth):
    baseline_year, target_year = years
    matches = list(report_values(document_id, "Tổng tài sản", years, pages))
    if len(matches) != 1:
        return None
    item, values = matches[0]
    baseline, target = (Decimal(values[year]["value"].replace(",", ".")) for year in years)
    uses_thousand_billions = _uses_thousand_billions(item)
    if baseline <= 0 or target < 0 or ("nghìn tỷ đồng" in question.casefold() and not uses_thousand_billions):
        return None

    unit = " nghìn tỷ đồng" if uses_thousand_billions else ""
    text = (f"Tổng tài sản năm {baseline_year} là {_display(baseline)}{unit}, "
            f"năm {target_year} là {_display(target)}{unit}.")
    if ratio:
        multiple = (target / baseline).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        text += f" Năm {target_year} bằng khoảng {_display(multiple)} lần năm {baseline_year}."
    if growth:
        change = _display(_percent_change(baseline, target))
        direction = "tăng" if target >= baseline else "giảm"
        text += f" Năm {target_year} {direction} {change}% so với năm {baseline_year}."
    return _result(question, text, [(item, values[year], f"Tổng tài sản · {year}") for year in years])


def resolve_chart_comparison(question, retriever, document_id):
    lowered = question.casefold()
    if not document_id:
        return None
    explicit_chart = "biểu đồ" in lowered
    years = requested_years(question)
    wants_ratio = bool(_RATIO.search(lowered))
    wants_percent = "phần trăm" in lowered or "%" in lowered
    wants_count = bool(re.search(rf"\bbao nhiêu(?:\s+(?:xe|chiếc|{_VEHICLE_LABEL})\b|\s*[?.!]*\s*$)", lowered)
                       or re.search(r"\bcho biết riêng doanh số\b", lowered))
    wants_growth = wants_percent and bool(_CHANGE.search(lowered))
    pages = retriever.requested_pages(question) if hasattr(retriever, "requested_pages") else set()
    report_values = getattr(retriever, "labeled_report_chart_values", None)
    vehicle_values = getattr(retriever, "labeled_chart_values", None)
    company = _COMPANY.search(question) or _SALES_CHART_COMPANY.search(question) or _SELLER.search(question)
    if not company:
        candidate = _COMPANY_WITH_YEAR.search(question)
        if candidate and candidate[1].casefold() not in {"bán", "năm", "đã", "trong", "vào", "trước", "sau"}:
            company = candidate
    company = company[1].rstrip(".") if company else None
    vehicle = _requested_vehicle_series(lowered)
    sales_question = re.search(r"\b(?:doanh số|bán)\b", lowered)
    is_sales = company and sales_question
    scoped_vehicle_chart = getattr(retriever, "vehicle_sales_chart_in_scope", None)
    if is_sales and len(years) == 1 and _PREVIOUS_YEAR.search(lowered):
        years = [str(int(years[0]) - 1), years[0]]
    subject = re.sub(r"\b(?:theo|trong) biểu đồ[^?]*?\btrang\s+\d+\s*,\s*", "", lowered, count=1)
    series = list(dict.fromkeys(_VEHICLES.findall(subject) or _VEHICLES.findall(lowered)))
    unspecified_change = len(years) == 2 and bool(_UNSPECIFIED_CHANGE.search(lowered))
    vehicle_percent = wants_percent or unspecified_change
    asks_value = bool(re.search(r"\b(?:giá|chi phí|giá trị|doanh thu)\b", lowered))
    if not explicit_chart and (not (callable(vehicle_values) and is_sales and series and years)
                               or asks_value or re.search(r"\bbảng\b", lowered)):
        return None
    operation = _vehicle_set_operation(lowered, years, series, percent=vehicle_percent, count=wants_count)
    result = None
    if (explicit_chart and callable(report_values) and len(years) == 1 and "đối chiếu" in lowered
            and "doanh thu thuần" in lowered and "bảng kết quả tài chính" in lowered):
        index = getattr(retriever, "indexer", None)
        document = getattr(index, "documents", {}).get(document_id)
        if document:
            year = years[0]
            charts = list(report_values(document_id, "Doanh thu thuần", years, pages, stacked_total=True))
            table = recover_report_revenue_total(document, index.elements.values(), year)
            if (len(charts) == 1 and _uses_thousand_billions(charts[0][0])
                    and table and (not pages or table[0]["page"] in pages)):
                item, values = charts[0]
                chart = values[year]
                text = (f"Năm {year}, biểu đồ ghi {chart['value']} nghìn tỷ đồng, còn bảng kết quả tài chính "
                        f"ghi {table[1]['value']} tỷ đồng. Hai số dùng đơn vị trình bày khác nhau.")
                result = _result(question, text, [(item, chart, f"Biểu đồ · {year}"),
                                                   (*table, f"Bảng kết quả tài chính · {year}")])
    elif (explicit_chart and callable(report_values) and len(years) == 2 and "tổng tài sản" in lowered
          and (wants_ratio or wants_growth)):
        ordered_years = _comparison_years(lowered, years, ratio=wants_ratio)
        result = _asset_comparison(question, report_values, document_id, pages, ordered_years,
                                   ratio=wants_ratio, growth=wants_growth)
    elif callable(vehicle_values) and is_sales and series and years and asks_value:
        return unsupported_answer(question, {
            "sufficient": False, "missing": ["số liệu về giá hoặc giá trị được hỏi trong biểu đồ doanh số"],
            "reason": "chart_sales_metric_mismatch",
        })
    elif callable(vehicle_values) and is_sales and years and operation:
        result = _vehicle_set_answer(question, vehicle_values, document_id, pages, company,
                                     series, years, operation, percent=vehicle_percent)
    elif (callable(vehicle_values) and years and "bao nhiêu" in lowered and not series
          and (is_sales or sales_question and callable(scoped_vehicle_chart)
               and scoped_vehicle_chart(document_id, pages))):
        return unsupported_answer(question, {
            "sufficient": False, "missing": ["chuỗi phương tiện được hỏi trong biểu đồ doanh số"],
            "reason": "chart_sales_series_unverified",
        })
    elif (callable(vehicle_values) and is_sales and vehicle and len(years) == 2
          and (vehicle_percent or (wants_count and _VEHICLE_DIFFERENCE.search(lowered)))):
        ordered_years = _comparison_years(lowered, years, vehicle=True)
        result = _vehicle_comparison(question, vehicle_values, document_id, pages, company,
                                     [(vehicle, year) for year in ordered_years], percent=vehicle_percent)
    elif (callable(vehicle_values) and company and len(years) == 1
          and len(set(_VEHICLES.findall(lowered))) == 2
          and re.search(r"(?:cao hơn|thấp hơn|nhiều hơn|ít hơn|chênh lệch)\b", lowered)):
        order = list(dict.fromkeys(_VEHICLES.findall(lowered)))
        if wants_percent:
            relation = re.search(rf"({_VEHICLE_LABEL})\s+(?:bán\s+)?(?:nhiều|ít|cao|thấp) hơn\s+"
                                 rf"(?:xe\s+)?({_VEHICLE_LABEL})\b", lowered)
            order = [relation[1], relation[2]] if relation and relation[1] != relation[2] else []
        if order:
            keys = [(series, years[0]) for series in order]
            result = _vehicle_comparison(question, vehicle_values, document_id, pages, company,
                                         keys, percent=wants_percent)
    elif (callable(vehicle_values) and is_sales and vehicle and len(years) == 1 and wants_count and not wants_percent
          and not _VEHICLE_DIFFERENCE.search(lowered)):
        year = f"trước {years[0]}" if _PRE_YEAR.search(lowered) else years[0]
        result = _vehicle_lookup(question, vehicle_values, document_id, pages, company, vehicle, year)
    else:
        return None
    if result is None and not explicit_chart and not (callable(scoped_vehicle_chart)
                                                      and scoped_vehicle_chart(document_id, pages)):
        # A sales question can also be answered by a table or passage. If no
        # scoped chart was established, allow retrieval to verify those sources.
        return None
    return result or unsupported_answer(question, {
        "sufficient": False, "missing": ["nhãn số của đúng chỉ tiêu và chuỗi trên biểu đồ"],
        "reason": "chart_comparison_unverified",
    })
