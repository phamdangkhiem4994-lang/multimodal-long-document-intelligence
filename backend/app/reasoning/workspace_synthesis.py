"""Conservative cross-document comparison with document-scoped citations."""

from collections import defaultdict
from decimal import Decimal, localcontext
import re
import unicodedata
import logging

import numpy as np
from .structured_synthesis import _source, _unit

logger = logging.getLogger(__name__)


def _normalized(value):
    return ' '.join(unicodedata.normalize('NFKC', str(value or '')).casefold().split())


def document_lookup_question(question):
    """Unwrap explicit cross-document, single-period comparison requests."""
    match = re.fullmatch(r'so sánh\s+(.+?)\s+giữa các tài liệu(?: đã chọn)?[?.]?', question.strip(), re.I)
    vietnamese = match is not None
    if not match:
        match = re.fullmatch(r'compare\s+(.+?)\s+across (?:the selected |the )?documents[?.]?', question.strip(), re.I)
    if not match:
        return question
    subject = match[1].strip()
    if (len(re.findall(r'\b(?:19|20)\d{2}\b', subject)) != 1
            or re.search(r'[,;?]|\b(?:so với|chênh lệch|tăng|giảm|versus|vs|growth|difference|change|and|và)\b', subject, re.I)):
        return question
    return f'{subject} là bao nhiêu?' if vietnamese else f'What was {subject}?'


def workspace_followup_year(question):
    match = re.fullmatch(
        r'\s*(?:(?:thế\s+)?còn\s+(?:năm\s+)?|(?:what|how)\s+about\s+(?:in\s+)?)'
        r'((?:19|20)\d{2})(?:\s+thì\s+sao)?\s*[?.!]*\s*', question, re.I,
    )
    return match[1] if match else None


def resolve_workspace_followup(year, context, document_ids):
    if not context or set(context['document_ids']) != set(document_ids):
        return None
    comparisons = context['comparisons']
    if len(comparisons) != 1:
        return None
    comparison = comparisons[0]
    if not (comparison.get('metric') and comparison.get('unit') and comparison.get('numeric_summary')):
        return None
    if {value['document_id'] for value in comparison['values']} != set(document_ids):
        return None
    prior = context['question']
    dates = list(re.finditer(r'\b(?:19|20)\d{2}\b', prior))
    if len(dates) != 1 or dates[0][0] != str(comparison['period']):
        return None
    return prior[:dates[0].start()] + year + prior[dates[0].end():]


def _numeric_value(raw, canonical=False):
    """Parse only unambiguous numbers; a single separator with 3 digits is ambiguous."""
    value = str(raw).strip()
    if len(value) > 25:
        return None
    if re.fullmatch(r'[-+]?\d+', value):
        return Decimal(value)
    if canonical and re.fullmatch(r'[-+]?\d+\.\d+', value):
        return Decimal(value)
    if re.fullmatch(r'[-+]?\d{1,3}(?:\.\d{3}){2,}(?:,\d+)?', value):
        return Decimal(value.replace('.', '').replace(',', '.'))
    if re.fullmatch(r'[-+]?\d{1,3}(?:,\d{3}){2,}(?:\.\d+)?', value):
        return Decimal(value.replace(',', ''))
    if re.fullmatch(r'[-+]?\d{1,3}(?:\.\d{3})+,\d+', value):
        return Decimal(value.replace('.', '').replace(',', '.'))
    if re.fullmatch(r'[-+]?\d{1,3}(?:,\d{3})+\.\d+', value):
        return Decimal(value.replace(',', ''))
    if re.fullmatch(r'[-+]?\d+[.,](?:\d{1,2}|\d{4,})', value):
        return Decimal(value.replace(',', '.'))
    return None


def _numeric_summary(values):
    numbers = [(item['document_id'], item.get('_number')) for item in values]
    if any(number is None for _, number in numbers):
        return None
    minimum = min(number for _, number in numbers)
    maximum = max(number for _, number in numbers)
    with localcontext() as context:
        context.prec = 60
        difference = maximum - minimum
    return {'minimum': format(minimum, 'f'), 'maximum': format(maximum, 'f'),
            'difference': format(difference, 'f'),
            'minimum_document_ids': [identity for identity, number in numbers if number == minimum],
            'maximum_document_ids': [identity for identity, number in numbers if number == maximum]}


def _related_statements(statements, encode_documents):
    if encode_documents is None:
        return []
    candidates = [(key, next(iter(group.values()))) for key, group in statements.items()
                  if len(group) == 1][:48]
    if len(candidates) < 2:
        return []
    try:
        vectors = np.asarray(encode_documents([item['text'] for _, item in candidates]), dtype=float)
        if vectors.ndim != 2 or len(vectors) != len(candidates) or not np.isfinite(vectors).all():
            return []
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.maximum(norms, 1e-12)
        scores = vectors @ vectors.T
    except Exception:
        logger.exception('Workspace semantic comparison failed')
        return []

    matches = []
    for left, (_, first) in enumerate(candidates):
        for right in range(left + 1, len(candidates)):
            second = candidates[right][1]
            if first['document_id'] != second['document_id'] and scores[left, right] >= 0.84:
                matches.append((float(scores[left, right]), left, right))
    matches.sort(reverse=True)
    used = set()
    related = []
    for _, left, right in matches:
        if left in used or right in used:
            continue
        related.append({'passages': [candidates[left][1], candidates[right][1]]})
        used.update((left, right))
        if len(related) >= 8:
            break
    return related


def _selected_cell_facts(metadata, evidence):
    if metadata.get('calculation') or (metadata.get('synthesis') or {}).get('calculations'):
        return []
    facts = []
    for cell in metadata.get('selected_cells') or []:
        item = evidence.get(cell.get('evidence_id'))
        if not item or item.get('type') != 'table' or cell.get('page') != item.get('page'):
            continue
        table = item.get('metadata') or {}
        rows = table.get('rows') or []
        row, column = cell.get('row_index'), cell.get('column_index')
        if not isinstance(row, int) or not isinstance(column, int) or not 0 < row < len(rows) or not 0 <= column < min(len(rows[0]), len(rows[row])):
            continue
        metric, period = cell.get('label'), cell.get('header')
        if re.fullmatch(r'(?:19|20)\d{2}', str(metric)):
            year_columns = [index for index, header in enumerate(rows[0]) if _normalized(header) in {'year', 'năm'}]
            if (len(year_columns) != 1 or year_columns[0] == column
                    or year_columns[0] >= len(rows[row])
                    or _normalized(rows[row][year_columns[0]]) != _normalized(metric)
                    or _normalized(rows[0][column]) != _normalized(period)):
                continue
            metric, period = period, metric
        elif (column == 0 or _normalized(rows[0][column]) != _normalized(period)
              or _normalized(rows[row][0]) != _normalized(metric)):
            continue
        raw = str(cell.get('value') or '').strip()
        unit = str(table.get('unit') or '').strip()
        if (not re.fullmatch(r'(?:19|20)\d{2}', str(period)) or not metric
                or str(rows[row][column]).strip() != raw
                or not re.fullmatch(r'[-+]?\d[\d.,]*', raw)
                or not unit or _unit(unit) != _unit(str(cell.get('unit') or ''))):
            continue
        boxes = table.get('cell_bboxes') or []
        bbox = boxes[row][column] if row < len(boxes) and column < len(boxes[row]) else None
        facts.append({'metric': metric, 'period': period, 'unit': _unit(unit), 'value': raw,
                      'source_refs': [_source(item, {**cell, 'bbox': bbox})]})
    return facts


def _currency_scale(unit):
    match = re.fullmatch(r'(?:(thousand|million|billion):)?(vnd|usd)', unit)
    if match:
        return match[2], {None: 1, 'thousand': 1000, 'million': 1000000,
                          'billion': 1000000000}[match[1]]
    return unit, 1


def _comparison_values(groups):
    units = {fact['_unit'] for facts in groups.values() for fact in facts}
    mixed = len(units) > 1
    values = []
    for facts in groups.values():
        converted = []
        for fact in facts:
            item = dict(fact)
            if mixed:
                if item['_number'] is None:
                    continue
                item['original_value'] = item['value']
                item['original_unit'] = item['_unit']
                with localcontext() as context:
                    context.prec = 60
                    item['_number'] *= _currency_scale(item['_unit'])[1]
                item['value'] = format(item['_number'], 'f')
            converted.append(item)
        if len(converted) != len(facts):
            continue
        if len({item['_number'] if item['_number'] is not None else _normalized(item['value'])
                for item in converted}) == 1:
            values.append(converted[0])
    return values, next(iter(units)) if not mixed else None


def compare_documents(results, encode_documents=None, *, fallback_facts=None):
    statements = defaultdict(dict)
    metrics = defaultdict(lambda: defaultdict(list))
    supported = []
    missing = []
    for result in results:
        document_id = result['document_id']
        answer = result.get('answer') or {}
        metadata = answer.get('metadata') or {}
        cited_ids = set(metadata.get('answer_evidence_ids') or [])
        evidence = {
            item['evidence_id']: item for item in answer.get('evidence', [])
            if item.get('document_id') == document_id and item.get('evidence_id') in cited_ids
        }
        if answer.get('grounding_status') != 'grounded' or not evidence:
            missing.append(document_id)
            continue
        supported.append(document_id)
        for sentence in re.split(r'\n+|(?<=[.!?])\s+', answer.get('answer', '')):
            sentence = sentence.strip().lstrip('-*# ').strip()
            key = _normalized(sentence).rstrip('.!?')
            references = [item for item in evidence.values()
                          if key in _normalized(item.get('content') or item.get('caption'))]
            if len(key) >= 30 and references:
                statements[key][document_id] = {'text': sentence, 'document_id': document_id,
                                                'evidence': references}
        synthesis = metadata.get('synthesis') or {}
        facts = synthesis.get('facts', []) if synthesis.get('status') == 'supported' else []
        selected = facts or _selected_cell_facts(metadata, evidence)
        if not selected and fallback_facts and not metadata.get('calculation') and not synthesis.get('calculations'):
            selected = fallback_facts(document_id, evidence)
        for fact in selected:
            key = (_normalized(fact.get('metric')), _normalized(fact.get('period')),
                   _unit(_normalized(fact.get('unit'))))
            if not all(key) or fact.get('value') is None:
                continue
            refs = fact.get('source_refs') or []
            if not refs or any(ref.get('document_id') != document_id or ref.get('evidence_id') not in evidence
                               or ref.get('page') != evidence[ref['evidence_id']].get('page') for ref in refs):
                continue
            metrics[(key[0], key[1], _currency_scale(key[2])[0])][document_id].append({
                'document_id': document_id, 'value': str(fact['value']),
                'evidence': [evidence[ref['evidence_id']] for ref in refs],
                'source_refs': refs,
                '_number': _numeric_value(fact['value'], canonical=bool(facts)),
                '_unit': key[2],
            })

    common = [
        {'text': next(iter(group.values()))['text'], 'sources': [
            {'document_id': item['document_id'], 'evidence': item['evidence']}
            for item in group.values()
        ]}
        for group in statements.values() if len(group) >= 2
    ]
    comparisons = []
    for (metric, period, family), groups in metrics.items():
        values, unit = _comparison_values(groups)
        unit = unit or family
        if len(values) >= 2:
            summary = _numeric_summary(values)
            same_value = (Decimal(summary['difference']) == 0 if summary else
                          len({_normalized(item['value']) for item in values}) == 1)
            comparisons.append({'metric': metric, 'period': period, 'unit': unit,
                                'same_value': same_value, 'numeric_summary': summary,
                                'values': [{key: value for key, value in item.items() if not key.startswith('_')} for item in values]})
    return {'supported_document_ids': supported, 'missing_document_ids': missing,
            'common_statements': common[:12], 'comparisons': comparisons[:20],
            'related_statements': _related_statements(statements, encode_documents)}
