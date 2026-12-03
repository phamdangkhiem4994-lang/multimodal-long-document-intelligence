from __future__ import annotations

from difflib import SequenceMatcher
from itertools import chain
import re

from app.reasoning.answer_selection import (
    anonymous_table_label,
    entity_ownership_row_match,
    entity_percentage_request,
    matrix_lookup,
    matrix_header_recovery_candidate,
    matching_table_evidence,
    missing_metric_fields,
    missing_numbered_hop_rows,
    numbered_metric_table,
    ownership_request,
    select_anonymous_table_name,
    select_entity_percentage_cells,
    select_metric_row,
    select_percentage_point_difference,
    select_table_growth,
    select_year_cells,
    table_footnote_request,
)
from app.reasoning.generator import GroundedAnswerGenerator
from app.reasoning.chart_comparison import resolve_chart_comparison, unavailable_report_sales
from app.reasoning.document_summary import is_document_summary_query, summarize_document
from app.reasoning.multi_source import resolve_multi_source
from app.reasoning.multimodal_reasoner import (
    DisabledMultimodalReasoner,
    LocalMultimodalReasoner,
    VISUAL_EVIDENCE_TYPES,
    has_visual_evidence,
)
from app.reasoning.pipeline import ReasoningPipeline
from app.reasoning.sufficiency import (
    assess_evidence_sufficiency,
    compound_clauses,
    coordinated_action_clauses,
    unsupported_answer,
)
from app.reasoning.structured_synthesis import (
    comparison_pages, period_comparison, requires_consolidated_results, shared_year_lookup_clauses, synthesize,
    unmatched_financial_company,
)
from app.reasoning.workspace_financial_rows import (
    consolidated_report_page_mismatch, recover_financial_pair, recover_unruled_financial_row,
)
from app.retrieval.service import HybridRetrievalService


class QueryPipeline:
    _TEXT_SUPPORT_STOPWORDS = {
        "ở", "trang", "page", "tình", "huống", "có", "hay", "không",
        "ai", "bao", "nhiêu", "theo", "trong", "với", "là", "và", "của",
        "the", "is", "are", "what", "who", "which", "where", "how",
    }
    _MULTIMODAL_PROMPT_ECHO_FRAGMENTS = (
        "hãy đọc ảnh tài liệu và bằng chứng",
        "chỉ dùng thông tin được cung cấp",
        "không chép lại hướng dẫn",
        "trả lời trực tiếp bằng một câu ngắn",
    )
    _PERCENTAGE_QUERY_HINTS = ("phần trăm", "percent", "%")
    _BILLION_VND_QUERY_HINTS = ("tỷ vnđ", "tỷ vnd", "tỷ đồng")
    _FORMULA_QUERY_HINTS = ("công thức", "formula", "phương trình", "equation")

    @classmethod
    def _native_formula_answer(cls, question: str, evidence: list[dict],
                               retrieval_metadata: dict, claims: list[dict] | None):
        """Answer a specifically named formula from decoded original PDF glyphs.

        Native glyph decoding is separate from VLM generation, so it can
        ground exact math without certifying an unverified VLM guess.
        Ambiguous formula requests still use the normal reasoning pipeline.
        """
        if claims or not any(hint in question.casefold() for hint in cls._FORMULA_QUERY_HINTS):
            return None
        named = re.search(
            r"(?:công\s+thức|formula|phương\s+trình|equation)"
            r"(?:\s+(?:tính|của|cho|for|of|the))?\s+([\w-]+)",
            question.casefold(), flags=re.UNICODE,
        )
        if not named:
            return None
        wanted = named.group(1)
        # A single-formula shortcut must not answer only the first part of
        # requests like "Công thức Precision và Recall ...".
        if re.match(r"\s*(?:và|and|&|,)\s+[\w-]+", question.casefold()[named.end():]):
            return None
        requested_pages = HybridRetrievalService.requested_pages(question)
        matches = []
        for item in evidence:
            if requested_pages and int(item.get("page") or 0) not in requested_pages:
                continue
            if item.get("type") != "formula":
                continue
            metadata = item.get("metadata") or {}
            # Retrieval fusion reserves ``provenance`` for search channels
            # and keeps the original PDF extraction chain separately.
            source_provenance = (item["source_provenance"]
                                 if "source_provenance" in item
                                 else item.get("provenance")) or []
            if (metadata.get("transcription_status") != "native_math_glyphs"
                    or "pdf_native:embedded_math_glyphs" not in source_provenance):
                continue
            label = str(item.get("content") or "").split(":", 1)[0]
            canonical_label = re.split(r"[\s-]", label.casefold(), maxsplit=1)[0]
            if wanted == canonical_label and metadata.get("transcription"):
                matches.append(item)
        if len(matches) != 1:
            return None
        source = matches[0]
        expression = source["metadata"]["transcription"]
        page = int(source.get("page") or 0)
        return {
            "answer": expression,
            "grounding_status": "grounded",
            "pages": [page] if page > 0 else [],
            "evidence": [source],
            "metadata": {
                "query": question,
                "generator": "native-math-glyphs",
                "answer_evidence_ids": [source["evidence_id"]],
                "formula_proof": {
                    "status": "verified_pdf_glyph_mapping",
                    "equation_number": source["metadata"].get("equation_number"),
                    "transcription": expression,
                },
                "retrieval": retrieval_metadata,
            },
            "claims": [],
        }

    def __init__(self, retriever: HybridRetrievalService, *, multimodal_reasoner=None) -> None:
        self.retriever = retriever
        self.reasoning = ReasoningPipeline()
        self.generator = GroundedAnswerGenerator()
        self.multimodal_reasoner = multimodal_reasoner or DisabledMultimodalReasoner()

    def _enrich_ownership_evidence(self, question: str, evidence: list[dict]) -> list[dict]:
        """Restore legacy external headers before ownership sufficiency checks.

        Only open PDF pages containing an exact legal-name row. This avoids
        rescanning unrelated tables in every retrieval/expansion result.
        """
        if not ownership_request(question):
            return evidence
        complete_headers = getattr(self.retriever, "complete_table_column_headers", None)
        if not callable(complete_headers):
            return evidence
        matches = [item for item in evidence if entity_ownership_row_match(question, item)]
        if not matches:
            return evidence
        hydrated = {
            item["evidence_id"]: item for item in complete_headers(matches)
        }
        return [hydrated.get(item.get("evidence_id"), item) for item in evidence]

    def _enrich_matrix_evidence(self, question: str, evidence: list[dict]) -> list[dict]:
        recover = getattr(self.retriever, 'recover_matrix_headers', None)
        if not callable(recover):
            return evidence
        matches = [item for item in evidence if matrix_header_recovery_candidate(question, item)]
        if not matches:
            return evidence
        hydrated = {item['evidence_id']: item for item in recover(matches)}
        return [hydrated.get(item.get('evidence_id'), item) for item in evidence]

    @classmethod
    def _text_support_coverage(cls, question: str, evidence: list[dict]) -> float:
        query_tokens = {
            token
            for token in re.findall(r"\w+", question.lower(), flags=re.UNICODE)
            if len(token) > 1 and token not in cls._TEXT_SUPPORT_STOPWORDS and not token.isdigit()
        }
        if not query_tokens:
            return 0.0
        text_tokens: set[str] = set()
        for item in evidence:
            if str(item.get("type", "")).lower() in VISUAL_EVIDENCE_TYPES:
                continue
            source = f"{item.get('content', '')} {item.get('caption', '')}".lower()
            text_tokens.update(re.findall(r"\w+", source, flags=re.UNICODE))
        return len(query_tokens & text_tokens) / len(query_tokens)

    @staticmethod
    def _normalized_words(text: str) -> list[str]:
        return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)

    @classmethod
    def _meaningful_words(cls, text: str) -> set[str]:
        return {
            token
            for token in cls._normalized_words(text)
            if len(token) > 1 and token not in cls._TEXT_SUPPORT_STOPWORDS
        }

    @staticmethod
    def _top_evidence_pages(evidence: list[dict], limit: int = 2) -> set[int]:
        pages: list[int] = []
        for item in evidence:
            page = int(item.get("page") or 0)
            if page <= 0 or page in pages:
                continue
            pages.append(page)
            if len(pages) >= limit:
                break
        return set(pages)

    @staticmethod
    def _has_explicit_figure_reference(question: str) -> bool:
        return bool(
            re.search(
                r"\b(?:hình|figure|fig\.?)\s*\d+\b",
                question.casefold(),
                flags=re.UNICODE,
            )
        )

    @staticmethod
    def _with_claim_grounding(
        sufficiency: dict,
        verified_claims: list[dict],
    ) -> dict:
        unsupported = [
            claim
            for claim in verified_claims
            if claim.get("status") != "supported"
        ]
        if not unsupported:
            return sufficiency

        merged = dict(sufficiency)
        missing = list(merged.get("missing", []) or [])
        unsupported_ids = []
        for claim in unsupported:
            claim_id = str(claim.get("claim_id") or "").strip()
            label = f"claim {claim_id}" if claim_id else "claim chưa được hỗ trợ"
            if label not in missing:
                missing.append(label)
            if claim_id:
                unsupported_ids.append(claim_id)

        merged["sufficient"] = False
        merged["missing"] = missing
        merged["unsupported_claim_ids"] = unsupported_ids
        return merged

    @staticmethod
    def _verified_answer_evidence(
        evidence: list[dict],
        verified_claims: list[dict],
    ) -> list[dict]:
        if not verified_claims:
            return evidence

        supported_ids = {
            evidence_id
            for claim in verified_claims
            if claim.get("status") == "supported"
            for evidence_id in claim.get("evidence_ids", []) or []
        }
        if not supported_ids:
            return evidence

        filtered = [
            item
            for item in evidence
            if item.get("evidence_id") in supported_ids
        ]
        return filtered or evidence

    @classmethod
    def _multimodal_rejection_reason(
        cls,
        question: str,
        candidate: dict,
        evidence: list[dict],
    ) -> str | None:
        answer = str(candidate.get("answer", "") or "").strip()
        if not answer:
            return "unsupported_output"
        if re.search(r"\d{12,}", answer):
            return "unsupported_output"

        normalized_answer = " ".join(answer.casefold().split())
        # A VLM refusal cannot be grounded merely because visual evidence exists.
        # Match complete refusal responses so quoted/analytical mentions of
        # "không đủ bằng chứng" inside a substantive answer remain valid.
        refusal = " ".join(re.findall(r"\w+", normalized_answer, flags=re.UNICODE))
        if re.fullmatch(
            r"(?:"
            r"(?:chưa|không(?: có)?) đủ bằng chứng(?: để (?:trả lời|kết luận|xác định))?"
            r"|tài liệu(?: này)? không cung cấp đủ (?:thông tin|bằng chứng)(?: để trả lời)?"
            r"|i don t have enough evidence"
            r"|insufficient evidence"
            r"|(?:there is )?not enough (?:evidence|information)"
            r")",
            refusal,
        ):
            return "insufficient_evidence"
        if len(re.findall(r"\[\s*trả\s*lời\s*\]", answer, flags=re.IGNORECASE | re.UNICODE)) >= 2:
            return "prompt_echo"
        if any(
            fragment in normalized_answer
            for fragment in cls._MULTIMODAL_PROMPT_ECHO_FRAGMENTS
        ):
            return "prompt_echo"
        if re.search(
            r"\[\s*trang\s+\d+\s*-\s*[\w-]+\s*\]",
            answer,
            flags=re.IGNORECASE | re.UNICODE,
        ):
            return "prompt_echo"

        question_words = cls._normalized_words(question)
        answer_words = cls._normalized_words(answer)
        if answer_words and question_words:
            normalized_question = " ".join(question_words)
            normalized_answer_words = " ".join(answer_words)
            if (
                len(answer_words) >= 6
                and len(answer_words) < len(question_words)
                and normalized_question.startswith(normalized_answer_words)
            ):
                return "prompt_echo"

        normalized_question = " ".join(question.casefold().split())
        if has_visual_evidence(evidence):
            asks_formula = any(
                hint in normalized_question for hint in cls._FORMULA_QUERY_HINTS
            )
            if asks_formula and any(
                item.get("type") == "formula"
                and (item.get("metadata") or {}).get("transcription_status") == "visual_only"
                for item in evidence
            ):
                # A vector equation label (e.g. "F1-score: (4)") proves only
                # where the formula is drawn. The VLM's own guess is not an
                # independent transcription, so do not certify it as grounded.
                return "unverified_formula"
            if asks_formula and not (
                re.search(r"[=≈≃]", answer)
                and re.search(r"[+\-*/×÷]", answer)
            ):
                return "unsupported_output"

            asks_percentage = any(
                hint in normalized_question for hint in cls._PERCENTAGE_QUERY_HINTS
            )
            if asks_percentage and not (
                re.search(r"\d(?:[\d.,]*\d)?\s*%", answer)
                or "phần trăm" in normalized_answer
                or "percent" in normalized_answer
            ):
                return "unsupported_output"

            asks_billion_vnd = any(
                hint in normalized_question for hint in cls._BILLION_VND_QUERY_HINTS
            )
            if asks_billion_vnd and not (
                re.search(r"\d", answer)
                and any(unit in normalized_answer for unit in ("tỷ", "vnđ", "vnd"))
            ):
                return "unsupported_output"
            sequence_similarity = SequenceMatcher(
                None,
                normalized_question,
                normalized_answer_words,
            ).ratio()
            question_set = set(question_words)
            answer_set = set(answer_words)
            answer_overlap = len(answer_set & question_set) / max(1, len(answer_set))
            novel_words = answer_set - question_set
            if sequence_similarity >= 0.90 or (
                answer_overlap >= 0.90
                and len(novel_words) <= 1
                and len(answer_words) >= max(3, int(len(question_words) * 0.75))
            ):
                return "prompt_echo"

        answer_meaningful = cls._meaningful_words(answer)
        if len(answer_meaningful) < 3:
            return None

        support_text = " ".join(
            str(part)
            for item in evidence
            for part in (
                item.get("content", ""),
                item.get("caption", ""),
                " ".join(str(value) for value in item.get("context_path", []) or []),
            )
            if part
        )
        support_words = cls._meaningful_words(question) | cls._meaningful_words(support_text)
        overlap = len(answer_meaningful & support_words) / len(answer_meaningful)
        if overlap < 0.20:
            return "unsupported_output"
        return None

    @staticmethod
    def _structured_answer(question, structured_synthesis, context, sufficiency, retrieval_metadata):
        sufficiency["sufficient"] = True
        sufficiency["missing"] = []
        sufficiency["verified_by"] = "structured_synthesis"
        answer_ids = structured_synthesis["answer_evidence_ids"]
        evidence_by_id = {
            item["evidence_id"]: item
            for item in context["evidence"]
            if item.get("evidence_id")
        }
        answer_evidence = [
            evidence_by_id[evidence_id]
            for evidence_id in answer_ids
            if evidence_id in evidence_by_id
        ]
        synthesis_metadata = {
            key: structured_synthesis[key]
            for key in (
                "version",
                "status",
                "requirements",
                "claims",
                "facts",
                "calculations",
            )
        }
        metadata = {
            "query": question,
            "generator": "structured-synthesis",
            "answer_evidence_ids": answer_ids,
            "selected_cells": structured_synthesis["selected_cells"],
            "evidence_sufficiency": sufficiency,
            "synthesis": synthesis_metadata,
            "retrieval": retrieval_metadata,
        }
        if structured_synthesis["legacy_calculation"] is not None:
            legacy_calculation = structured_synthesis["legacy_calculation"]
            if (
                isinstance(legacy_calculation, list)
                and len(legacy_calculation) == 1
                and len(structured_synthesis["calculations"]) == 1
            ):
                legacy_calculation = legacy_calculation[0]
            metadata["calculation"] = legacy_calculation
        return {
            "answer": structured_synthesis["answer"],
            "grounding_status": "grounded",
            "pages": structured_synthesis["pages"],
            "evidence": answer_evidence,
            "metadata": metadata,
            "claims": context["claims"],
        }

    def run(
        self,
        question: str,
        *,
        document_id: str | None = None,
        top_k: int = 5,
        claims: list[dict] | None = None,
        enable_context_expansion: bool = True,
    ) -> dict:
        pages = comparison_pages(question)
        comparison_index = getattr(self.retriever, "indexer", None)
        document = getattr(comparison_index, "documents", {}).get(document_id) if document_id else None
        if document:
            count = document.get("page_count") or (document.get("metadata") or {}).get("page_count")
            requested = pages | HybridRetrievalService.requested_pages(question)
            if requested and type(count) is int and count > 0:
                valid = {number for number in requested if 1 <= number <= count}
                if not valid:
                    numbers = ", ".join(map(str, sorted(requested)))
                    label = "Trang" if len(requested) == 1 else "Các trang"
                    result = unsupported_answer(question, {
                        "sufficient": False,
                        "missing": [f"trang {numbers}"],
                        "reason": "requested_pages_out_of_range",
                        "page_count": count,
                        "requested_pages": sorted(requested),
                    })
                    result["answer"] = f"{label} {numbers} nằm ngoài tài liệu. PDF này có {count} trang."
                    return result
                pages &= valid
        if document and (entity := unmatched_financial_company(question, document)):
            result = unsupported_answer(question, {
                "sufficient": False, "missing": [entity], "reason": "financial_company_unverified",
            })
            result["answer"] = f"Chưa xác minh được số liệu riêng của {entity} trong báo cáo đang mở."
            return result
        if is_document_summary_query(question) and not claims:
            return summarize_document(question, self.retriever, document_id)
        if not claims:
            multi_source = resolve_multi_source(question, self.retriever, document_id)
            if multi_source is not None:
                return multi_source
            if document:
                unavailable_sales = unavailable_report_sales(question, document)
                if unavailable_sales is not None:
                    return unavailable_sales
            chart_comparison = resolve_chart_comparison(question, self.retriever, document_id)
            if chart_comparison is not None:
                return chart_comparison
            matrix_evidence = getattr(self.retriever, "matrix_comparison_evidence", None)
            if callable(matrix_evidence) and (items := matrix_evidence(question, document_id)) is not None:
                if not items:
                    return unsupported_answer(question, {
                        "sufficient": False, "missing": ["hai ô thông số trong trang được chỉ định"],
                        "reason": "matrix_comparison_page_scope_mismatch",
                    })
                result = self.generator.generate(question, items)
                result["metadata"]["retrieval"] = {"sources": ["matrix_cell"], "mode": "indexed_matrix"}
                return result
        footnote = table_footnote_request(question)
        alias = anonymous_table_label(question)
        if footnote or alias:
            if footnote:
                resolve_footnote = getattr(self.retriever, 'table_footnote', None)
                match = resolve_footnote(question, document_id) if callable(resolve_footnote) else None
                missing_source, generator = 'chú thích khớp với bảng', 'table-footnote'
            else:
                batch = self.retriever.search(question, top_k=max(top_k, 10), document_id=document_id)
                match = select_anonymous_table_name(question, alias, self.retriever.expand(batch.evidence))
                missing_source, generator = 'tên thật được nêu rõ trong bảng', 'table-label-lookup'
            text, source = match if match else ('', {})
            evidence = [{**source, 'content': text}] if source else []
            ids = [source['evidence_id']] if source else []
            context = self.reasoning.prepare_answer_context(evidence, ids, claims or [])
            sufficiency = self._with_claim_grounding(
                {'sufficient': bool(source), 'missing': [] if source else [missing_source]},
                context['claims'],
            )
            if sufficiency['sufficient']:
                result = {
                    'answer': text, 'grounding_status': 'grounded', 'pages': [source['page']],
                    'evidence': [source], 'metadata': {'query': question, 'generator': generator,
                                                   'answer_evidence_ids': ids, 'selected_cells': [],
                                                   'evidence_sufficiency': sufficiency},
                }
            else:
                result = unsupported_answer(question, sufficiency)
            result['claims'] = context['claims']
            return result
        periods = period_comparison(question)
        scoped_financial_lookup = periods and (pages or requires_consolidated_results(question))
        if document and not claims and (scoped_financial_lookup or (pages and shared_year_lookup_clauses(question))):
            evidence = [item for item in comparison_index.elements.values()
                        if item.get("document_id") == document_id and item.get("type") == "table"
                        and (not pages or item.get("page") in pages)]
            proof = synthesize(
                question, evidence, document_id=document_id,
                document_title=document.get("title") or "",
                recover_pair=lambda query, items, periods: recover_financial_pair(query, document, items, periods),
            )
            if proof and proof["status"] == "supported":
                return self._structured_answer(question, proof, {"evidence": evidence, "claims": []}, {}, {})
            if len(pages) == 1:
                page_number = next(iter(pages))
                native_row = recover_unruled_financial_row(question, document, page_number, periods) if periods else None
                if native_row:
                    proof = synthesize(question, [native_row], document_id=document_id)
                    if proof and proof["status"] == "supported":
                        return self._structured_answer(question, proof, {"evidence": [native_row], "claims": []}, {}, {})
                if consolidated_report_page_mismatch(question, document, page_number, evidence):
                    result = unsupported_answer(question, {
                        "sufficient": False,
                        "missing": [f"báo cáo kết quả kinh doanh hợp nhất ở trang {page_number}"],
                        "reason": "comparison_page_scope_mismatch",
                    })
                    result["answer"] = (
                        f"Trang {page_number} không chứa báo cáo kết quả kinh doanh hợp nhất. "
                        "Hãy chọn trang có báo cáo để so sánh."
                    )
                    return result
        retrieval = self.retriever.search(question, top_k=top_k, document_id=document_id)
        metric_table = numbered_metric_table(question) if not claims else None
        if metric_table:
            indexed_tables = getattr(comparison_index, "elements", {}).values() if document else ()
            scoped = (item for item in chain(retrieval.evidence, indexed_tables)
                      if (not pages or item.get("page") in pages)
                      and (not document_id or item.get("document_id") == document_id))
            tables = matching_table_evidence(question, scoped)
            missing_hops, has_hop_rows = missing_numbered_hop_rows(question, tables)
            if missing_hops:
                result = unsupported_answer(question, {
                    "sufficient": False, "missing": [f"hàng {level}-hop" for level in missing_hops],
                    "reason": "requested_table_rows_missing",
                })
                labels = ", ".join(f"{level}-hop" for level in missing_hops)
                result["answer"] = (f"Bảng được hỏi không có hàng {labels}." if has_hop_rows else
                                    f"Chưa tìm thấy dữ liệu cho {labels} trong Bảng {metric_table}.")
                return result
            missing_fields = missing_metric_fields(question, tables)
            asks_method_value = (
                re.search(r"\bphương pháp\b", question, re.I)
                and not re.search(r"cao hơn|thấp hơn|chênh lệch|so với|so sánh", question, re.I)
            )
            if missing_fields or asks_method_value and not select_metric_row(question, tables):
                result = unsupported_answer(question, {
                    "sufficient": False, "missing": missing_fields or ["hàng của phương pháp được hỏi"],
                    "reason": "requested_table_metrics_unverified",
                })
                return result
            by_id = {}
            for item in tables:
                by_id.setdefault(item["evidence_id"], item)
            retrieval.evidence = list(by_id.values())
        formula_answer = self._native_formula_answer(
            question, retrieval.evidence, retrieval.metadata, claims,
        )
        if formula_answer is not None:
            return formula_answer
        # Explicit conjunctions separate independently answerable clauses.
        # Retain the original seeds (including selected tables) and add a bounded
        # number of clause hits before evidence-graph expansion.
        subqueries = compound_clauses(question)
        if 1 < len(subqueries) <= 3:
            combined = {item["evidence_id"]: item for item in retrieval.evidence}
            for subquery in subqueries:
                clause_result = self.retriever.search(
                    subquery, top_k=min(top_k, 3), document_id=document_id
                )
                for item in clause_result.evidence:
                    combined.setdefault(item["evidence_id"], item)
            retrieval.evidence = list(combined.values())
            retrieval.metadata["subqueries"] = subqueries
        expanded = self.retriever.expand(retrieval.evidence)
        seed_ids = [item["evidence_id"] for item in retrieval.evidence]
        requested_pages = set()
        requested_pages_fn = getattr(self.retriever, "requested_pages", None)
        if callable(requested_pages_fn):
            requested_pages = requested_pages_fn(question)
        if requested_pages and document_id is not None:
            page_evidence = [
                item
                for item in expanded
                if int(item.get("page") or 0) in requested_pages
            ]
            expanded = page_evidence
            page_ids = {item["evidence_id"] for item in page_evidence}
            seed_ids = [seed_id for seed_id in seed_ids if seed_id in page_ids]
        if metric_table:
            expanded = matching_table_evidence(question, expanded)
        context = self.reasoning.prepare_answer_context(expanded, seed_ids, claims or [])
        context["evidence"] = self._enrich_ownership_evidence(question, context["evidence"])
        context["evidence"] = self._enrich_matrix_evidence(question, context["evidence"])
        sufficiency = assess_evidence_sufficiency(question, context["evidence"])
        sufficiency = self._with_claim_grounding(sufficiency, context["claims"])
        supplemental_retrieval = False
        if not sufficiency["sufficient"]:
            supplemental_top_k = max(top_k * 2, 10)
            supplemental = self.retriever.search(
                question,
                top_k=supplemental_top_k,
                document_id=document_id,
            )
            combined = {
                item["evidence_id"]: item
                for item in [*retrieval.evidence, *supplemental.evidence]
            }
            if subqueries:
                supplemental_clause_top_k = min(
                    supplemental_top_k,
                    max(top_k, 5),
                )
                for subquery in subqueries:
                    clause_result = self.retriever.search(
                        subquery,
                        top_k=supplemental_clause_top_k,
                        document_id=document_id,
                    )
                    for item in clause_result.evidence:
                        combined.setdefault(item["evidence_id"], item)
                retrieval.metadata["supplemental_clause_top_k"] = supplemental_clause_top_k
            expanded = self.retriever.expand(list(combined.values()))
            seed_ids = list(combined)
            expand_adjacent = getattr(self.retriever, "expand_adjacent", None)
            if enable_context_expansion and callable(expand_adjacent):
                expanded = expand_adjacent(expanded, seed_ids)
            if requested_pages and document_id is not None:
                expanded = [item for item in expanded if int(item.get("page") or 0) in requested_pages]
                page_ids = {item["evidence_id"] for item in expanded}
                seed_ids = [seed_id for seed_id in seed_ids if seed_id in page_ids]
            if metric_table:
                expanded = matching_table_evidence(question, expanded)
            context = self.reasoning.prepare_answer_context(expanded, seed_ids, claims or [])
            context["evidence"] = self._enrich_ownership_evidence(question, context["evidence"])
            context["evidence"] = self._enrich_matrix_evidence(question, context["evidence"])
            sufficiency = assess_evidence_sufficiency(question, context["evidence"])
            sufficiency = self._with_claim_grounding(sufficiency, context["claims"])
            supplemental_retrieval = True
            retrieval.metadata["supplemental_top_k"] = supplemental_top_k

        sufficiency["supplemental_retrieval"] = supplemental_retrieval
        visual_intent = bool(retrieval.metadata.get("visual_intent"))
        multiple_visual_targets = (
            visual_intent
            and getattr(self.multimodal_reasoner, "enabled", False)
            and LocalMultimodalReasoner.requires_multiple_targets(question)
        )
        recover_pair = None
        comparison_index = getattr(self.retriever, "indexer", None)
        if period_comparison(question) and comparison_index is not None and document_id:
            document = comparison_index.documents.get(document_id)
            pages = comparison_pages(question)
            if document and pages:
                by_id = {item["evidence_id"]: item for item in context["evidence"]}
                for item in comparison_index.elements.values():
                    if item.get("document_id") == document_id and item.get("page") in pages and item.get("type") == "table":
                        by_id.setdefault(item["evidence_id"], item)
                context["evidence"] = list(by_id.values())
            if document:
                recover_pair = lambda query, evidence, periods: recover_financial_pair(query, document, evidence, periods)
        structured_synthesis = synthesize(
            question,
            context["evidence"],
            document_id=document_id,
            document_title=(document or {}).get("title") or "",
            recover_pair=recover_pair,
        )
        if (structured_synthesis and structured_synthesis["reason"] == "missing_or_incompatible_operands"
                and recover_pair and not comparison_pages(question)):
            # Older indexes can rank a nearby paragraph above the table containing the exact row.
            candidates = {item["evidence_id"]: item for item in context["evidence"]}
            for item in comparison_index.elements.values():
                if item.get("document_id") == document_id and item.get("type") == "table":
                    candidates.setdefault(item["evidence_id"], item)
            tables = list(candidates.values())
            proof = synthesize(question, tables, document_id=document_id, recover_pair=recover_pair)
            if proof and proof["status"] == "supported":
                structured_synthesis = proof
                for identity in proof["answer_evidence_ids"]:
                    if all(item["evidence_id"] != identity for item in context["evidence"]):
                        context["evidence"].append(candidates[identity])
        caller_claims_supported = all(
            claim.get("status") == "supported"
            for claim in context["claims"]
        )
        structured_visual_deferable = False
        if structured_synthesis is not None:
            sufficiency["structured_synthesis"] = structured_synthesis["status"]
            if structured_synthesis["status"] != "supported":
                unsupported_requirements = [
                    requirement
                    for requirement in structured_synthesis.get("requirements", [])
                    if requirement.get("status") != "supported"
                ]
                structured_visual_deferable = bool(
                    visual_intent
                    and not ownership_request(question)
                    and caller_claims_supported
                    and unsupported_requirements
                    and all(
                        requirement.get("kind")
                        in {"growth", "percentage_point_difference"}
                        for requirement in unsupported_requirements
                    )
                )
                if structured_visual_deferable:
                    sufficiency["structured_synthesis_deferred_to_visual"] = True
                if not (structured_visual_deferable and sufficiency["sufficient"]):
                    missing = list(sufficiency.get("missing", []) or [])
                    for requirement in unsupported_requirements:
                        label = f"structured requirement {requirement.get('requirement_id')}"
                        if label not in missing:
                            missing.append(label)
                    sufficiency["sufficient"] = False
                    sufficiency["missing"] = missing

        if (
            structured_synthesis is not None
            and structured_synthesis["status"] == "supported"
            and caller_claims_supported
        ):
            # The conservative lexical assessor may miss operands distributed
            # across a financial table and adjacent narrative blocks. A fully
            # verified structured proof resolves those missing requirements.
            # Caller-supplied unsupported claims and incomplete proofs never
            # reach this branch, so they keep their refusal metadata.
            return self._structured_answer(question, structured_synthesis, context, sufficiency, retrieval.metadata)

        if periods and requires_consolidated_results(question):
            # Let retrieval recover candidates from old indexes, then refuse
            # if the consolidated scope still lacks a supported comparison.
            result = unsupported_answer(question, {
                "sufficient": False,
                "missing": ["hai giá trị cùng chỉ tiêu trong báo cáo kết quả kinh doanh hợp nhất"],
                "reason": "consolidated_comparison_unverified",
            })
            scope = "trong phạm vi trang được hỏi" if pages else "trong PDF đang mở"
            result["answer"] = f"Chưa xác minh được hai số liệu từ báo cáo kết quả kinh doanh hợp nhất {scope}."
            result["claims"] = context["claims"]
            return result

        chart_resolver = getattr(self.retriever, "resolve_chart_percentage", None)
        if (
            visual_intent
            and not multiple_visual_targets
            and document_id is not None
            and caller_claims_supported
            and callable(chart_resolver)
        ):
            chart_resolution = chart_resolver(
                document_id,
                question,
                context["evidence"],
            )
            if chart_resolution is not None:
                chart_evidence = chart_resolution.get("evidence")
                if chart_evidence:
                    page_number = int(
                        chart_resolution.get("page")
                        or chart_evidence.get("page")
                        or 0
                    )
                    proof = dict(chart_resolution.get("proof") or {})
                    sufficiency["deterministic_chart_resolution"] = "supported"
                    return {
                        "answer": str(chart_resolution.get("answer", "")).strip(),
                        "grounding_status": "grounded",
                        "pages": [page_number] if page_number > 0 else [],
                        "evidence": [chart_evidence],
                        "metadata": {
                            "query": question,
                            "generator": "chart-legend-resolver",
                            "answer_evidence_ids": [chart_evidence["evidence_id"]],
                            "evidence_sufficiency": sufficiency,
                            "chart_resolution": proof,
                            "retrieval": retrieval.metadata,
                        },
                        "claims": context["claims"],
                    }

        renderable_visual_pages = set(requested_pages)
        if not renderable_visual_pages:
            renderable_visual_pages = self._top_evidence_pages(context["evidence"])
        render_fn = getattr(self.retriever, "page_render_evidence", None)
        can_render_visual_evidence = bool(
            visual_intent
            and document_id is not None
            and callable(render_fn)
            and renderable_visual_pages
        )
        visual_can_resolve = (
            not metric_table and getattr(self.multimodal_reasoner, "enabled", False)
            and caller_claims_supported
            and (
                has_visual_evidence(context["evidence"])
                or structured_visual_deferable
                or can_render_visual_evidence
            )
        )
        comparison = period_comparison(question)
        if not sufficiency["sufficient"] and (not visual_can_resolve or comparison):
            answer = unsupported_answer(question, sufficiency)
            if comparison and caller_claims_supported and structured_synthesis is not None:
                if structured_synthesis["reason"] == "ambiguous_operands":
                    answer["answer"] = "Có nhiều bảng ghi các giá trị khác nhau. Hãy chỉ rõ bảng hoặc trang bạn muốn dùng để so sánh."
                else:
                    target, baseline = comparison
                    answer["answer"] = (
                        f"Chưa đủ căn cứ để tính mức thay đổi giữa năm {target} và {baseline}. "
                        "Cần hai giá trị cùng chỉ tiêu, cùng đơn vị và một giá trị năm gốc dương để tính tỷ lệ."
                    )
            answer["claims"] = context["claims"]
            if structured_synthesis is not None:
                answer["metadata"]["synthesis"] = {
                    key: structured_synthesis[key]
                    for key in (
                        "version",
                        "status",
                        "requirements",
                        "claims",
                        "facts",
                        "calculations",
                    )
                }
            answer["metadata"].update({"retrieval": retrieval.metadata})
            return answer
        if not sufficiency["sufficient"]:
            sufficiency["deferred_to_visual_reasoner"] = True

        answer = None
        multimodal_error = None
        multimodal_validation_rejection = None
        answer_evidence = self._verified_answer_evidence(
            context["evidence"],
            context["claims"],
        )
        if entity_percentage_request(question):
            complete_headers = getattr(self.retriever, "complete_table_column_headers", None)
            if callable(complete_headers):
                answer_evidence = complete_headers(answer_evidence)
        text_support = self._text_support_coverage(question, answer_evidence)
        structured_table_answer = (
            select_entity_percentage_cells(question, answer_evidence)
            or matrix_lookup(question, answer_evidence)[1]
            or select_percentage_point_difference(question, answer_evidence)
            or select_table_growth(question, answer_evidence)
            or select_year_cells(question, answer_evidence)
            or select_metric_row(question, answer_evidence)
        )
        if structured_table_answer is None:
            for subquery in subqueries:
                structured_table_answer = (
                    select_entity_percentage_cells(subquery, answer_evidence)
                    or select_percentage_point_difference(subquery, answer_evidence)
                    or select_table_growth(subquery, answer_evidence)
                    or select_year_cells(subquery, answer_evidence)
                    or select_metric_row(subquery, answer_evidence)
                )
                if structured_table_answer is not None:
                    break
        needs_visual_reasoning = (
            not metric_table and not ownership_request(question) and (visual_intent or text_support < 0.65)
        ) and (structured_table_answer is None or multiple_visual_targets)
        # Native PDF text can answer coordinated narrative questions even when
        # a page-render copy has low literal coverage due to paraphrasing.
        # Actual visual elements and quantitative requests still use the usual path.
        if (needs_visual_reasoning and not visual_intent and sufficiency["sufficient"]
                and coordinated_action_clauses(question)
                and not sufficiency["requested_years"] and not sufficiency["requested_units"]
                and not sufficiency["comparison_required"]
                and not any(item.get("type") in VISUAL_EVIDENCE_TYPES - {"page_image"}
                            for item in answer_evidence)):
            native_text = [item for item in answer_evidence if item.get("type") == "text"
                           and "pdf_native:block" in (item.get("source_provenance") or [])]
            compound = self.generator._compound_answer(question, native_text)
            if compound and not compound[4]:
                native_answer = self.generator.generate(question, native_text)
                if native_answer["grounding_status"] == "grounded" and native_answer["answer"] == compound[0]:
                    answer = native_answer
                    needs_visual_reasoning = False
        multimodal_evidence = answer_evidence
        visual_pages = set(requested_pages)
        if (
            needs_visual_reasoning
            and not visual_pages
            and visual_intent
            and (
                not has_visual_evidence(multimodal_evidence)
                or self._has_explicit_figure_reference(question)
            )
        ):
            visual_pages = self._top_evidence_pages(multimodal_evidence)
        if needs_visual_reasoning and visual_pages and document_id is not None:
            render_fn = getattr(self.retriever, "page_render_evidence", None)
            if callable(render_fn):
                page_renders = render_fn(document_id, visual_pages)
                focused_fn = getattr(self.retriever, "focused_render_evidence", None)
                focused_renders = (
                    focused_fn(
                        document_id,
                        multimodal_evidence,
                        visual_pages,
                        query=question,
                    )
                    if callable(focused_fn)
                    else []
                )
                existing = {item["evidence_id"] for item in multimodal_evidence}
                multimodal_evidence = [
                    *[item for item in focused_renders if item["evidence_id"] not in existing],
                    *[item for item in page_renders if item["evidence_id"] not in existing],
                    *multimodal_evidence,
                ]
        if (
            getattr(self.multimodal_reasoner, "enabled", False)
            and needs_visual_reasoning
            and has_visual_evidence(multimodal_evidence)
        ):
            try:
                candidate = self.multimodal_reasoner.generate(question, multimodal_evidence)
                if candidate:
                    multimodal_validation_rejection = self._multimodal_rejection_reason(
                        question,
                        candidate,
                        multimodal_evidence,
                    )
                    if multimodal_validation_rejection is None:
                        answer = candidate
                    elif multimodal_validation_rejection in {
                        "insufficient_evidence", "unverified_formula",
                    }:
                        # Textual sufficiency can be optimistic for an image:
                        # never replace a VLM refusal with an uncited guess.
                        sufficiency["sufficient"] = False
                        sufficiency["multimodal_refusal"] = True
            except Exception as exc:
                multimodal_error = str(exc)

        if not answer and multiple_visual_targets:
            # A single-target answer cannot satisfy an explicit visual comparison.
            sufficiency["sufficient"] = False
            sufficiency["multimodal_refusal"] = True
            if not multimodal_validation_rejection:
                multimodal_validation_rejection = "insufficient_evidence"

        if not answer and not sufficiency["sufficient"]:
            answer = unsupported_answer(question, sufficiency)
            if multimodal_error:
                answer["metadata"]["multimodal_fallback"] = multimodal_error
            if multimodal_validation_rejection:
                answer["metadata"]["multimodal_validation_rejection"] = (
                    multimodal_validation_rejection
                )
            answer["metadata"]["multimodal_text_support"] = round(text_support, 3)
            answer["claims"] = context["claims"]
            answer["metadata"].update({"retrieval": retrieval.metadata})
            return answer

        if not answer:
            answer = self.generator.generate(question, answer_evidence)
        if multimodal_error:
            answer["metadata"]["multimodal_fallback"] = multimodal_error
        if multimodal_validation_rejection:
            answer["metadata"]["multimodal_validation_rejection"] = (
                multimodal_validation_rejection
            )
        answer["metadata"]["multimodal_text_support"] = round(text_support, 3)
        answer["metadata"]["evidence_sufficiency"] = sufficiency
        answer["claims"] = context["claims"]
        answer["metadata"].update({"retrieval": retrieval.metadata})
        return answer
