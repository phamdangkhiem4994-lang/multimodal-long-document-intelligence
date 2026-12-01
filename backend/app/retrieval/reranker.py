from __future__ import annotations

import re
import gc
from pathlib import Path
from typing import Any, Callable

import numpy as np
from app.reasoning.answer_selection import selection_bonus


def resolve_reranker_device(requested: str) -> str:
    """Use CUDA automatically only when a desktop-class GPU has safe headroom."""
    normalized = (requested or "auto").strip().lower()
    if normalized != "auto":
        return normalized

    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        free_bytes, total_bytes = torch.cuda.mem_get_info()
    except Exception:
        return "cpu"

    minimum_total_bytes = 8 * 1024**3
    minimum_free_bytes = 2 * 1024**3
    if total_bytes >= minimum_total_bytes and free_bytes >= minimum_free_bytes:
        return "cuda"
    return "cpu"


class CandidateReranker:
    """Lightweight offline reranker used before an optional model reranker."""

    _CHAPTER_SCOPE_WEIGHT = 0.25
    _CHAPTER_PATTERN = re.compile(r"\b(?:chương|chapter)\s+(\d+)\b(?![.\-]\d)", re.IGNORECASE)

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"\w+", text.lower()))

    @staticmethod
    def _candidate_text(candidate: dict) -> str:
        context = [
            str(value).strip()
            for value in candidate.get("context_path", [])
            if str(value).strip()
        ]
        content = str(candidate.get("content", "")).strip()
        if content:
            context.append(content)
        caption = str(candidate.get("caption", "")).strip()
        if caption and caption != content:
            context.append(caption)
        return "\n".join(context)

    @staticmethod
    def _requested_numbers(query: str) -> set[int]:
        matches = re.findall(
            r"\b(?:số|câu(?:\s+hỏi)?|mục|bài)\s*(\d{1,3})\b(?![-‑–‐]\s*hop)",
            query.lower(),
        )
        return {int(value) for value in matches}

    @classmethod
    def _number_match(cls, query: str, candidate: dict) -> float:
        requested = cls._requested_numbers(query)
        item_number = candidate.get("item_number")
        if not requested or item_number is None:
            return 0.0
        return 1.0 if int(item_number) in requested else 0.0

    @classmethod
    def _context_label_match(cls, query: str, candidate: dict) -> float:
        context_path = candidate.get("context_path") or []
        if not context_path:
            return 0.0
        label_tokens = cls._tokens(str(context_path[-1]))
        if not label_tokens:
            return 0.0
        query_tokens = cls._tokens(query)
        return len(query_tokens & label_tokens) / len(label_tokens)

    @classmethod
    def _content_exact_match(cls, query: str, candidate: dict) -> float:
        query_tokens = cls._tokens(query)
        if not query_tokens:
            return 0.0
        content = str(candidate.get("content", ""))
        caption = str(candidate.get("caption", ""))
        content_tokens = cls._tokens(f"{content}\n{caption}")
        return len(query_tokens & content_tokens) / len(query_tokens)

    @staticmethod
    def _asks_for_empirical_comparison(query: str) -> bool:
        lowered = query.lower()
        evidence_terms = (
            "kết quả", "thực nghiệm", "đo đạc", "hỗ trợ", "chứng minh",
            "result", "experimental", "experiment", "evidence", "measured",
        )
        comparison_terms = (
            "so với", "trong khi", "baseline", "đường cơ sở", "khắc phục",
            "hạn chế", "cải thiện", "cao hơn", "thấp hơn", "tốt hơn",
            "versus", " vs ", "compared", "improve", "limitation",
        )
        return (
            any(term in lowered for term in evidence_terms)
            and any(term in lowered for term in comparison_terms)
        )

    @classmethod
    def _explicit_comparison_bonus(cls, query: str, candidate: dict) -> float:
        if not cls._asks_for_empirical_comparison(query):
            return 0.0
        text = cls._candidate_text(candidate).lower()
        percentage = r"\d+(?:[.,]\d+)?\s*%"
        direct_pair = re.search(
            rf"{percentage}.{{0,180}}?(?:trong khi|so với|versus|\bvs\.?\b|compared (?:with|to)).{{0,180}}?{percentage}",
            text,
            flags=re.DOTALL,
        )
        return 0.36 if direct_pair else 0.0

    @classmethod
    def _module_inventory_bonus(cls, query: str, candidate: dict) -> float:
        """Prioritize a cited, explicit module inventory for inventory questions.

        A narrative with many query words is not necessarily an answer to a
        "which modules" question. Require an inventory header and at least
        two sequential numbered entries, not merely incidental list items.
        """
        question = re.sub(r"\s+", " ", query.casefold())
        if not (re.search(r"\b(?:modules?|components?|mô[-\s]?đun)\b", question)
                and any(word in question for word in (
                    "nào", "những", "gồm", "liệt kê", "which", "what", "list", "include"
                ))):
            return 0.0
        content = re.sub(r"\s+", " ", str(candidate.get("content") or "")).casefold()
        header = re.search(
            r"\b(?:modules?|components?|mô[-\s]?đun)\b(?:\s+\w+){0,3}\s*:", content
        )
        if not header:
            return 0.0
        numbered = [int(n) for n in re.findall(r"\((\d{1,2})\)", content[header.end():])]
        if len(numbered) < 2 or numbered[:2] != [1, 2]:
            return 0.0
        return 0.75

    @staticmethod
    def _is_structural_query(query: str) -> bool:
        lowered = query.lower()
        return any(
            phrase in lowered
            for phrase in (
                "phần ",
                "mục ",
                "mục nào",
                "câu hỏi",
                "chương ",
                "section ",
                "which section",
                "which item",
            )
        )

    @staticmethod
    def _is_visual_query(query: str) -> bool:
        lowered = query.lower()
        # A knowledge graph is a retrieval method, not necessarily an image.
        # Keep explicit figure/chart requests even when they discuss a KG.
        lowered = re.sub(r"\bđồ thị\s+tri thức\b|\bknowledge\s+graph\b", "", lowered)
        if any(term in lowered for term in ("tra cứu", "truy xuất", "keyword search", "retrieval")):
            lowered = lowered.replace("đồ thị", "")
        return any(
            phrase in lowered
            for phrase in (
                "hình",
                "ảnh",
                "biểu đồ",
                "đồ thị",
                "sơ đồ",
                "bảng",
                "figure",
                "chart",
                "plot",
                "table",
                "visual",
                "công thức",
                "formula",
                "phương trình",
                "equation",
            )
        )

    @staticmethod
    def _visual_type(candidate: dict) -> float:
        return 1.0 if str(candidate.get("type", "")).lower() in {
            "chart", "figure", "image", "table", "formula", "diagram", "plot"
        } else 0.0

    @staticmethod
    def _is_chart_query(query: str) -> bool:
        lowered = query.casefold()
        lowered = re.sub(r"\bđồ thị\s+tri thức\b|\bknowledge\s+graph\b", "", lowered)
        if re.search(r"\b(?:biểu\s+đồ|đồ\s+thị|charts?|graphs?|plots?)\b", lowered):
            return True
        return (len(set(re.findall(r"\b(?:19|20)\d{2}\b", lowered))) >= 2
                and bool(re.search(r"\b(?:xu\s+hướng|trend)\b", lowered)))

    @classmethod
    def _requested_granularity(cls, query: str) -> str | None:
        lowered = query.lower()
        if any(
            phrase in lowered
            for phrase in (
                "mục nào",
                "câu nào",
                "which item",
                "which question",
            )
        ):
            return "item"
        if cls._requested_numbers(query):
            return "item"
        return None

    @classmethod
    def _granularity_match(cls, query: str, candidate: dict) -> float:
        requested = cls._requested_granularity(query)
        if requested is None:
            return 0.0
        return 1.0 if candidate.get("level") == requested else 0.0

    @classmethod
    def _chapter_scope_match(cls, query: str, candidate: dict) -> float:
        """Distinguish repeated item labels using an explicitly requested chapter."""
        if cls._requested_granularity(query) != "item":
            return 0.0
        requested = {int(number) for number in cls._CHAPTER_PATTERN.findall(query)}
        if len(requested) != 1:
            return 0.0

        chapters = set()
        for label in candidate.get("context_path") or []:
            match = cls._CHAPTER_PATTERN.match(str(label).strip())
            if match:
                chapters.add(int(match.group(1)))
        if len(chapters) != 1:
            return 0.0
        return 1.0 if chapters == requested else -1.0

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        query_tokens = self._tokens(query)
        structural_query = self._is_structural_query(query)
        visual_query = self._is_visual_query(query)
        requested_granularity = self._requested_granularity(query)
        ranked = []
        for candidate in candidates:
            content_tokens = self._tokens(self._candidate_text(candidate))
            exact = len(query_tokens & content_tokens) / max(len(query_tokens), 1)
            hierarchy = 1.0 if candidate.get("section_id") else 0.0
            number_match = self._number_match(query, candidate)
            context_label_match = self._context_label_match(query, candidate)
            content_exact_match = self._content_exact_match(query, candidate)
            granularity_match = self._granularity_match(query, candidate)
            item_level = 1.0 if candidate.get("level") == "item" else 0.0
            visual_type = self._visual_type(candidate)
            components = dict(candidate.get("component_scores", {}))
            visual_score = float(components.get("visual", 0.0))
            components.update(
                {
                    "exact_match": exact,
                    "hierarchy": hierarchy,
                    "number_match": number_match,
                    "context_label_match": context_label_match,
                    "content_exact_match": content_exact_match,
                    "granularity_match": granularity_match,
                    "item_level": item_level,
                    "visual_type": visual_type,
                }
            )
            fusion = float(components.get("fusion", 0.0))
            if requested_granularity == "item":
                score = (
                    0.45 * fusion
                    + 0.20 * context_label_match
                    + 0.15 * content_exact_match
                    + 0.15 * granularity_match
                    + 0.04 * number_match
                    + 0.01 * item_level
                )
            elif structural_query:
                score = (
                    0.50 * fusion
                    + 0.20 * context_label_match
                    + 0.15 * content_exact_match
                    + 0.10 * exact
                    + 0.04 * number_match
                    + 0.01 * item_level
                )
            elif visual_query:
                score = (
                    0.45 * fusion
                    + 0.25 * visual_score
                    + 0.15 * content_exact_match
                    + 0.10 * exact
                    + 0.05 * visual_type
                )
            else:
                score = (
                    0.65 * fusion
                    + 0.20 * content_exact_match
                    + 0.10 * exact
                    + 0.04 * number_match
                    + 0.01 * item_level
                )
            answer_selection = selection_bonus(query, candidate, retrieval=True)
            components['answer_selection'] = answer_selection
            comparison_bonus = self._explicit_comparison_bonus(query, candidate)
            components["explicit_comparison"] = comparison_bonus
            module_inventory_bonus = self._module_inventory_bonus(query, candidate)
            components["module_inventory"] = module_inventory_bonus
            chapter_scope = self._chapter_scope_match(query, candidate)
            components["chapter_scope"] = chapter_scope
            score += answer_selection + comparison_bonus + module_inventory_bonus
            score += self._CHAPTER_SCOPE_WEIGHT * chapter_scope
            score += 0.65 * float(components.get("chart_topic", 0.0))
            score += 2.0 * float(components.get("matrix_cell", 0.0))
            # A complete enumerated answer beats isolated mentions of a topic.
            if (re.search(r"\b(?:ba|3)\s+(?:lĩnh vực|trụ cột)\b", query.casefold())
                    and any(word in query.casefold() for word in ("trọng tâm", "chính", "trụ cột"))
                    and re.search(r"\bba\s+trụ\s+cột\s+chính\s*:", self._candidate_text(candidate).casefold())):
                score += 2.5
            for metric in ("lợi nhuận sau thuế", "lợi nhuận trước thuế", "doanh thu thuần"):
                if (metric in query.casefold()
                        and re.match(rf"^{re.escape(metric)}\s*\n\s*[-+]?\d", str(candidate.get("content") or "").casefold())):
                    score += 1.0
                    break
            ranked.append({**candidate, "score": score, "component_scores": components})
        ranked.sort(key=lambda item: (-item["score"], item["evidence_id"]))
        return ranked[:top_k]


class CrossEncoderReranker:
    """Offline CrossEncoder reranker with a lightweight heuristic fallback."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        batch_size: int = 4,
        fallback: CandidateReranker | None = None,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.requested_device = (device or "auto").strip().lower()
        self.device = resolve_reranker_device(self.requested_device)
        self.device_fallback_reason: str | None = None
        self.batch_size = max(int(batch_size), 1)
        self.fallback = fallback or CandidateReranker()
        self._model_factory = model_factory
        self._model = None
        self.mode = "cross-encoder"
        if model_factory is None and not self.model_path.exists():
            raise FileNotFoundError(f"Local reranker model not found: {self.model_path}")

    def _load(self):
        if self._model is None:
            factory = self._model_factory
            if factory is None:
                from sentence_transformers import CrossEncoder

                factory = CrossEncoder
            self._model = factory(
                str(self.model_path),
                device=self.device,
                local_files_only=True,
                trust_remote_code=False,
            )
        return self._model

    @staticmethod
    def _normalize(scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=float).reshape(-1)
        if scores.size == 0:
            return scores
        clipped = np.clip(scores, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    @staticmethod
    def _is_cuda_oom(error: Exception) -> bool:
        message = str(error).casefold()
        return "out of memory" in message or "cublas_status_alloc_failed" in message

    def _predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        options = {
            "batch_size": self.batch_size,
            "show_progress_bar": False,
            "convert_to_numpy": True,
        }
        try:
            return self._load().predict(pairs, **options)
        except Exception as error:
            if not self.device.startswith("cuda") or not self._is_cuda_oom(error):
                raise

            error.__traceback__ = None
            self._model = None
            gc.collect()
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass

            self.device = "cpu"
            self.device_fallback_reason = "cuda_out_of_memory"
            return self._load().predict(pairs, **options)

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not candidates:
            self.mode = "cross-encoder"
            return []
        try:
            pairs = [(query, self.fallback._candidate_text(item)) for item in candidates]
            raw_scores = self._predict(pairs)
            normalized = self._normalize(raw_scores)
        except Exception:
            self.mode = "heuristic-fallback"
            return self.fallback.rerank(query, candidates, top_k)

        self.mode = "cross-encoder"
        ranked = []
        for candidate, model_score in zip(candidates, normalized, strict=True):
            components = dict(candidate.get("component_scores", {}))
            components["cross_encoder"] = float(model_score)
            number_match = self.fallback._number_match(query, candidate)
            context_label_match = self.fallback._context_label_match(query, candidate)
            content_exact_match = self.fallback._content_exact_match(query, candidate)
            granularity_match = self.fallback._granularity_match(query, candidate)
            item_level = 1.0 if candidate.get("level") == "item" else 0.0
            structural_query = self.fallback._is_structural_query(query)
            components["number_match"] = number_match
            components["context_label_match"] = context_label_match
            components["content_exact_match"] = content_exact_match
            components["granularity_match"] = granularity_match
            components["item_level"] = item_level
            visual_type = self.fallback._visual_type(candidate)
            visual_score = float(components.get("visual", 0.0))
            components["visual_type"] = visual_type
            if structural_query:
                context_weight = 0.24 if granularity_match or self.fallback._requested_granularity(query) else 0.30
                score = (
                    0.40 * float(model_score)
                    + 0.15 * float(components.get("fusion", 0.0))
                    + context_weight * context_label_match
                    + 0.10 * content_exact_match
                    + 0.04 * number_match
                    + 0.01 * item_level
                    + 0.06 * granularity_match
                )
            elif self.fallback._is_visual_query(query):
                score = (
                    0.30 * float(model_score)
                    + 0.25 * float(components.get("fusion", 0.0))
                    + 0.30 * visual_score
                    + 0.10 * content_exact_match
                    + 0.05 * visual_type
                )
            else:
                score = (
                    0.50 * float(model_score)
                    + 0.15 * float(components.get("fusion", 0.0))
                    + 0.20 * context_label_match
                    + 0.10 * content_exact_match
                    + 0.04 * number_match
                    + 0.01 * item_level
                )
            answer_selection = selection_bonus(query, candidate, retrieval=True)
            components['answer_selection'] = answer_selection
            comparison_bonus = self.fallback._explicit_comparison_bonus(query, candidate)
            components["explicit_comparison"] = comparison_bonus
            module_inventory_bonus = self.fallback._module_inventory_bonus(query, candidate)
            components["module_inventory"] = module_inventory_bonus
            chapter_scope = self.fallback._chapter_scope_match(query, candidate)
            components["chapter_scope"] = chapter_scope
            score += answer_selection + comparison_bonus + module_inventory_bonus
            score += self.fallback._CHAPTER_SCOPE_WEIGHT * chapter_scope
            score += 0.65 * float(components.get("chart_topic", 0.0))
            score += 2.0 * float(components.get("matrix_cell", 0.0))
            ranked.append({**candidate, "score": score, "component_scores": components})
        ranked.sort(key=lambda item: (-item["score"], item["evidence_id"]))
        return ranked[:top_k]


def create_reranker(
    provider: str,
    *,
    model_path: str | Path | None = None,
    device: str = "auto",
    batch_size: int = 4,
):
    normalized = provider.strip().lower()
    if normalized == "auto":
        if model_path is None or not Path(model_path).exists():
            return CandidateReranker()
        return CrossEncoderReranker(
            model_path,
            device=device,
            batch_size=batch_size,
        )
    if normalized in {"heuristic", "lightweight", "default"}:
        return CandidateReranker()
    if normalized in {"cross-encoder", "cross_encoder", "sentence-transformers"}:
        if model_path is None:
            raise ValueError("MLDI_RERANKER_MODEL must point to a local model directory")
        return CrossEncoderReranker(
            model_path,
            device=device,
            batch_size=batch_size,
        )
    raise ValueError(f"Unsupported reranker provider: {provider}")
