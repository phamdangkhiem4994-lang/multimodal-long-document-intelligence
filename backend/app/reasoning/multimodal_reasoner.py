from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re
from typing import Any, Callable


VISUAL_EVIDENCE_TYPES = {
    "page_image",
    "chart",
    "figure",
    "image",
    "table",
    "formula",
    "diagram",
    "plot",
}


def has_visual_evidence(evidence: list[dict[str, Any]]) -> bool:
    return any(str(item.get("type", "")).lower() in VISUAL_EVIDENCE_TYPES for item in evidence)


class DisabledMultimodalReasoner:
    enabled = False
    provider = "none"
    model_name = "disabled"

    def generate(self, question: str, evidence: list[dict[str, Any]]) -> None:
        return None


class TransformersVLMBackend:
    """Lazy local-only Hugging Face VLM backend.

    Model weights are never fetched during inference. They must already exist in
    ``model_path`` (normally installed by ModelManager).
    """

    def __init__(self, model_path: str | Path, *, device: str = "auto") -> None:
        self.model_path = Path(model_path)
        self.requested_device = device
        self.device = device
        self.model_name = self.model_path.name
        self._processor = None
        self._model = None

    @staticmethod
    def choose_device(requested: str, *, cuda_available: bool) -> str:
        normalized = (requested or "auto").strip().lower()
        if normalized == "auto":
            return "cuda" if cuda_available else "cpu"
        return requested

    @staticmethod
    def move_inputs(inputs: Any, *, device: str, dtype: Any = None):
        if hasattr(inputs, "items"):
            moved = {}
            for key, value in inputs.items():
                if not hasattr(value, "to"):
                    moved[key] = value
                    continue
                is_floating = bool(
                    hasattr(value, "is_floating_point") and value.is_floating_point()
                )
                if dtype is not None and is_floating:
                    moved[key] = value.to(device=device, dtype=dtype)
                else:
                    moved[key] = value.to(device=device)
            return moved
        if hasattr(inputs, "to"):
            return inputs.to(device)
        return inputs

    @staticmethod
    def normalize_generation_token_ids(processor: Any, model: Any) -> dict[str, int]:
        """Use tokenizer ids for generation and mirror them onto model configs.

        Some SmolVLM checkpoints carry a stale top-level ``pad_token_id`` even
        though the tokenizer/text config use the correct value. Generation must
        follow the tokenizer because that is the vocabulary actually decoded.
        """
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None:
            return {}

        try:
            vocab_size = len(tokenizer)
        except TypeError:
            vocab_size = None

        token_ids: dict[str, int] = {}
        for name in ("pad_token_id", "eos_token_id"):
            value = getattr(tokenizer, name, None)
            if not isinstance(value, int):
                continue
            if vocab_size is not None and not 0 <= value < vocab_size:
                continue
            token_ids[name] = value

        configs = [
            getattr(model, "config", None),
            getattr(getattr(model, "config", None), "text_config", None),
            getattr(model, "generation_config", None),
        ]
        for config in configs:
            if config is None:
                continue
            for name, value in token_ids.items():
                setattr(config, name, value)
        return token_ids

    @staticmethod
    def _is_comparison(question: str) -> bool:
        return bool(re.search(
            r"\b(?:so sánh|so với|chênh lệch|khác nhau|xu hướng|compare|versus|difference|trend)\b",
            question.casefold(),
        ))

    @staticmethod
    def focused_instruction(question: str) -> str:
        normalized = question.casefold()
        if TransformersVLMBackend._is_comparison(question):
            return (
                "Compare the requested evidence in the supplied images and text. "
                "Explain the differences or trends in Vietnamese, citing visible values and units "
                "where applicable. Do not infer missing values."
            )
        if any(term in normalized for term in ("công thức", "formula", "phương trình", "equation")):
            return (
                "Read the document image carefully. Return only the exact mathematical "
                "formula requested. Do not copy headings, instructions, or surrounding text."
            )
        if any(
            term in normalized
            for term in (
                "bao nhiêu",
                "phần trăm",
                "percent",
                "%",
                "tỷ vnđ",
                "tỷ vnd",
                "tỷ đồng",
            )
        ):
            return (
                "Read the chart or table in the image carefully. Find the exact label asked "
                "in the question and return only its requested numeric value(s), including "
                "the unit or %. Ignore page titles and headers."
            )
        return (
            "Read the document image carefully and answer the question directly in Vietnamese. "
            "Use only the supplied evidence and do not copy page headings or instructions."
        )

    @staticmethod
    def generation_budget(question: str, max_new_tokens: int) -> int:
        normalized = question.casefold()
        if TransformersVLMBackend._is_comparison(question):
            return max_new_tokens
        focused = any(
            term in normalized
            for term in (
                "công thức",
                "formula",
                "phương trình",
                "equation",
                "bao nhiêu",
                "phần trăm",
                "percent",
                "%",
            )
        )
        return min(max_new_tokens, 64) if focused else max_new_tokens

    def _load(self):
        if self._processor is not None and self._model is not None:
            return self._processor, self._model
        if not self.model_path.is_dir():
            raise RuntimeError(f"VLM chưa được cài ở {self.model_path}")

        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Thiếu dependency VLM. Cài nhóm dependency ML trước khi dùng VLM local."
            ) from exc

        self.device = self.choose_device(
            self.requested_device,
            cuda_available=bool(torch.cuda.is_available()),
        )
        processor = AutoProcessor.from_pretrained(
            str(self.model_path),
            local_files_only=True,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            torch_dtype="auto",
        )
        self.normalize_generation_token_ids(processor, model)
        if self.device and self.device != "cpu":
            try:
                model = model.to(self.device)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                self.device = "cpu"
                model = model.to("cpu")
                if hasattr(torch.cuda, "empty_cache"):
                    torch.cuda.empty_cache()
        model.eval()
        self._processor = processor
        self._model = model
        return processor, model

    @staticmethod
    def _decode_images(images: list[bytes]):
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Thiếu Pillow để đọc crop ảnh cho VLM.") from exc

        decoded = []
        for payload in images:
            image = Image.open(BytesIO(payload))
            image.load()
            decoded.append(image.convert("RGB"))
        return decoded

    def generate(
        self,
        *,
        question: str,
        context: str,
        images: list[bytes],
        max_new_tokens: int,
    ) -> str:
        import torch

        processor, model = self._load()
        decoded_images = self._decode_images(images)
        task_instruction = self.focused_instruction(question)
        compact_context = context[:2400]
        instruction = (
            f"{task_instruction}\n"
            "If the supplied evidence does not support the requested answer, reply exactly: Chưa đủ bằng chứng.\n"
            f"Question: {question}\n"
            f"Optional OCR/text evidence:\n{compact_context}\n"
            "Answer:"
        )
        content = [{"type": "image", "image": image} for image in decoded_images]
        content.append({"type": "text", "text": instruction})
        messages = [{"role": "user", "content": content}]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"text_kwargs": {"padding": False}},
        )
        inputs = self.move_inputs(
            inputs,
            device=self.device,
            dtype=getattr(model, "dtype", None),
        )

        input_length = int(inputs["input_ids"].shape[-1])
        generation_kwargs = {
            "do_sample": False,
            "max_new_tokens": self.generation_budget(question, max_new_tokens),
            "repetition_penalty": 1.05,
        }
        generation_kwargs.update(self.normalize_generation_token_ids(processor, model))
        with torch.inference_mode():
            generated = model.generate(**inputs, **generation_kwargs)
        generated = generated[:, input_length:]
        return processor.batch_decode(generated, skip_special_tokens=True)[0].strip()


class LocalMultimodalReasoner:
    enabled = True
    provider = "transformers"

    def __init__(
        self,
        backend: Any,
        *,
        image_loader: Callable[[dict[str, Any]], bytes | None],
        max_images: int = 2,
        max_new_tokens: int = 256,
    ) -> None:
        self.backend = backend
        self.image_loader = image_loader
        self.max_images = max(1, int(max_images))
        self.max_new_tokens = max(32, int(max_new_tokens))
        self.model_name = getattr(backend, "model_name", backend.__class__.__name__)

    @staticmethod
    def _context(evidence: list[dict[str, Any]]) -> str:
        lines = []
        for item in evidence[:8]:
            page = item.get("page", "?")
            evidence_type = item.get("type", "unknown")
            text = (item.get("content") or item.get("caption") or "").strip()
            if len(text) > 900:
                text = text[:900] + "…"
            if text:
                lines.append(f"[Trang {page} - {evidence_type}] {text}")
        return "\n".join(lines)

    @staticmethod
    def _requested_visual_refs(question: str) -> set[tuple[str, int]]:
        refs: set[tuple[str, int]] = set()
        patterns = (
            ("figure", r"\b(?:hình|figure|fig\.?)\s*(\d+)\b"),
            ("table", r"\b(?:bảng|table)\s*(\d+)\b"),
        )
        normalized = question.casefold()
        for kind, pattern in patterns:
            for match in re.finditer(pattern, normalized):
                refs.add((kind, int(match.group(1))))
        return refs

    @staticmethod
    def _requested_pages(question: str) -> set[int]:
        return {
            int(match.group(1))
            for match in re.finditer(r"\b(?:trang|page)\s*(\d+)\b", question.casefold())
        }

    @classmethod
    def requires_multiple_targets(cls, question: str) -> bool:
        return len(cls._requested_visual_refs(question)) > 1 or len(cls._requested_pages(question)) > 1

    @staticmethod
    def _caption_ref(item: dict[str, Any]) -> tuple[str, int] | None:
        if str(item.get("type", "")).lower() == "page_image":
            return None
        label = str(item.get("caption") or item.get("content") or "")
        match = re.match(r"\s*(hình|figure|fig\.?|bảng|table)\s*(\d+)\b", label.casefold())
        if not match:
            return None
        kind = "table" if match.group(1) in {"bảng", "table"} else "figure"
        return kind, int(match.group(2))

    @classmethod
    def _comparison_groups(cls, question: str, visual_items: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        refs = cls._requested_visual_refs(question)
        pages = cls._requested_pages(question)
        ranked = sorted(visual_items, key=lambda item: cls._visual_rank(question, item), reverse=True)
        if len(refs) > 1:
            return [[item for item in ranked if cls._caption_ref(item) == ref] for ref in sorted(refs)]
        if len(pages) > 1:
            return [[item for item in ranked if item.get("page") == page] for page in sorted(pages)]
        return []

    @staticmethod
    def _is_formula_query(question: str) -> bool:
        normalized = question.casefold()
        return any(
            term in normalized
            for term in ("công thức", "formula", "phương trình", "equation")
        )

    @staticmethod
    def _visual_type_affinity(question: str, evidence_type: str) -> int:
        normalized = question.casefold()
        if any(term in normalized for term in ("công thức", "formula", "phương trình", "equation")):
            return int(evidence_type == "formula")
        if any(term in normalized for term in ("biểu đồ", "chart", "plot")):
            return int(evidence_type in {"chart", "plot"})
        if any(term in normalized for term in ("hình", "figure", "diagram", "sơ đồ")):
            return int(evidence_type in {"figure", "diagram", "image"})
        if any(term in normalized for term in ("bảng", "table")):
            return int(evidence_type == "table")
        return 0

    @classmethod
    def _visual_rank(cls, question: str, item: dict[str, Any]) -> tuple[int, int, int, int, float]:
        evidence_type = str(item.get("type", "")).lower()
        item_text = f"{item.get('caption', '')} {item.get('content', '')}".casefold()

        explicit_ref_match = 0
        for kind, number in cls._requested_visual_refs(question):
            if kind == "figure":
                pattern = rf"\b(?:hình|figure|fig\.?)\s*{number}\b"
            else:
                pattern = rf"\b(?:bảng|table)\s*{number}\b"
            if re.search(pattern, item_text):
                explicit_ref_match = 1
                break

        page = item.get("page")
        requested_page_match = int(
            isinstance(page, int) and page in cls._requested_pages(question)
        )
        type_affinity = cls._visual_type_affinity(question, evidence_type)
        focused_visual = int(evidence_type != "page_image" and bool(item.get("bbox")))
        try:
            retrieval_score = float(item.get("score") or 0.0)
        except (TypeError, ValueError):
            retrieval_score = 0.0
        return (
            explicit_ref_match,
            requested_page_match,
            type_affinity,
            focused_visual,
            retrieval_score,
        )

    @classmethod
    def _select_visual_items(
        cls,
        question: str,
        visual_items: list[dict[str, Any]],
        max_images: int,
    ) -> list[dict[str, Any]]:
        focused_items = [
            item for item in visual_items if str(item.get("type", "")).lower() != "page_image"
        ]
        page_renders = [
            item for item in visual_items if str(item.get("type", "")).lower() == "page_image"
        ]
        if not focused_items:
            return page_renders[:max_images]

        ranked_focused = sorted(
            focused_items,
            key=lambda item: cls._visual_rank(question, item),
            reverse=True,
        )
        requested_figures = {
            number
            for kind, number in cls._requested_visual_refs(question)
            if kind == "figure"
        }
        if (
            len(requested_figures) == 1
            and ranked_focused
            and cls._visual_rank(question, ranked_focused[0])[0]
        ):
            return [ranked_focused[0]]
        if (
            cls._is_formula_query(question)
            and ranked_focused
            and "formula_label_anchor" in (ranked_focused[0].get("provenance") or [])
        ):
            return [ranked_focused[0]]
        selected = [ranked_focused[0]]
        if len(selected) >= max_images:
            return selected

        primary_page = ranked_focused[0].get("page")
        same_page_renders = [item for item in page_renders if item.get("page") == primary_page]
        remaining = [
            *same_page_renders,
            *ranked_focused[1:],
            *[item for item in page_renders if item.get("page") != primary_page],
        ]
        selected.extend(remaining[: max_images - len(selected)])
        return selected

    def generate(self, question: str, evidence: list[dict[str, Any]]) -> dict[str, Any] | None:
        images: list[bytes] = []
        rendered_items: list[dict[str, Any]] = []
        visual_items = [
            item
            for item in evidence
            if str(item.get("type", "")).lower() in VISUAL_EVIDENCE_TYPES
        ]
        groups = self._comparison_groups(question, visual_items)
        if groups:
            # Reserve one image per explicit target before considering redundant crops.
            if len(groups) <= self.max_images:
                for group in groups:
                    for item in group:
                        payload = self.image_loader(item)
                        if payload:
                            images.append(payload)
                            rendered_items.append(item)
                            break
            requested_pages = self._requested_pages(question)
            if len(images) != len(groups) or (
                len(requested_pages) > 1
                and not requested_pages.issubset({item.get("page") for item in rendered_items})
            ):
                return {
                    "answer": "Chưa đủ bằng chứng.",
                    "grounding_status": "unsupported",
                    "reasoning_type": "multimodal",
                    "pages": [],
                    "evidence": [],
                    "metadata": {"generator": "local-vlm", "image_count": len(images),
                                 "answer_evidence_ids": [], "missing_visual_targets": True},
                }
        else:
            selected_items = self._select_visual_items(question, visual_items, self.max_images)
            for item in selected_items:
                payload = self.image_loader(item)
                if payload:
                    images.append(payload)
                    rendered_items.append(item)

        if not images:
            return None

        explicit_figure_target = any(
            kind == "figure" for kind, _ in self._requested_visual_refs(question)
        ) and bool(rendered_items) and bool(self._visual_rank(question, rendered_items[0])[0])
        focused_formula_target = (
            self._is_formula_query(question)
            and bool(rendered_items)
            and "formula_label_anchor" in (rendered_items[0].get("provenance") or [])
        )
        rendered_pages = {(item.get("document_id"), item.get("page")) for item in rendered_items}
        normalized = question.casefold()
        single_chart_percentage = (
            len(rendered_pages) == 1
            and len(self._requested_pages(question)) <= 1
            and any(term in normalized for term in ("biểu đồ", "chart", "plot"))
            and any(term in normalized for term in ("phần trăm", "percent", "%"))
            and not re.search(r"\b(?:và|and|so sánh|so với|compare|versus|between|chênh lệch)\b", normalized)
        )
        context_items = evidence
        if groups:
            context_items = [item for item in evidence if item in rendered_items or (
                str(item.get("type", "")).lower() not in VISUAL_EVIDENCE_TYPES
                and (item.get("document_id"), item.get("page")) in rendered_pages
            )]
        elif explicit_figure_target or focused_formula_target:
            context_items = []
        elif single_chart_percentage:
            context_items = [
                item for item in evidence
                if (item.get("document_id"), item.get("page")) in rendered_pages
            ]
        context_items = [
            item for item in context_items[:8]
            if (item.get("content") or item.get("caption") or "").strip()
        ]
        context = ""
        if groups:
            context = "\n".join(
                f"Image {index}: page {item.get('page', '?')} — {str(item.get('caption') or item.get('type', ''))[:100]}"
                for index, item in enumerate(rendered_items, 1)
            )
        included_context = []
        for item in context_items:
            line = self._context([item])
            combined = f"{context}\n{line}" if context else line
            if len(combined) > 2400:
                break
            context = combined
            included_context.append(item)

        answer = self.backend.generate(
            question=question,
            context=context,
            images=images,
            max_new_tokens=self.max_new_tokens,
        ).strip()
        if not answer:
            return None

        # Cite only evidence actually supplied to the model as image or text.
        cited_evidence = [
            item for item in evidence if item in rendered_items or item in included_context
        ]
        pages = sorted({item.get("page") for item in cited_evidence if item.get("page") is not None})
        return {
            "answer": answer,
            "grounding_status": "grounded" if cited_evidence else "unsupported",
            "reasoning_type": "multimodal",
            "pages": pages,
            "evidence": cited_evidence,
            "metadata": {
                "query": question,
                "generator": "local-vlm",
                "vlm_model": self.model_name,
                "vlm_device": getattr(self.backend, "device", None),
                "image_count": len(images),
                "answer_evidence_ids": [
                    item["evidence_id"] for item in cited_evidence if item.get("evidence_id")
                ],
            },
        }


def create_multimodal_reasoner(
    provider: str,
    *,
    model_path: str | Path | None,
    device: str,
    image_loader: Callable[[dict[str, Any]], bytes | None],
    max_images: int = 2,
    max_new_tokens: int = 256,
):
    normalized = (provider or "none").lower()
    if normalized in {"none", "disabled", "extractive"}:
        return DisabledMultimodalReasoner()
    if normalized in {"transformers", "local-vlm", "auto"}:
        if model_path is None:
            return DisabledMultimodalReasoner()
        backend = TransformersVLMBackend(model_path, device=device)
        return LocalMultimodalReasoner(
            backend,
            image_loader=image_loader,
            max_images=max_images,
            max_new_tokens=max_new_tokens,
        )
    raise ValueError(f"Unsupported VLM provider: {provider}")
