from __future__ import annotations

from io import BytesIO
from pathlib import Path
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
        tokenizer = getattr(processor, "tokenizer", None)
        generation_config = getattr(model, "generation_config", None)
        if tokenizer is not None and generation_config is not None:
            generation_config.pad_token_id = tokenizer.pad_token_id
            generation_config.eos_token_id = tokenizer.eos_token_id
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
        instruction = (
            "Hãy đọc ảnh tài liệu và bằng chứng văn bản bên dưới để trả lời câu hỏi. "
            "Chỉ dùng thông tin được cung cấp, không tự bịa. Nếu thiếu dữ liệu, trả lời "
            "'Chưa đủ bằng chứng'. Không chép lại hướng dẫn, mã bằng chứng hay toàn bộ nội dung tài liệu.\n\n"
            f"BẰNG CHỨNG:\n{context}\n\n"
            f"CÂU HỎI: {question}\n"
            "Chỉ trả lời trực tiếp bằng một câu ngắn.\nTRẢ LỜI:"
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
        )
        inputs = self.move_inputs(
            inputs,
            device=self.device,
            dtype=getattr(model, "dtype", None),
        )

        input_length = int(inputs["input_ids"].shape[-1])
        generation_kwargs = {
            "do_sample": False,
            "max_new_tokens": max_new_tokens,
            "repetition_penalty": 1.05,
        }
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is not None:
            generation_kwargs["pad_token_id"] = tokenizer.pad_token_id
            generation_kwargs["eos_token_id"] = tokenizer.eos_token_id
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

    def generate(self, question: str, evidence: list[dict[str, Any]]) -> dict[str, Any] | None:
        images: list[bytes] = []
        visual_items = [
            item
            for item in evidence
            if str(item.get("type", "")).lower() in VISUAL_EVIDENCE_TYPES
        ]
        page_renders = [
            item for item in visual_items if str(item.get("type", "")).lower() == "page_image"
        ]
        selected_items = page_renders[: self.max_images] if page_renders else visual_items[: self.max_images]
        for item in selected_items:
            payload = self.image_loader(item)
            if payload:
                images.append(payload)

        if not images:
            return None

        answer = self.backend.generate(
            question=question,
            context=self._context(evidence),
            images=images,
            max_new_tokens=self.max_new_tokens,
        ).strip()
        if not answer:
            return None

        pages = sorted({item.get("page") for item in evidence if item.get("page") is not None})
        return {
            "answer": answer,
            "grounding_status": "grounded" if evidence else "unsupported",
            "reasoning_type": "multimodal",
            "pages": pages,
            "evidence": evidence,
            "metadata": {
                "query": question,
                "generator": "local-vlm",
                "vlm_model": self.model_name,
                "vlm_device": getattr(self.backend, "device", None),
                "image_count": len(images),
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
