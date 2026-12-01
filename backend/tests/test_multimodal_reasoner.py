from types import SimpleNamespace

from app.reasoning.multimodal_reasoner import LocalMultimodalReasoner, TransformersVLMBackend


def test_vlm_auto_device_prefers_cuda_when_available():
    assert TransformersVLMBackend.choose_device("auto", cuda_available=True) == "cuda"
    assert TransformersVLMBackend.choose_device("auto", cuda_available=False) == "cpu"
    assert TransformersVLMBackend.choose_device("cpu", cuda_available=True) == "cpu"


def test_vlm_moves_floating_inputs_to_model_dtype_without_casting_token_ids():
    import torch

    moved = TransformersVLMBackend.move_inputs(
        {
            "input_ids": torch.tensor([[1, 2]], dtype=torch.int64),
            "pixel_values": torch.tensor([[1.0, 2.0]], dtype=torch.float32),
        },
        device="cpu",
        dtype=torch.float16,
    )

    assert moved["input_ids"].dtype == torch.int64
    assert moved["pixel_values"].dtype == torch.float16


def test_vlm_normalizes_model_generation_tokens_from_tokenizer():
    class FakeTokenizer:
        pad_token_id = 2
        eos_token_id = 49279

        def __len__(self):
            return 49280

    tokenizer = FakeTokenizer()
    processor = SimpleNamespace(tokenizer=tokenizer)
    model = SimpleNamespace(
        config=SimpleNamespace(
            pad_token_id=128002,
            eos_token_id=None,
            text_config=SimpleNamespace(pad_token_id=2, eos_token_id=None),
        ),
        generation_config=SimpleNamespace(pad_token_id=128002, eos_token_id=None),
    )

    token_ids = TransformersVLMBackend.normalize_generation_token_ids(processor, model)

    assert token_ids == {"pad_token_id": 2, "eos_token_id": 49279}
    assert model.config.pad_token_id == 2
    assert model.config.eos_token_id == 49279
    assert model.config.text_config.eos_token_id == 49279
    assert model.generation_config.pad_token_id == 2
    assert model.generation_config.eos_token_id == 49279


def test_vlm_uses_short_focused_prompts_for_chart_values_and_formulas():
    chart = TransformersVLMBackend.focused_instruction(
        "Ngành Logistic chiếm bao nhiêu phần trăm trong biểu đồ?"
    )
    formula = TransformersVLMBackend.focused_instruction(
        "Công thức F1 theo Precision P và Recall R là gì?"
    )

    assert "numeric value" in chart
    assert "Ignore page titles and headers" in chart
    assert "exact mathematical formula" in formula
    assert TransformersVLMBackend.generation_budget("Biểu đồ này là bao nhiêu?", 256) == 64


def test_local_multimodal_reasoner_sends_question_context_and_visual_bytes_to_backend():
    class FakeBackend:
        model_name = "fake-vlm"

        def __init__(self):
            self.calls = []

        def generate(self, *, question, context, images, max_new_tokens):
            self.calls.append(
                {
                    "question": question,
                    "context": context,
                    "images": images,
                    "max_new_tokens": max_new_tokens,
                }
            )
            return "Biểu đồ cho thấy doanh thu tăng 30%."

    backend = FakeBackend()
    loaded_ids = []

    def image_loader(evidence):
        loaded_ids.append(evidence["evidence_id"])
        return f"png:{evidence['evidence_id']}".encode()

    reasoner = LocalMultimodalReasoner(
        backend,
        image_loader=image_loader,
        max_images=1,
        max_new_tokens=160,
    )
    evidence = [
        {
            "evidence_id": "chart-1",
            "document_id": "d1",
            "page": 2,
            "type": "chart",
            "content": "Revenue 2024: 100; 2025: 130",
            "caption": "Revenue chart",
            "bbox": {"x0": 1, "y0": 2, "x1": 3, "y1": 4},
        },
        {
            "evidence_id": "text-1",
            "document_id": "d1",
            "page": 3,
            "type": "text",
            "content": "Management attributes growth to export demand.",
        },
    ]

    result = reasoner.generate("Doanh thu thay đổi thế nào?", evidence)

    assert result["answer"] == "Biểu đồ cho thấy doanh thu tăng 30%."
    assert result["pages"] == [2, 3]
    assert result["evidence"] == evidence
    assert result["metadata"]["generator"] == "local-vlm"
    assert loaded_ids == ["chart-1"]
    call = backend.calls[0]
    assert call["question"] == "Doanh thu thay đổi thế nào?"
    assert call["images"] == [b"png:chart-1"]
    assert "[Trang 2 - chart]" in call["context"]
    assert "Management attributes growth" in call["context"]
    assert call["max_new_tokens"] == 160


def test_local_multimodal_reasoner_prefers_focused_formula_crop_over_same_page_render():
    class FakeBackend:
        model_name = "fake-vlm"

        def __init__(self):
            self.images = []

        def generate(self, *, question, context, images, max_new_tokens):
            self.images = images
            return "answer"

    loaded = []

    def image_loader(evidence):
        loaded.append(evidence["evidence_id"])
        return evidence["evidence_id"].encode()

    backend = FakeBackend()
    reasoner = LocalMultimodalReasoner(backend, image_loader=image_loader, max_images=1)
    evidence = [
        {
            "evidence_id": "page-7",
            "document_id": "d1",
            "page": 7,
            "type": "page_image",
            "content": "full page text",
        },
        {
            "evidence_id": "formula-7",
            "document_id": "d1",
            "page": 7,
            "type": "formula",
            "content": "F1-score",
            "bbox": {"x0": 100, "y0": 300, "x1": 480, "y1": 380},
        },
    ]

    result = reasoner.generate(
        "Công thức F1 theo Precision P và Recall R được viết thế nào?",
        evidence,
    )

    assert result["answer"] == "answer"
    assert loaded == ["formula-7"]
    assert backend.images == [b"formula-7"]


def test_local_multimodal_reasoner_uses_only_formula_label_crop_when_available():
    class FakeBackend:
        model_name = "fake-vlm"

        def __init__(self):
            self.images = []
            self.context = None

        def generate(self, *, question, context, images, max_new_tokens):
            self.images = images
            self.context = context
            return "F1 = 2 * P * R / (P + R)"

    loaded = []

    def image_loader(evidence):
        loaded.append(evidence["evidence_id"])
        return evidence["evidence_id"].encode()

    backend = FakeBackend()
    reasoner = LocalMultimodalReasoner(backend, image_loader=image_loader, max_images=2)
    evidence = [
        {
            "evidence_id": "formula-crop-7",
            "document_id": "d1",
            "page": 7,
            "type": "image",
            "content": "• F1-score:",
            "bbox": {"x0": 70, "y0": 260, "x1": 550, "y1": 318},
            "provenance": ["visual:evidence_crop", "bbox_anchor", "formula_label_anchor"],
        },
        {
            "evidence_id": "page-7",
            "document_id": "d1",
            "page": 7,
            "type": "page_image",
            "content": "Precision Recall F1-score and surrounding page text",
        },
    ]

    result = reasoner.generate(
        "Công thức F1 theo Precision P và Recall R được viết thế nào?",
        evidence,
    )

    assert result["answer"] == "F1 = 2 * P * R / (P + R)"
    assert loaded == ["formula-crop-7"]
    assert backend.images == [b"formula-crop-7"]
    assert backend.context == ""


def test_local_multimodal_reasoner_prefers_focused_chart_over_unrelated_page_render():
    class FakeBackend:
        model_name = "fake-vlm"

        def __init__(self):
            self.images = []

        def generate(self, *, question, context, images, max_new_tokens):
            self.images = images
            return "15,7%"

    loaded = []

    def image_loader(evidence):
        loaded.append(evidence["evidence_id"])
        return evidence["evidence_id"].encode()

    backend = FakeBackend()
    reasoner = LocalMultimodalReasoner(backend, image_loader=image_loader, max_images=1)
    evidence = [
        {
            "evidence_id": "page-55",
            "document_id": "annual-report",
            "page": 55,
            "type": "page_image",
            "caption": "Trang 55",
        },
        {
            "evidence_id": "chart-53",
            "document_id": "annual-report",
            "page": 53,
            "type": "chart",
            "caption": "Tỷ trọng doanh thu theo ngành - Logistic",
            "bbox": {"x0": 1400, "y0": 200, "x1": 1900, "y1": 700},
        },
        {
            "evidence_id": "page-53",
            "document_id": "annual-report",
            "page": 53,
            "type": "page_image",
            "caption": "Trang 53",
        },
    ]

    result = reasoner.generate(
        "Trong biểu đồ tỷ trọng doanh thu theo ngành, Logistic chiếm bao nhiêu phần trăm?",
        evidence,
    )

    assert result["answer"] == "15,7%"
    assert loaded == ["chart-53"]
    assert backend.images == [b"chart-53"]
    assert result["pages"] == [53]


def test_scanned_chart_percentage_excludes_unrelated_ocr_page():
    class FakeBackend:
        def generate(self, *, question, context, images, max_new_tokens):
            assert "unrelated workflow" not in context
            assert images == [b"figure-2", b"page-2"]
            return "40%"

    evidence = [
        {"evidence_id": "figure-2", "document_id": "scan", "page": 2,
         "type": "figure", "score": 0.9, "bbox": {"x0": 0, "y0": 0, "x1": 800, "y1": 560}},
        {"evidence_id": "figure-1", "document_id": "scan", "page": 1,
         "type": "figure", "score": 0.5, "bbox": {"x0": 0, "y0": 0, "x1": 800, "y1": 560}},
        {"evidence_id": "page-2", "document_id": "scan", "page": 2,
         "type": "page_image", "caption": "Trang 2"},
        {"evidence_id": "ocr-1", "document_id": "scan", "page": 1,
         "type": "paragraph", "content": "unrelated workflow"},
    ]
    reasoner = LocalMultimodalReasoner(FakeBackend(), image_loader=lambda item: item["evidence_id"].encode())
    result = reasoner.generate("Trong biểu đồ, mục HÌNH chiếm bao nhiêu phần trăm?", evidence)
    assert result["answer"] == "40%"
    assert result["pages"] == [2]
    assert result["metadata"]["answer_evidence_ids"] == ["figure-2", "page-2"]


def test_local_multimodal_reasoner_keeps_explicit_figure_target_before_truncation():
    class FakeBackend:
        model_name = "fake-vlm"

        def __init__(self):
            self.images = []

        def generate(self, *, question, context, images, max_new_tokens):
            self.images = images
            return "Backend API"

    loaded = []

    def image_loader(evidence):
        loaded.append(evidence["evidence_id"])
        return evidence["evidence_id"].encode()

    backend = FakeBackend()
    reasoner = LocalMultimodalReasoner(backend, image_loader=image_loader, max_images=1)
    evidence = [
        {
            "evidence_id": "figure-6",
            "document_id": "paper",
            "page": 6,
            "type": "figure",
            "caption": "Hình 5. Kết quả thực nghiệm",
            "bbox": {"x0": 50, "y0": 80, "x1": 540, "y1": 420},
        },
        {
            "evidence_id": "figure-3",
            "document_id": "paper",
            "page": 3,
            "type": "figure",
            "caption": "Hình 2. Kiến trúc hệ thống",
            "bbox": {"x0": 40, "y0": 180, "x1": 550, "y1": 620},
        },
    ]

    result = reasoner.generate(
        "Trong Hình 2, sau khi Neo4j trả kết quả truy vấn, hệ thống chuyển kết quả đến đâu?",
        evidence,
    )

    assert result["answer"] == "Backend API"
    assert loaded == ["figure-3"]
    assert backend.images == [b"figure-3"]
    assert result["pages"] == [3]
    assert [item["evidence_id"] for item in result["evidence"]] == ["figure-3"]
    assert result["metadata"]["answer_evidence_ids"] == ["figure-3"]


def test_local_multimodal_reasoner_omits_text_context_for_explicit_figure_target():
    class FakeBackend:
        model_name = "fake-vlm"

        def __init__(self):
            self.context = None

        def generate(self, *, question, context, images, max_new_tokens):
            self.context = context
            return "Backend API"

    backend = FakeBackend()
    reasoner = LocalMultimodalReasoner(
        backend,
        image_loader=lambda evidence: evidence["evidence_id"].encode(),
        max_images=1,
    )
    evidence = [
        {
            "evidence_id": "figure-3-crop",
            "document_id": "paper",
            "page": 3,
            "type": "image",
            "content": "Nearby prose that can distract a small VLM.",
            "caption": "Hình 2. Kiến trúc và luồng xử lý của hệ thống tra cứu",
            "bbox": {"x0": 40, "y0": 180, "x1": 550, "y1": 620},
            "provenance": ["visual:evidence_crop", "explicit_figure_caption"],
        },
        {
            "evidence_id": "page-3",
            "document_id": "paper",
            "page": 3,
            "type": "page_image",
            "content": "A full page of unrelated OCR text.",
            "bbox": {"x0": 0, "y0": 0, "x1": 600, "y1": 800},
        },
    ]

    result = reasoner.generate(
        "Trong Hình 2, sau khi Neo4j trả kết quả truy vấn, hệ thống chuyển kết quả đến đâu?",
        evidence,
    )

    assert result["answer"] == "Backend API"
    assert backend.context == ""


def test_local_multimodal_reasoner_uses_only_single_explicit_figure_target():
    class FakeBackend:
        model_name = "fake-vlm"

        def __init__(self):
            self.images = []

        def generate(self, *, question, context, images, max_new_tokens):
            self.images = images
            return "Backend API"

    loaded = []

    def image_loader(evidence):
        loaded.append(evidence["evidence_id"])
        return evidence["evidence_id"].encode()

    backend = FakeBackend()
    reasoner = LocalMultimodalReasoner(backend, image_loader=image_loader, max_images=2)
    evidence = [
        {
            "evidence_id": "figure-2-crop",
            "document_id": "paper",
            "page": 3,
            "type": "image",
            "caption": "Hình 2. Kiến trúc và luồng xử lý của hệ thống tra cứu",
            "bbox": {"x0": 40, "y0": 180, "x1": 550, "y1": 620},
        },
        {
            "evidence_id": "page-3",
            "document_id": "paper",
            "page": 3,
            "type": "page_image",
            "caption": "Trang 3",
            "bbox": {"x0": 0, "y0": 0, "x1": 600, "y1": 800},
        },
    ]

    result = reasoner.generate(
        "Trong Hình 2, sau khi Neo4j trả kết quả truy vấn, hệ thống chuyển kết quả đến đâu?",
        evidence,
    )

    assert result["answer"] == "Backend API"
    assert loaded == ["figure-2-crop"]
    assert backend.images == [b"figure-2-crop"]


def test_comparison_reserves_images_for_both_figures_and_scopes_context():
    class Backend:
        def generate(self, *, question, context, images, max_new_tokens):
            assert images == [b"figure-2", b"figure-3"]
            assert "Image 1: page 3" in context
            assert "Image 2: page 5" in context
            assert "Relevant explanation" in context
            assert "Unrelated OCR" not in context
            return "Hai hình có kiến trúc khác nhau."

    reasoner = LocalMultimodalReasoner(
        Backend(), image_loader=lambda item: item["evidence_id"].encode(), max_images=2,
    )
    evidence = [
        {"evidence_id": "figure-2", "page": 3, "type": "figure", "caption": "Hình 2. Kiến trúc A"},
        {"evidence_id": "page-3", "page": 3, "type": "page_image", "content": "Unrelated OCR"},
        {"evidence_id": "mention", "page": 4, "type": "figure", "caption": "Hình 7. Xem Hình 3"},
        {"evidence_id": "figure-3", "page": 5, "type": "figure", "caption": "Hình 3. Kiến trúc B"},
        {"evidence_id": "text-5", "page": 5, "type": "text", "content": "Relevant explanation"},
    ]
    result = reasoner.generate("So sánh Hình 2 và Hình 3", evidence)
    assert result["pages"] == [3, 5]
    assert result["metadata"]["answer_evidence_ids"] == ["figure-2", "figure-3", "text-5"]


def test_comparison_refuses_when_second_image_cannot_be_loaded():
    class Backend:
        def generate(self, **kwargs):
            raise AssertionError("Partial comparison must not reach VLM")

    reasoner = LocalMultimodalReasoner(
        Backend(), image_loader=lambda item: b"image" if item["page"] == 3 else None,
        max_images=2,
    )
    evidence = [
        {"evidence_id": "a", "page": 3, "type": "figure", "caption": "Hình 2"},
        {"evidence_id": "b", "page": 5, "type": "figure", "caption": "Hình 3"},
    ]
    for supplied in (evidence, evidence[:1], []):
        result = reasoner.generate("So sánh Hình 2 và Hình 3", supplied)
        assert result["grounding_status"] == "unsupported"
        assert result["evidence"] == []
        assert result["metadata"]["missing_visual_targets"]


def test_explicit_page_comparison_retries_alternate_image_for_each_page():
    class Backend:
        def generate(self, *, question, context, images, max_new_tokens):
            assert images == [b"page-3", b"page-5"]
            return "Kết quả đối chiếu."

    reasoner = LocalMultimodalReasoner(
        Backend(), image_loader=lambda item: item["evidence_id"].encode() if item["type"] == "page_image" else None,
        max_images=2,
    )
    evidence = [
        {"evidence_id": "crop-3", "page": 3, "type": "chart", "bbox": {"x0": 1}},
        {"evidence_id": "page-3", "page": 3, "type": "page_image"},
        {"evidence_id": "page-5", "page": 5, "type": "page_image"},
    ]
    result = reasoner.generate("So sánh biểu đồ ở trang 3 và trang 5", evidence)
    assert result["metadata"]["answer_evidence_ids"] == ["page-3", "page-5"]


def test_chart_comparison_uses_full_generation_budget():
    question = "So sánh xu hướng của hai biểu đồ và chênh lệch bao nhiêu phần trăm?"
    assert "Compare" in TransformersVLMBackend.focused_instruction(question)
    assert TransformersVLMBackend.generation_budget(question, 256) == 256
    assert TransformersVLMBackend.generation_budget("Biểu đồ thể hiện điều gì?", 256) == 256


def test_context_does_not_cite_text_outside_model_budget():
    class Backend:
        def generate(self, *, question, context, images, max_new_tokens):
            assert len(context) <= 2400
            assert "excluded-text" not in context
            return "Kết quả."

    reasoner = LocalMultimodalReasoner(Backend(), image_loader=lambda item: b"image")
    evidence = [{"evidence_id": "image", "page": 1, "type": "image"}]
    evidence.extend(
        {"evidence_id": f"text-{i}", "page": i + 2, "type": "text", "content": content}
        for i, content in enumerate(["a" * 900, "b" * 900, "excluded-text" * 80])
    )
    result = reasoner.generate("Giải thích nội dung", evidence)
    assert result["metadata"]["answer_evidence_ids"] == ["image", "text-0", "text-1"]
