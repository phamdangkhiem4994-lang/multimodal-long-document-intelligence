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
    assert "[chart-1 | trang 2 | chart]" in call["context"]
    assert "Management attributes growth" in call["context"]
    assert call["max_new_tokens"] == 160
