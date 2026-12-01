import sys
from types import SimpleNamespace

import numpy as np
import pytest

from app.retrieval.reranker import (
    CandidateReranker,
    CrossEncoderReranker,
    create_reranker,
    resolve_reranker_device,
)


def _candidate(evidence_id, content, fusion):
    return {
        "evidence_id": evidence_id,
        "content": content,
        "section_id": "s1",
        "component_scores": {"fusion": fusion},
    }


def test_knowledge_graph_reasoning_is_not_chart_intent():
    query = "Đóng góp dùng đồ thị để khắc phục tra cứu từ khóa được kết quả thực nghiệm hỗ trợ không?"
    assert not CandidateReranker._is_visual_query(query)
    assert not CandidateReranker._is_visual_query("Knowledge graph reasoning results")
    assert not CandidateReranker._is_visual_query("Hiệu năng của đồ thị tri thức ra sao?")
    assert CandidateReranker._is_visual_query("Đọc đồ thị biểu diễn hiệu năng theo thời gian")
    assert CandidateReranker._is_visual_query("Trong hình minh họa đồ thị tri thức có những nút nào?")


def test_explicit_numbered_module_inventory_beats_high_overlap_overview():
    candidates = [
        _candidate('overview', 'Hệ thống xử lý tài liệu có kiến trúc module phân tích và quản lý.', 0.98),
        _candidate('inventory', 'Hệ thống gồm ba module chính: (1) Parser, (2) Indexer, (3) Search UI.', 0.31),
    ]
    ranked = CandidateReranker().rerank('Hệ thống xử lý tài liệu có những module chính nào?', candidates, 1)
    assert ranked[0]['evidence_id'] == 'inventory'
    assert ranked[0]['component_scores']['module_inventory'] > 0


def test_module_inventory_bonus_does_not_steer_unrelated_questions():
    candidates = [
        _candidate('related', 'Hệ thống xử lý tài liệu nhanh bằng bộ nhớ đệm.', 0.95),
        _candidate('inventory', 'Hệ thống gồm hai module: (1) Parser, (2) Indexer.', 0.3),
    ]
    ranked = CandidateReranker().rerank('Hệ thống tăng tốc bằng cách nào?', candidates, 1)
    assert ranked[0]['evidence_id'] == 'related'



def test_cross_encoder_reranker_loads_local_model_and_reorders_candidates(tmp_path):
    calls = []

    class FakeModel:
        def predict(self, pairs, **kwargs):
            assert pairs == [
                ("doanh thu tăng vì sao", "Doanh thu năm nay là 130."),
                ("doanh thu tăng vì sao", "Doanh thu tăng vì nhu cầu xuất khẩu phục hồi."),
            ]
            assert kwargs["batch_size"] == 2
            assert kwargs["show_progress_bar"] is False
            assert kwargs["convert_to_numpy"] is True
            return np.asarray([-2.0, 4.0])

    def factory(path, **kwargs):
        calls.append((path, kwargs))
        return FakeModel()

    reranker = CrossEncoderReranker(
        tmp_path,
        device="cpu",
        batch_size=2,
        model_factory=factory,
    )
    ranked = reranker.rerank(
        "doanh thu tăng vì sao",
        [
            _candidate("amount", "Doanh thu năm nay là 130.", 0.9),
            _candidate("reason", "Doanh thu tăng vì nhu cầu xuất khẩu phục hồi.", 0.5),
        ],
        top_k=2,
    )

    assert [item["evidence_id"] for item in ranked] == ["reason", "amount"]
    assert np.isclose(
        ranked[0]["component_scores"]["cross_encoder"],
        1.0 / (1.0 + np.exp(-4.0)),
    )
    assert reranker.mode == "cross-encoder"
    assert calls == [
        (
            str(tmp_path),
            {
                "device": "cpu",
                "local_files_only": True,
                "trust_remote_code": False,
            },
        )
    ]


def test_cross_encoder_reranker_falls_back_to_heuristic_on_runtime_failure(tmp_path):
    class BrokenModel:
        def predict(self, pairs, **kwargs):
            raise RuntimeError("model unavailable")

    reranker = CrossEncoderReranker(
        tmp_path,
        model_factory=lambda *args, **kwargs: BrokenModel(),
        fallback=CandidateReranker(),
    )
    ranked = reranker.rerank(
        "export demand",
        [
            _candidate("weak", "Revenue was 130.", 0.3),
            _candidate("strong", "Export demand recovered.", 0.3),
        ],
        top_k=1,
    )

    assert ranked[0]["evidence_id"] == "strong"
    assert reranker.mode == "heuristic-fallback"


def test_auto_reranker_falls_back_without_local_model(tmp_path):
    reranker = create_reranker("auto", model_path=tmp_path / "missing")

    assert isinstance(reranker, CandidateReranker)


def test_auto_reranker_uses_cross_encoder_when_local_model_exists(tmp_path):
    reranker = create_reranker("auto", model_path=tmp_path)

    assert isinstance(reranker, CrossEncoderReranker)


def test_auto_reranker_uses_cuda_when_gpu_has_sufficient_headroom(monkeypatch):
    gib = 1024**3
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda: (3 * gib, 12 * gib),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert resolve_reranker_device("auto") == "cuda"


def test_auto_reranker_uses_cpu_for_small_or_busy_gpu(monkeypatch):
    gib = 1024**3
    small_gpu = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda: (3 * gib, 6 * gib),
        )
    )
    busy_gpu = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda: (int(1.5 * gib), 12 * gib),
        )
    )

    monkeypatch.setitem(sys.modules, "torch", small_gpu)
    assert resolve_reranker_device("auto") == "cpu"

    monkeypatch.setitem(sys.modules, "torch", busy_gpu)
    assert resolve_reranker_device("auto") == "cpu"


def test_explicit_cpu_reranker_device_is_preserved():
    assert resolve_reranker_device("cpu") == "cpu"


def test_cuda_out_of_memory_retries_cross_encoder_on_cpu(tmp_path):
    factory_devices = []

    class FakeModel:
        def __init__(self, device):
            self.device = device

        def predict(self, pairs, **kwargs):
            if self.device == "cuda":
                raise RuntimeError("CUDA out of memory")
            return np.asarray([2.0, -1.0])

    def factory(path, **kwargs):
        factory_devices.append(kwargs["device"])
        return FakeModel(kwargs["device"])

    reranker = CrossEncoderReranker(
        tmp_path,
        device="cuda",
        model_factory=factory,
    )
    ranked = reranker.rerank(
        "export demand",
        [
            _candidate("weak", "Revenue was 130.", 0.3),
            _candidate("strong", "Export demand recovered.", 0.3),
        ],
        top_k=1,
    )

    assert ranked[0]["evidence_id"] == "weak"
    assert reranker.mode == "cross-encoder"
    assert reranker.device == "cpu"
    assert reranker.device_fallback_reason == "cuda_out_of_memory"
    assert factory_devices == ["cuda", "cpu"]


def test_heuristic_reranker_uses_context_path_to_disambiguate_same_number():
    reranker = CandidateReranker()
    ranked = reranker.rerank(
        "câu hỏi lý thuyết số 14",
        [
            {
                **_candidate("programming", "14. Tạo một danh sách ArrayList.", 0.7),
                "context_path": ["CHƯƠNG 2", "B. BÀI TẬP LẬP TRÌNH"],
            },
            {
                **_candidate("theory", "14. Biến static là gì?", 0.7),
                "context_path": ["CHƯƠNG 2", "CÂU HỎI LÝ THUYẾT"],
            },
        ],
        top_k=2,
    )

    assert ranked[0]["evidence_id"] == "theory"


@pytest.mark.parametrize("use_model", [False, True])
def test_item_locator_respects_explicit_chapter_with_repeated_item_numbers(tmp_path, use_model):
    class FakeModel:
        def predict(self, pairs, **kwargs):
            return np.asarray([1.5, 0.0])

    reranker = (
        CrossEncoderReranker(tmp_path, model_factory=lambda *args, **kwargs: FakeModel())
        if use_model else CandidateReranker()
    )
    candidates = [
        {
            **_candidate("wrong-chapter", "14. Biến static là gì?", 0.90),
            "level": "item",
            "item_number": 14,
            "context_path": ["CHƯƠNG 13", "CÂU HỎI LÝ THUYẾT"],
        },
        {
            **_candidate("right-chapter", "14. Biến static là gì?", 0.65),
            "level": "item",
            "item_number": 14,
            "context_path": ["CHƯƠNG 3: Lập trình hướng đối tượng", "CÂU HỎI LÝ THUYẾT"],
        },
    ]

    ranked = reranker.rerank("Trong chương 3, câu hỏi lý thuyết số 14 là gì?", candidates, 2)

    assert ranked[0]["evidence_id"] == "right-chapter"
    assert ranked[0]["component_scores"]["chapter_scope"] == 1.0
    assert ranked[1]["component_scores"]["chapter_scope"] == -1.0

    unscoped = reranker.rerank("Câu hỏi lý thuyết số 14 là gì?", candidates, 2)
    assert unscoped[0]["evidence_id"] == "wrong-chapter"
    assert all(item["component_scores"]["chapter_scope"] == 0.0 for item in unscoped)


def test_chapter_scope_is_neutral_for_unknown_or_multiple_chapters():
    query = "Which item in chapter 3 discusses caching?"
    candidate = {"context_path": ["Chapter 3: Architecture", "Exercises"]}
    assert CandidateReranker._chapter_scope_match(query, candidate) == 1.0
    assert CandidateReranker._chapter_scope_match(query, {"context_path": ["Exercises"]}) == 0.0
    assert CandidateReranker._chapter_scope_match(
        "Which item in chapter 3 or chapter 4 discusses caching?", candidate
    ) == 0.0


def test_cross_encoder_scores_context_path_together_with_content(tmp_path):
    seen = []

    class FakeModel:
        def predict(self, pairs, **kwargs):
            seen.extend(pairs)
            return np.asarray([0.0])

    reranker = CrossEncoderReranker(
        tmp_path,
        model_factory=lambda *args, **kwargs: FakeModel(),
    )
    reranker.rerank(
        "lý thuyết số 14",
        [
            {
                **_candidate("theory", "14. Biến static là gì?", 0.5),
                "context_path": ["CHƯƠNG 2", "CÂU HỎI LÝ THUYẾT"],
            }
        ],
        top_k=1,
    )

    assert seen == [
        (
            "lý thuyết số 14",
            "CHƯƠNG 2\nCÂU HỎI LÝ THUYẾT\n14. Biến static là gì?",
        )
    ]


def test_cross_encoder_uses_matching_subsection_label_to_break_semantic_tie(tmp_path):
    class FakeModel:
        def predict(self, pairs, **kwargs):
            # The generic semantic model slightly prefers the programming item.
            return np.asarray([1.0, 0.8])

    reranker = CrossEncoderReranker(
        tmp_path,
        model_factory=lambda *args, **kwargs: FakeModel(),
    )
    ranked = reranker.rerank(
        "trong phần lý thuyết mục nào nói về biến dùng chung cho lớp Line",
        [
            {
                **_candidate("programming", "22. Đếm đối tượng Line bằng biến static.", 0.7),
                "level": "item",
                "item_number": 22,
                "context_path": ["CHƯƠNG 2", "B. BÀI TẬP LẬP TRÌNH"],
            },
            {
                **_candidate("theory", "14. Biến static là gì? Ứng dụng trong Line?", 0.7),
                "level": "item",
                "item_number": 14,
                "context_path": ["CHƯƠNG 2", "CÂU HỎI LÝ THUYẾT"],
            },
        ],
        top_k=2,
    )

    assert ranked[0]["evidence_id"] == "theory"
    assert ranked[0]["component_scores"]["context_label_match"] > 0


def test_structural_locator_query_prefers_matching_subsection_when_model_semantics_disagree(tmp_path):
    class FakeModel:
        def predict(self, pairs, **kwargs):
            # Mirrors the real CPU-model behavior observed on the OOP document:
            # programming/static looks semantically stronger, while the query explicitly
            # constrains the answer to the theory subsection.
            return np.asarray([-1.067, -2.89])

    reranker = CrossEncoderReranker(
        tmp_path,
        model_factory=lambda *args, **kwargs: FakeModel(),
    )
    ranked = reranker.rerank(
        "Trong phần lý thuyết, mục nào nói về biến dùng chung cho cả lớp Line?",
        [
            {
                **_candidate("programming", "22. Đếm số đối tượng Line bằng biến static.", 0.664),
                "level": "item",
                "item_number": 22,
                "context_path": ["CHƯƠNG 2", "B. BÀI TẬP LẬP TRÌNH"],
            },
            {
                **_candidate("theory", "14. Biến static là gì? Ứng dụng trong Line?", 0.757),
                "level": "item",
                "item_number": 14,
                "context_path": ["CHƯƠNG 2", "CÂU HỎI LÝ THUYẾT"],
            },
        ],
        top_k=2,
    )

    assert ranked[0]["evidence_id"] == "theory"


def test_cross_encoder_keeps_content_lexical_signal_inside_same_subsection(tmp_path):
    class FakeModel:
        def predict(self, pairs, **kwargs):
            # The generic model is only slightly more confident about item 15.
            # Lexical evidence in the actual item text should break this near-tie.
            return np.asarray([0.05, 0.0])

    reranker = CrossEncoderReranker(
        tmp_path,
        model_factory=lambda *args, **kwargs: FakeModel(),
    )
    ranked = reranker.rerank(
        "Trong phần lý thuyết, mục nào nói về biến dùng chung cho cả lớp Line?",
        [
            {
                **_candidate(
                    "item-15",
                    "15. Tại sao trong bài tập Line, các điểm đỉnh lại sử dụng khởi tạo không tham số?",
                    0.70,
                ),
                "level": "item",
                "item_number": 15,
                "context_path": ["CHƯƠNG 2", "CÂU HỎI LÝ THUYẾT"],
            },
            {
                **_candidate(
                    "item-14",
                    "14. Biến static là gì? Ứng dụng của static trong bài toán đoạn thẳng Line?",
                    0.70,
                ),
                "level": "item",
                "item_number": 14,
                "context_path": ["CHƯƠNG 2", "CÂU HỎI LÝ THUYẾT"],
            },
        ],
        top_k=2,
    )

    assert ranked[0]["evidence_id"] == "item-14"
    assert ranked[0]["component_scores"]["content_exact_match"] > ranked[1]["component_scores"]["content_exact_match"]


def test_item_locator_prefers_item_evidence_over_parent_block(tmp_path):
    class FakeModel:
        def predict(self, pairs, **kwargs):
            return np.asarray([0.0, 0.05])

    reranker = CrossEncoderReranker(
        tmp_path,
        model_factory=lambda *args, **kwargs: FakeModel(),
    )
    ranked = reranker.rerank(
        "Trong phần lý thuyết, mục nào nói về biến dùng chung cho cả lớp Line?",
        [
            {
                **_candidate(
                    "parent",
                    (
                        "13. Tại sao cần nhiều constructor? "
                        "14. Biến static là gì? Ứng dụng của static trong Line? "
                        "15. Tại sao trong bài tập Line lại dùng khởi tạo không tham số?"
                    ),
                    0.90,
                ),
                "level": "element",
                "context_path": ["CHƯƠNG 2", "CÂU HỎI LÝ THUYẾT"],
            },
            {
                **_candidate(
                    "item-14",
                    "14. Biến static là gì? Ứng dụng của static trong Line?",
                    0.76,
                ),
                "level": "item",
                "item_number": 14,
                "context_path": ["CHƯƠNG 2", "CÂU HỎI LÝ THUYẾT"],
            },
        ],
        top_k=2,
    )

    assert ranked[0]["evidence_id"] == "item-14"
    assert ranked[0]["component_scores"]["granularity_match"] == 1.0


def test_heuristic_fallback_prefers_matching_item_for_locator_query():
    reranker = CandidateReranker()
    ranked = reranker.rerank(
        "Trong phần lý thuyết, mục nào nói về biến dùng chung cho cả lớp Line?",
        [
            {
                **_candidate(
                    "parent",
                    (
                        "13. Tại sao cần nhiều constructor? "
                        "14. Biến static là gì? Ứng dụng của static trong Line? "
                        "15. Tại sao trong bài tập Line lại dùng khởi tạo không tham số?"
                    ),
                    0.90,
                ),
                "level": "element",
                "context_path": ["CHƯƠNG 2", "CÂU HỎI LÝ THUYẾT"],
            },
            {
                **_candidate(
                    "item-14",
                    "14. Biến static là gì? Ứng dụng của static trong Line?",
                    0.76,
                ),
                "level": "item",
                "item_number": 14,
                "context_path": ["CHƯƠNG 2", "CÂU HỎI LÝ THUYẾT"],
            },
            {
                **_candidate(
                    "item-15",
                    "15. Tại sao trong bài tập Line lại dùng khởi tạo không tham số?",
                    0.70,
                ),
                "level": "item",
                "item_number": 15,
                "context_path": ["CHƯƠNG 2", "CÂU HỎI LÝ THUYẾT"],
            },
        ],
        top_k=3,
    )

    assert ranked[0]["evidence_id"] == "item-14"
    assert ranked[0]["component_scores"]["granularity_match"] == 1.0


def test_cross_encoder_keeps_visual_similarity_signal_for_visual_queries(tmp_path):
    class FakeModel:
        def predict(self, pairs, **kwargs):
            # Text semantics alone slightly prefer the prose candidate.
            return np.asarray([-0.2, 0.4])

    reranker = CrossEncoderReranker(
        tmp_path,
        model_factory=lambda *args, **kwargs: FakeModel(),
    )
    visual = {
        **_candidate("chart", "", 0.82),
        "type": "chart",
        "caption": "Biểu đồ doanh thu theo năm",
        "component_scores": {"fusion": 0.82, "visual": 1.0},
    }
    prose = {
        **_candidate("text", "Biểu đồ doanh thu theo năm được trình bày ở phần kết quả.", 0.72),
        "type": "text",
        "component_scores": {"fusion": 0.72, "visual": 0.0},
    }

    ranked = reranker.rerank("Biểu đồ doanh thu thay đổi thế nào?", [visual, prose], top_k=2)

    assert ranked[0]["evidence_id"] == "chart"
    assert ranked[0]["component_scores"]["visual"] == 1.0


def test_heuristic_reranker_uses_visual_score_for_visual_queries():
    reranker = CandidateReranker()
    visual = {
        **_candidate("figure", "", 0.80),
        "type": "figure",
        "caption": "Revenue chart",
        "component_scores": {"fusion": 0.80, "visual": 1.0},
    }
    prose = {
        **_candidate("text", "The revenue chart appears in the annual report.", 0.78),
        "type": "text",
        "component_scores": {"fusion": 0.78, "visual": 0.0},
    }

    ranked = reranker.rerank("show the revenue chart", [visual, prose], top_k=2)

    assert ranked[0]["evidence_id"] == "figure"


def test_heuristic_reranker_treats_formula_question_as_visual():
    reranker = CandidateReranker()
    formula = {
        **_candidate("formula", "", 0.74),
        "type": "formula",
        "caption": "F1-score",
        "component_scores": {"fusion": 0.74, "visual": 1.0},
    }
    prose = {
        **_candidate(
            "prose",
            "Precision, Recall và F1-score là các chỉ số dùng để đánh giá mô hình.",
            0.82,
        ),
        "type": "text",
        "component_scores": {"fusion": 0.82, "visual": 0.0},
    }

    ranked = reranker.rerank(
        "Công thức F1 theo Precision P và Recall R được viết thế nào?",
        [formula, prose],
        top_k=2,
    )

    assert ranked[0]["evidence_id"] == "formula"


def test_heuristic_reranker_prefers_explicit_quantitative_comparison_evidence():
    reranker = CandidateReranker()
    summary = {
        **_candidate(
            "summary",
            (
                "Hệ thống KG đạt F1-score 92%, cao hơn khoảng 35% so với "
                "tìm kiếm từ khóa."
            ),
            0.78,
        ),
        "type": "text",
        "component_scores": {"fusion": 0.78},
    }
    direct = {
        **_candidate(
            "direct",
            (
                "Kết quả đo đạc cho thấy hệ thống truy xuất ngữ nghĩa dựa trên KG "
                "đạt độ chính xác trung bình 92%, trong khi phương pháp tra cứu từ khóa "
                "chỉ đạt khoảng 57%."
            ),
            0.45,
        ),
        "type": "caption",
        "component_scores": {"fusion": 0.45},
    }

    ranked = reranker.rerank(
        (
            "Đóng góp dùng đồ thị để khắc phục hạn chế của tra cứu từ khóa có được "
            "kết quả thực nghiệm hỗ trợ không?"
        ),
        [summary, direct],
        top_k=2,
    )

    assert ranked[0]["evidence_id"] == "direct"
