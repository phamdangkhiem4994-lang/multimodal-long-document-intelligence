from pathlib import Path

import pytest

from app.runtime.model_manager import HardwareInfo, ModelManager, ModelNotInstalledError


def test_recommend_profile_tracks_machine_capacity(tmp_path):
    weak = ModelManager(tmp_path, hardware_probe=lambda: HardwareInfo(ram_gb=8, cpu_threads=8, gpu_name="RTX 3050", vram_gb=4))
    very_weak = ModelManager(tmp_path, hardware_probe=lambda: HardwareInfo(ram_gb=6, cpu_threads=4))
    strong = ModelManager(tmp_path, hardware_probe=lambda: HardwareInfo(ram_gb=40, cpu_threads=16, gpu_name="RTX 3060", vram_gb=12))

    assert weak.status()["recommended_profile"] == "lite-vision"
    assert very_weak.status()["recommended_profile"] == "lite"
    assert strong.status()["recommended_profile"] == "quality"


def test_profile_installation_state_uses_local_model_directories(tmp_path):
    manager = ModelManager(tmp_path)
    before = {item["id"]: item for item in manager.catalog()}

    assert before["hashing-lite"]["installed"] is True
    assert before["heuristic-reranker"]["installed"] is True
    assert before["visual-disabled"]["installed"] is True
    assert before["vlm-disabled"]["installed"] is True
    assert before["multilingual-e5-small"]["installed"] is False
    assert before["clip-vit-base-patch32"]["installed"] is False
    assert before["smolvlm2-500m-video-instruct"]["installed"] is False
    assert before["smolvlm2-2.2b-instruct"]["installed"] is False

    (tmp_path / "text-embedding").mkdir()
    (tmp_path / "text-embedding" / "config.json").write_text("{}", encoding="utf-8")

    after = {item["id"]: item for item in manager.catalog()}
    assert after["multilingual-e5-small"]["installed"] is True


def test_activate_rejects_profile_with_missing_downloads(tmp_path):
    manager = ModelManager(tmp_path)

    with pytest.raises(ModelNotInstalledError) as exc:
        manager.activate("balanced")

    assert "multilingual-e5-small" in exc.value.missing_model_ids
    assert "mmarco-minilm-reranker" in exc.value.missing_model_ids
    assert "clip-vit-base-patch32" in exc.value.missing_model_ids
    assert "smolvlm2-2.2b-instruct" in exc.value.missing_model_ids


def test_download_profile_downloads_only_missing_models(tmp_path):
    calls = []

    def downloader(repo_id: str, destination: Path):
        calls.append((repo_id, destination))
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "config.json").write_text("{}", encoding="utf-8")

    manager = ModelManager(tmp_path, downloader=downloader)
    result = manager.download_profile("balanced")

    assert result["downloaded"] == [
        "multilingual-e5-small",
        "mmarco-minilm-reranker",
        "clip-vit-base-patch32",
        "smolvlm2-2.2b-instruct",
    ]
    assert [repo for repo, _ in calls] == [
        "intfloat/multilingual-e5-small",
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "openai/clip-vit-base-patch32",
        "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
    ]
    assert manager.profile("balanced")["installed"] is True


def test_activate_persists_selected_profile(tmp_path):
    manager = ModelManager(tmp_path)

    profile = manager.activate("lite")
    reloaded = ModelManager(tmp_path)

    assert profile["id"] == "lite"
    assert reloaded.status()["active_profile"] == "lite"
    assert profile["embedding"]["provider"] == "hashing"
    assert profile["reranker"]["provider"] == "heuristic"
    assert profile["visual"]["provider"] == "none"
    assert profile["vlm"]["provider"] == "none"


def test_lite_vision_profile_keeps_light_retrieval_but_enables_small_vlm(tmp_path):
    model_dir = tmp_path / "vlm-smolvlm2-500m"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    manager = ModelManager(tmp_path)

    profile = manager.resolve("lite-vision")

    assert profile["embedding"]["provider"] == "hashing"
    assert profile["reranker"]["provider"] == "heuristic"
    assert profile["visual"]["provider"] == "none"
    assert profile["vlm"]["provider"] == "transformers"
    assert profile["vlm"]["model_path"].endswith("vlm-smolvlm2-500m")
