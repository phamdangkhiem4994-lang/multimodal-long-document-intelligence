from fastapi.testclient import TestClient

from app.api import main
from app.indexing.text_embeddings import HashingTextEmbedder
from app.runtime.model_manager import HardwareInfo, ModelManager


def _manager(tmp_path, *, downloader=None):
    return ModelManager(
        tmp_path / "models",
        downloader=downloader,
        hardware_probe=lambda: HardwareInfo(
            ram_gb=8,
            cpu_threads=8,
            gpu_name="RTX 3050",
            vram_gb=4,
        ),
    )


def test_model_runtime_endpoint_reports_recommendation(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "model_manager", _manager(tmp_path))
    client = TestClient(main.app)

    payload = client.get("/model-runtime").json()

    assert payload["recommended_profile"] == "lite-vision"
    assert payload["hardware"]["ram_gb"] == 8
    assert any(profile["id"] == "balanced" for profile in payload["profiles"])
    assert "vlm_provider" in payload


def test_activate_lite_profile_switches_runtime_without_download(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "model_manager", _manager(tmp_path))
    main.reset_index(embedder=HashingTextEmbedder())
    client = TestClient(main.app)

    response = client.post("/model-profiles/lite/activate")

    assert response.status_code == 200
    payload = response.json()
    assert payload["active_profile"] == "lite"
    assert payload["embedding_provider"] == "hashing"
    assert payload["reranker_provider"] == "heuristic"
    assert payload["visual_embedding_provider"] == "none"
    assert payload["vlm_provider"] == "none"


def test_activate_missing_profile_returns_download_requirement(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "model_manager", _manager(tmp_path))
    client = TestClient(main.app)

    response = client.post("/model-profiles/balanced/activate")

    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["code"] == "models_not_installed"
    assert "multilingual-e5-small" in detail["missing_model_ids"]
    assert "clip-vit-base-patch32" in detail["missing_model_ids"]
    assert "smolvlm2-2.2b-instruct" in detail["missing_model_ids"]


def test_profile_download_job_installs_models(tmp_path, monkeypatch):
    def downloader(repo_id, destination):
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "config.json").write_text(repo_id, encoding="utf-8")

    manager = _manager(tmp_path, downloader=downloader)
    monkeypatch.setattr(main, "model_manager", manager)
    monkeypatch.setattr(main, "model_download_jobs", {})
    client = TestClient(main.app)

    response = client.post("/model-profiles/balanced/download")

    assert response.status_code == 202
    job = client.get(f"/model-jobs/{response.json()['job_id']}").json()
    assert job["stage"] == "ready"
    assert manager.profile("balanced")["installed"] is True
