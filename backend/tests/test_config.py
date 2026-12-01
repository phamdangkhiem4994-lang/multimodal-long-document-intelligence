from app.config import Settings


def test_settings_read_local_embedding_model_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("MLDI_TEXT_EMBEDDING_PROVIDER", "sentence-transformers")
    monkeypatch.setenv("MLDI_TEXT_EMBEDDING_MODEL", str(tmp_path))
    monkeypatch.setenv("MLDI_TEXT_EMBEDDING_DEVICE", "cpu")

    settings = Settings.from_env()

    assert settings.text_embedding_provider == "sentence-transformers"
    assert settings.text_embedding_model_path == tmp_path
    assert settings.text_embedding_device == "cpu"


def test_settings_read_local_reranker_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("MLDI_RERANKER_PROVIDER", "cross-encoder")
    monkeypatch.setenv("MLDI_RERANKER_MODEL", str(tmp_path))
    monkeypatch.setenv("MLDI_RERANKER_DEVICE", "cpu")
    monkeypatch.setenv("MLDI_RERANKER_BATCH_SIZE", "4")

    settings = Settings.from_env()

    assert settings.reranker_provider == "cross-encoder"
    assert settings.reranker_model_path == tmp_path
    assert settings.reranker_device == "cpu"
    assert settings.reranker_batch_size == 4


def test_settings_read_embedding_prefixes(monkeypatch):
    monkeypatch.setenv("MLDI_TEXT_EMBEDDING_QUERY_PREFIX", "query: ")
    monkeypatch.setenv("MLDI_TEXT_EMBEDDING_DOCUMENT_PREFIX", "passage: ")

    settings = Settings.from_env()

    assert settings.text_embedding_query_prefix == "query: "
    assert settings.text_embedding_document_prefix == "passage: "


def test_default_settings_auto_detect_local_models():
    settings = Settings()

    assert settings.text_embedding_provider == "auto-e5"
    assert settings.text_embedding_model_path.as_posix() == "models/text-embedding"
    assert settings.reranker_provider == "auto"
    assert settings.reranker_model_path.as_posix() == "models/reranker"
    assert settings.reranker_device == "auto"
    assert settings.vlm_device == "auto"
    assert settings.ocr_provider == "auto"


def test_settings_read_local_vlm_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("MLDI_VLM_PROVIDER", "transformers")
    monkeypatch.setenv("MLDI_VLM_MODEL", str(tmp_path))
    monkeypatch.setenv("MLDI_VLM_DEVICE", "cuda")
    monkeypatch.setenv("MLDI_VLM_MAX_NEW_TOKENS", "192")
    monkeypatch.setenv("MLDI_VLM_MAX_IMAGES", "2")

    settings = Settings.from_env()

    assert settings.vlm_provider == "transformers"
    assert settings.vlm_model_path == tmp_path
    assert settings.vlm_device == "cuda"
    assert settings.vlm_max_new_tokens == 192
    assert settings.vlm_max_images == 2
