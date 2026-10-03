from app.config import Settings


def test_settings_read_local_embedding_model_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("MLDI_TEXT_EMBEDDING_PROVIDER", "sentence-transformers")
    monkeypatch.setenv("MLDI_TEXT_EMBEDDING_MODEL", str(tmp_path))
    monkeypatch.setenv("MLDI_TEXT_EMBEDDING_DEVICE", "cpu")

    settings = Settings.from_env()

    assert settings.text_embedding_provider == "sentence-transformers"
    assert settings.text_embedding_model_path == tmp_path
    assert settings.text_embedding_device == "cpu"
