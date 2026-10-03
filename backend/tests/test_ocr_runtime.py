from app.ingestion.ocr import TesseractOCR, create_ocr


def test_auto_ocr_uses_explicit_local_tesseract_and_tessdata(tmp_path):
    executable = tmp_path / "tesseract.exe"
    executable.write_text("stub", encoding="utf-8")
    tessdata = tmp_path / "tessdata"
    tessdata.mkdir()

    ocr = create_ocr(
        "auto",
        language="vie+eng",
        executable=executable,
        tessdata_dir=tessdata,
    )

    assert isinstance(ocr, TesseractOCR)
    assert ocr.executable == executable
    assert ocr.tessdata_dir == tessdata


def test_auto_ocr_returns_none_when_no_tesseract_is_available(monkeypatch, tmp_path):
    monkeypatch.setattr("app.ingestion.ocr.shutil.which", lambda name: None)
    monkeypatch.setattr("app.ingestion.ocr._known_tesseract_candidates", lambda: [])

    assert create_ocr("auto", executable=tmp_path / "missing.exe") is None
