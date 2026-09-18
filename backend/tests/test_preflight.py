from app.ingestion.preflight import preflight_pdf


def test_preflight_detects_native_pdf(sample_native_pdf):
    report = preflight_pdf(sample_native_pdf)
    assert report.page_count == 1
    assert report.document_kind in {"native", "hybrid"}
    assert len(report.sha256) == 64
    assert report.text_coverage > 0
