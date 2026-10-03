from app.ingestion.pipeline import DocumentIngestionPipeline


def test_ingestion_extracts_positioned_text_elements(sample_native_pdf):
    result = DocumentIngestionPipeline().ingest(sample_native_pdf)

    revenue = next(
        item for item in result["elements"] if "Revenue was 120 million VND" in item["content"]
    )
    assert revenue["page"] == 1
    assert revenue["bbox"]["x1"] > revenue["bbox"]["x0"]
    assert revenue["bbox"]["y1"] > revenue["bbox"]["y0"]
    assert "pdf_native:block" in revenue["provenance"]
