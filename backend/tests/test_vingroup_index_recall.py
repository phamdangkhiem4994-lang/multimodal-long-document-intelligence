"""Optional real-index acceptance gate for annual-report citation recall.

Set MLDI_RUN_CORPUS_TESTS=1 and MLDI_VINGROUP_INDEX_PATH to a dedicated saved
index to run. There is deliberately no application/worktree data default.
Synthetic regression tests in the rest of the suite work without this fixture.
"""

from pathlib import Path
import os
import sys

import pytest

from app.indexing.indexer import HierarchicalIndexer
from app.query.pipeline import QueryPipeline
from app.retrieval.service import HybridRetrievalService


VINGROUP_REPORT = "1ac1c3bcb17f9c8ca23057e32672e28697b694822315c2b71c252b7f900bb1f6"


@pytest.mark.parametrize("enabled, explicit_path", [(None, None), ("1", None), (None, "unused.json")])
def test_corpus_fixture_requires_opt_in_and_explicit_path(tmp_path, monkeypatch, enabled, explicit_path):
    # A local application index must never implicitly activate corpus tests.
    local = tmp_path / "application-index.json"
    local.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "INDEX_PATH", local, raising=False)
    monkeypatch.delenv("MLDI_RUN_CORPUS_TESTS", raising=False)
    monkeypatch.delenv("MLDI_VINGROUP_INDEX_PATH", raising=False)
    if enabled:
        monkeypatch.setenv("MLDI_RUN_CORPUS_TESTS", enabled)
    if explicit_path:
        monkeypatch.setenv("MLDI_VINGROUP_INDEX_PATH", explicit_path)

    def must_not_load(_path):
        pytest.fail("Corpus index loaded without explicit opt-in and path")

    monkeypatch.setattr(HierarchicalIndexer, "load", must_not_load)
    with pytest.raises(pytest.skip.Exception):
        report_pipeline.__wrapped__()


def test_corpus_fixture_uses_only_explicit_index(tmp_path, monkeypatch):
    from types import SimpleNamespace

    configured = tmp_path / "dedicated-corpus.json"
    configured.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("MLDI_RUN_CORPUS_TESTS", "1")
    monkeypatch.setenv("MLDI_VINGROUP_INDEX_PATH", str(configured))
    loaded = []

    def fake_load(path):
        loaded.append(path)
        return SimpleNamespace(documents={VINGROUP_REPORT: {}})

    monkeypatch.setattr(HierarchicalIndexer, "load", fake_load)
    pipeline = report_pipeline.__wrapped__()
    assert isinstance(pipeline, QueryPipeline)
    assert loaded == [configured]


def test_corpus_fixture_fails_on_invalid_explicit_path(tmp_path, monkeypatch):
    monkeypatch.setenv("MLDI_RUN_CORPUS_TESTS", "1")
    monkeypatch.setenv("MLDI_VINGROUP_INDEX_PATH", str(tmp_path / "missing.json"))
    with pytest.raises(pytest.fail.Exception, match="not a file"):
        report_pipeline.__wrapped__()


@pytest.fixture(scope="module")
def report_pipeline():
    if os.environ.get("MLDI_RUN_CORPUS_TESTS") != "1":
        pytest.skip("Set MLDI_RUN_CORPUS_TESTS=1 to enable corpus tests")
    explicit_path = os.environ.get("MLDI_VINGROUP_INDEX_PATH", "").strip()
    if not explicit_path:
        pytest.skip("Set MLDI_VINGROUP_INDEX_PATH to a dedicated corpus index")
    index_path = Path(explicit_path).expanduser()
    if not index_path.is_file():
        pytest.fail(f"Configured Vingroup corpus index is not a file: {index_path}")
    index = HierarchicalIndexer.load(index_path)
    if VINGROUP_REPORT not in index.documents:
        pytest.fail("Real-index fixture exists but the Vingroup report was removed")
    return QueryPipeline(HybridRetrievalService(index))


@pytest.mark.parametrize("question, expected_text, expected_page", [
    ("Lợi nhuận sau thuế của Tập đoàn Vingroup năm 2024 là bao nhiêu tỷ đồng?", "5.276", 63),
    ("Ba lĩnh vực trọng tâm của Vingroup là gì?", "Thiện nguyện Xã hội", 65),
    ("So sánh doanh thu thuần của Vingroup năm 2024 so với năm 2023, tăng bao nhiêu tỷ đồng và bao nhiêu phần trăm?", "27.640", 63),
    ("Tỷ lệ biểu quyết và tỷ lệ lợi ích của Công ty Cổ phần Sản Xuất và Kinh Doanh VinFast là bao nhiêu?", "99,90%", 171),
])
def test_report_answers_recall_only_cited_page(report_pipeline, question, expected_text, expected_page):
    result = report_pipeline.run(question, document_id=VINGROUP_REPORT)
    assert result["grounding_status"] == "grounded"
    assert expected_text in result["answer"]
    assert result["pages"] == [expected_page]
    ids = result["metadata"]["answer_evidence_ids"]
    assert ids
    by_id = {item["evidence_id"]: item for item in result["evidence"]}
    assert all(by_id[eid]["page"] == expected_page for eid in ids)
    assert result["metadata"]["evidence_sufficiency"]["sufficient"] is True
    assert not result["metadata"]["evidence_sufficiency"]["missing"]

    if "So sánh doanh thu" in question:
        assert all(value in result["answer"] for value in ("189.068", "161.428", "17,1%"))
        assert result["metadata"]["synthesis"]["status"] == "supported"
        assert result["metadata"]["selected_cells"] == []
        claims = result["metadata"]["synthesis"]["claims"]
        assert all(ref["row_index"] is None and ref["column_index"] is None
                   for claim in claims for ref in claim["source_refs"])
    if "VinFast" in question:
        assert "50,62%" in result["answer"]
        cells = result["metadata"]["selected_cells"]
        assert [(x["row_index"], x["column_index"], x["value"]) for x in cells] == [
            (4, 3, "99,90"), (4, 4, "50,62")
        ]
        assert cells[0]["bbox"]["x0"] == pytest.approx(215.58099365234375)
        assert cells[1]["bbox"]["x0"] == pytest.approx(279.72698974609375)
