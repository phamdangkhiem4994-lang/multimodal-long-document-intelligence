"""Regression tests for native PDF table-cell text recovery."""

from types import SimpleNamespace

import pymupdf

from app.ingestion.layout import (
    _extract_table_rows_by_cell, extract_native, extract_tables, normalize_table_rows,
)
from app.models.document import BoundingBox


def test_native_table_uses_page_text_in_cells_not_corrupted_extract():
    cells = [
        (0, 0, 50, 20),
        (50, 0, 250, 20),
        (0, 20, 50, 40),
        (50, 20, 250, 40),
    ]
    expected = {
        cells[0]: "API",
        cells[1]: "Application Programming Interface",
        cells[2]: "GET",
        cells[3]: "Lấy dữ liệu từ máy chủ.",
    }

    class FakePage:
        def find_tables(self):
            return SimpleNamespace(tables=[table])

        def get_text(self, kind, *, clip=None, sort=False):
            if kind == "dict":
                return {"blocks": []}
            if kind == "words":
                return []
            assert kind == "text"
            assert sort is True
            return expected[tuple(clip)]

    table = SimpleNamespace(
        bbox=(0, 0, 250, 40),
        rows=[
            SimpleNamespace(cells=cells[:2]),
            SimpleNamespace(cells=cells[2:]),
        ],
        extract=lambda: [["API", "Appli cati Programmi Interf on ng ace"]],
    )

    result = extract_tables(FakePage())
    assert len(result) == 1
    assert result[0]["metadata"]["rows"] == [
        ["API", "Application Programming Interface"],
        ["GET", "Lấy dữ liệu từ máy chủ."],
    ]
    assert "Appli cati" not in result[0]["content"]


def test_merged_and_absent_cells_remain_aligned():
    cells = [(0, 0, 30, 20), None, (70, 0, 150, 20)]

    class FakePage:
        def find_tables(self):
            return SimpleNamespace(tables=[table])

        def get_text(self, kind, *, clip=None, sort=False):
            if kind == "dict":
                return {"blocks": []}
            if kind == "words":
                return []
            return "FE" if tuple(clip) == cells[0] else "Front-End"

    table = SimpleNamespace(
        bbox=(0, 0, 150, 20),
        rows=[SimpleNamespace(cells=cells)],
    )
    rows = extract_tables(FakePage())[0]["metadata"]["rows"]
    assert rows == [["FE", "Front-End"]]


def test_legacy_table_extract_fallback_and_internal_gaps():
    table = SimpleNamespace(
        bbox=(0, 0, 20, 20),
        extract=lambda: [["A", "", "B"], ["", "middle", ""]],
    )
    page = SimpleNamespace(find_tables=lambda: SimpleNamespace(tables=[table]),
                           get_text=lambda kind: {"blocks": []} if kind == "dict" else [])
    assert extract_tables(page)[0]["metadata"]["rows"] == [
        ["A", "", "B"],
        ["", "middle", ""],
    ]
    assert normalize_table_rows([["A", None, "B"]]) == [["A", "B"]]


def test_clipped_out_images_are_not_indexed_as_figures():
    boxes = [(865, 391, 0, 0), (1450, 132, 1316, 376), (20, 30, 50, 80)]
    page = SimpleNamespace(get_text=lambda kind: {
        "blocks": [{"type": 1, "bbox": rect} for rect in boxes]
    })
    elements = extract_native(page)
    assert len(elements) == 1
    assert BoundingBox.model_validate(elements[0]["bbox"]).width == 30


def test_cached_cell_words_preserve_clipped_extraction():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((20, 30), "130")
        page.insert_text((100, 30), "Annual revenue")
        page.insert_text((20, 70), "Boundary")
        table = SimpleNamespace(rows=[SimpleNamespace(cells=[
            (10, 10, 80, 40), (90, 10, 250, 40), (300, 10, 350, 40),
            (10, 50, 45, 80), None,
        ])])
        words = page.get_text("words", flags=pymupdf.TEXTFLAGS_TEXT)
        assert _extract_table_rows_by_cell(page, table, words) == _extract_table_rows_by_cell(page, table)
