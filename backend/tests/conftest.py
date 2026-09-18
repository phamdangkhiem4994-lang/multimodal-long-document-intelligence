from __future__ import annotations

import pymupdf
import pytest


@pytest.fixture
def sample_native_pdf(tmp_path):
    path = tmp_path / "native.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Annual Report 2025")
    page.insert_text((72, 110), "Revenue was 120 million VND.")
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def sample_heading_pdf(tmp_path):
    path = tmp_path / "heading.pdf"
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "1. Results", fontsize=18)
    page1.insert_text((72, 115), "Revenue 2024: 100", fontsize=11)
    page1.insert_text((72, 135), "Revenue 2025: 120", fontsize=11)
    page2 = doc.new_page()
    page2.insert_text((72, 72), "2. Discussion", fontsize=18)
    page2.insert_text(
        (72, 115),
        "Revenue increased because export demand and pricing improved.",
        fontsize=11,
    )
    doc.save(path)
    doc.close()
    return path

