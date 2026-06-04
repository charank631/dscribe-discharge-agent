"""
Tests for PDF parser functionality.
"""

import os
# pyrefly: ignore [missing-import]
import pytest
from ingestion.pdf_parser import PDFParser


PATIENT2_PDF = "data/patient 2.pdf"


def test_patient2_pdf_exists():
    assert os.path.exists(PATIENT2_PDF), f"Patient 2 PDF not found in data/ folder."


def test_get_document_info_patient2():
    parser = PDFParser()
    info = parser.get_document_info(PATIENT2_PDF)
    assert info["total_pages"] == 71


def test_patient2_is_image_only():
    """Patient 2 is a scanned PDF — pages should be image-only."""
    parser = PDFParser()
    text = parser.extract_text(PATIENT2_PDF, 0)
    assert parser.is_image_only(text), "Patient 2 page 0 should be image-only (scanned)"


def test_extract_all_text_caches():
    """Calling extract_all_text twice should use cache (fast second call)."""
    import time
    parser = PDFParser()
    start = time.time()
    parser.extract_all_text(PATIENT2_PDF)
    first_time = time.time() - start

    start = time.time()
    parser.extract_all_text(PATIENT2_PDF)
    second_time = time.time() - start

    # Second call should be significantly faster (cached)
    assert second_time < first_time * 0.1 or second_time < 0.05, \
        f"Cache not working: first={first_time:.3f}s, second={second_time:.3f}s"


def test_invalid_page_returns_empty():
    """Requesting a page beyond document length should return empty string."""
    parser = PDFParser()
    text = parser.extract_text(PATIENT2_PDF, 9999)
    assert text == ""


def test_nonexistent_pdf():
    """Nonexistent PDF should return 0 pages, not crash."""
    parser = PDFParser()
    info = parser.get_document_info("data/nonexistent.pdf")
    assert info["total_pages"] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
