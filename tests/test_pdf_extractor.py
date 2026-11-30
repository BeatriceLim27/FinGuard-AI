"""
Automated tests for FinGuard AI PDF extraction.

Uses mocked PDF pages to avoid dependencies on
large research documents or external services.
"""

from unittest.mock import MagicMock, patch

import pytest

from app.ingestion.pdf_extractor import (
    document_hash,
    extract_document,
    extract_financial_page,
)


@pytest.fixture
def sample_pdf(tmp_path):
    """Create a temporary file for mocked PDF tests."""

    path = tmp_path / "sample.pdf"

    path.write_bytes(b"FinGuard AI test document")

    return path


@pytest.fixture
def mock_pdf():
    """Create a mock PDF containing two pages."""

    page_one = MagicMock()
    page_one.page_number = 1
    page_one.extract_text.return_value = (
        "Operating revenue increased."
    )
    page_one.find_tables.return_value = []

    page_two = MagicMock()
    page_two.page_number = 2
    page_two.extract_text.return_value = (
        "Financial risk disclosures."
    )
    page_two.find_tables.return_value = []

    pdf = MagicMock()
    pdf.pages = [page_one, page_two]

    pdf.__enter__.return_value = pdf

    return pdf


def test_document_hash_is_consistent(sample_pdf):

    assert document_hash(sample_pdf) == document_hash(
        sample_pdf
    )


def test_document_hash_changes_with_content(sample_pdf):

    original_hash = document_hash(sample_pdf)

    sample_pdf.write_bytes(b"Updated financial document")

    assert document_hash(sample_pdf) != original_hash


def test_missing_document(tmp_path):

    with pytest.raises(FileNotFoundError):

        extract_document(
            tmp_path / "missing.pdf",
            cache_dir=tmp_path / "cache",
        )


def test_invalid_file_type(tmp_path):

    path = tmp_path / "sample.txt"
    path.write_text("Not a PDF")

    with pytest.raises(ValueError):

        extract_document(
            path,
            cache_dir=tmp_path / "cache",
        )


def test_invalid_max_pages(sample_pdf, tmp_path):

    with pytest.raises(ValueError):

        extract_document(
            sample_pdf,
            max_pages=0,
            cache_dir=tmp_path / "cache",
        )


def test_full_extraction(
    sample_pdf,
    mock_pdf,
    tmp_path,
):

    with patch(
        "app.ingestion.pdf_extractor.pdfplumber.open",
        return_value=mock_pdf,
    ):

        result, cache_hit = extract_document(
            sample_pdf,
            cache_dir=tmp_path / "cache",
        )

    assert cache_hit is False
    assert result["total_pdf_pages"] == 2
    assert result["extracted_page_count"] == 2
    assert result["status"] == "complete"
    assert result["verification_status"] == "unverified"

    assert result["pages"][0]["page_number"] == 1
    assert result["pages"][1]["page_number"] == 2


def test_partial_extraction(
    sample_pdf,
    mock_pdf,
    tmp_path,
):

    with patch(
        "app.ingestion.pdf_extractor.pdfplumber.open",
        return_value=mock_pdf,
    ):

        result, _ = extract_document(
            sample_pdf,
            max_pages=1,
            cache_dir=tmp_path / "cache",
        )

    assert result["scope"] == "first_1"
    assert result["total_pdf_pages"] == 2
    assert result["extracted_page_count"] == 1


def test_cache_reuse(
    sample_pdf,
    mock_pdf,
    tmp_path,
):

    cache_dir = tmp_path / "cache"

    with patch(
        "app.ingestion.pdf_extractor.pdfplumber.open",
        return_value=mock_pdf,
    ) as mock_open:

        first_result, first_hit = extract_document(
            sample_pdf,
            cache_dir=cache_dir,
        )

        second_result, second_hit = extract_document(
            sample_pdf,
            cache_dir=cache_dir,
        )

    assert first_hit is False
    assert second_hit is True
    assert first_result == second_result

    # The PDF should only be opened once.
    assert mock_open.call_count == 1


def test_force_reextraction(
    sample_pdf,
    mock_pdf,
    tmp_path,
):

    cache_dir = tmp_path / "cache"

    with patch(
        "app.ingestion.pdf_extractor.pdfplumber.open",
        return_value=mock_pdf,
    ) as mock_open:

        extract_document(
            sample_pdf,
            cache_dir=cache_dir,
        )

        _, cache_hit = extract_document(
            sample_pdf,
            cache_dir=cache_dir,
            force=True,
        )

    assert cache_hit is False
    assert mock_open.call_count == 2


def test_blank_page(
    sample_pdf,
    mock_pdf,
    tmp_path,
):

    mock_pdf.pages[0].extract_text.return_value = ""

    with patch(
        "app.ingestion.pdf_extractor.pdfplumber.open",
        return_value=mock_pdf,
    ):

        result, _ = extract_document(
            sample_pdf,
            cache_dir=tmp_path / "cache",
        )

    assert result["pages_without_text"] == [1]
    assert result["pages"][0]["has_text"] is False


def test_failed_page_not_cached(
    sample_pdf,
    mock_pdf,
    tmp_path,
):

    mock_pdf.pages[0].extract_text.side_effect = (
        RuntimeError("Extraction failed")
    )

    cache_dir = tmp_path / "cache"

    with patch(
        "app.ingestion.pdf_extractor.pdfplumber.open",
        return_value=mock_pdf,
    ):

        result, cache_hit = extract_document(
            sample_pdf,
            cache_dir=cache_dir,
        )

    assert cache_hit is False
    assert result["status"] == "incomplete"
    assert result["failed_pages"] == [1]

    assert list(cache_dir.glob("*.json")) == []


def test_targeted_financial_page(
    sample_pdf,
    mock_pdf,
):

    with patch(
        "app.ingestion.pdf_extractor.pdfplumber.open",
        return_value=mock_pdf,
    ):

        result = extract_financial_page(
            sample_pdf,
            page_number=2,
        )

    assert result["page_number"] == 2

    assert result["text"] == (
        "Financial risk disclosures."
    )

    assert result["verification_status"] == "unverified"


def test_invalid_financial_page(
    sample_pdf,
    mock_pdf,
):

    with patch(
        "app.ingestion.pdf_extractor.pdfplumber.open",
        return_value=mock_pdf,
    ):

        with pytest.raises(ValueError):

            extract_financial_page(
                sample_pdf,
                page_number=3,
            )
