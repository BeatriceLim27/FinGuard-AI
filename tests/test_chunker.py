"""
Automated tests for FinGuard AI document chunking.

Tests chunk boundaries, metadata preservation,
deterministic identifiers and evidence traceability.
"""

import csv

import pytest

from app.rag.chunker import (
    split_text,
    create_chunks,
    load_document_metadata,
)


@pytest.fixture
def sample_document():

    return {
        "document_name": "sample_financial_report.pdf",
        "document_hash": "sample_hash",
        "extraction_version": "1.0.0",
        "status": "complete",
        "pages": [
            {
                "page_number": 1,
                "text": (
                    "Operating revenue increased. "
                    "Operating expenses remained stable. "
                ) * 30,
            },
            {
                "page_number": 2,
                "text": (
                    "The company disclosed liquidity "
                    "and refinancing risks."
                ),
            },
            {
                "page_number": 3,
                "text": "",
            },
        ],
    }


@pytest.fixture
def sample_metadata():

    return {
        "document_id": "doc_sample_hash",
        "sha256": "sample_hash",
        "company_name": "Sample Company",
        "ticker": "TEST",
        "document_type": "financial_statements",
        "reporting_period": "FY2026",
        "source_url": "https://example.com/report",
        "file_name": "sample_financial_report.pdf",
    }


def test_empty_text():

    assert split_text("") == []
    assert split_text("   \n  ") == []


def test_short_text():

    text = "Operating revenue increased."

    chunks = split_text(text)

    assert len(chunks) == 1
    assert chunks[0]["text"] == text


@pytest.mark.parametrize(
    "chunk_size, overlap",
    [
        (0, 0),
        (-1, 0),
        (100, -1),
        (100, 100),
        (100, 150),
    ],
)
def test_invalid_configuration(chunk_size, overlap):

    with pytest.raises(ValueError):

        split_text(
            "Financial disclosure",
            chunk_size=chunk_size,
            overlap=overlap,
        )


def test_maximum_chunk_length():

    text = "Financial risk disclosure. " * 100

    chunks = split_text(
        text,
        chunk_size=100,
        overlap=15,
    )

    assert len(chunks) > 1

    assert all(
        len(chunk["text"]) <= 100
        for chunk in chunks
    )


def test_character_positions():

    text = "  Financial disclosure.\n" * 50

    chunks = split_text(
        text,
        chunk_size=100,
        overlap=15,
    )

    for chunk in chunks:

        original = text[
            chunk["char_start"]:chunk["char_end"]
        ]

        assert original == chunk["text"]


def test_overlap_preserves_context():

    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 10

    chunks = split_text(
        text,
        chunk_size=50,
        overlap=10,
    )

    for previous, current in zip(
        chunks,
        chunks[1:],
    ):

        assert (
            previous["text"][-10:]
            == current["text"][:10]
        )


def test_no_content_loss():

    text = (
        "Revenue increased.\n"
        "Operating expenses remained stable.\n"
    ) * 50

    chunks = split_text(
        text,
        chunk_size=100,
        overlap=15,
    )

    covered_positions = set()

    for chunk in chunks:

        covered_positions.update(
            range(
                chunk["char_start"],
                chunk["char_end"],
            )
        )

    assert all(
        index in covered_positions
        for index, character in enumerate(text)
        if not character.isspace()
    )


def test_metadata_preservation(
    sample_document,
    sample_metadata,
):

    chunks = create_chunks(
        sample_document,
        sample_metadata,
    )

    for chunk in chunks:

        assert chunk["company_name"] == "Sample Company"
        assert chunk["ticker"] == "TEST"
        assert chunk["reporting_period"] == "FY2026"
        assert chunk["document_hash"] == "sample_hash"

        assert (
            chunk["source_url"]
            == sample_metadata["source_url"]
        )

        assert (
            chunk["verification_status"]
            == "unverified"
        )


def test_page_references(
    sample_document,
    sample_metadata,
):

    chunks = create_chunks(
        sample_document,
        sample_metadata,
    )

    for chunk in chunks:

        page_number = chunk["pdf_page_number"]

        original_page = sample_document["pages"][
            page_number - 1
        ]

        original_text = original_page["text"][
            chunk["char_start"]:chunk["char_end"]
        ]

        assert chunk["text"] == original_text


def test_blank_pages_skipped(
    sample_document,
    sample_metadata,
):

    chunks = create_chunks(
        sample_document,
        sample_metadata,
    )

    assert all(
        chunk["pdf_page_number"] != 3
        for chunk in chunks
    )


def test_deterministic_chunk_ids(
    sample_document,
    sample_metadata,
):

    first = create_chunks(
        sample_document,
        sample_metadata,
    )

    second = create_chunks(
        sample_document,
        sample_metadata,
    )

    assert first == second


def test_unique_chunk_ids(
    sample_document,
    sample_metadata,
):

    chunks = create_chunks(
        sample_document,
        sample_metadata,
    )

    ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    assert len(ids) == len(set(ids))


def test_incomplete_extraction_rejected(
    sample_document,
    sample_metadata,
):

    sample_document["status"] = "incomplete"

    with pytest.raises(ValueError):

        create_chunks(
            sample_document,
            sample_metadata,
        )


def test_hash_mismatch_rejected(
    sample_document,
    sample_metadata,
):

    sample_metadata["sha256"] = "incorrect_hash"

    with pytest.raises(ValueError):

        create_chunks(
            sample_document,
            sample_metadata,
        )


def test_load_document_metadata(
    tmp_path,
    sample_metadata,
):

    registry_path = tmp_path / "registry.csv"

    with registry_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(sample_metadata),
        )

        writer.writeheader()
        writer.writerow(sample_metadata)

    result = load_document_metadata(
        sample_metadata["file_name"],
        registry_path=registry_path,
    )

    assert result == sample_metadata
