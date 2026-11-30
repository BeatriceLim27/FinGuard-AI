"""
FinGuard AI - Page-aware document chunking.

Transforms extracted PDF text into searchable
passages while preserving source metadata.

No external dependencies are required.
"""

import argparse
import csv
import hashlib

from pathlib import Path

from app.ingestion.registry import PROJECT_ROOT
from app.ingestion.pdf_extractor import extract_document


REGISTRY_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "document_registry.csv"
)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
CHUNK_VERSION = "1.0.0"


def split_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP,
):
    """Split text while preferring line boundaries."""

    if chunk_size < 1:
        raise ValueError("Chunk size must be positive.")

    if not 0 <= overlap < chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    if not text.strip():
        return []

    chunks = []
    start = 0

    while start < len(text):

        end = min(
            start + chunk_size,
            len(text),
        )

        if end < len(text):

            # Prefer a line boundary in the latter
            # half of the proposed chunk.
            boundary = text.rfind(
                "\n",
                start + chunk_size // 2,
                end,
            )

            if boundary > start + overlap:
                end = boundary + 1

            else:
                # Otherwise prefer a word boundary.
                boundary = text.rfind(
                    " ",
                    start + chunk_size // 2,
                    end,
                )

                if boundary > start + overlap:
                    end = boundary + 1

        raw_content = text[start:end]
        content = raw_content.strip()

        if content:

            leading_spaces = (
                len(raw_content)
                - len(raw_content.lstrip())
            )

            trailing_spaces = (
                len(raw_content)
                - len(raw_content.rstrip())
            )

            chunks.append({
                "text": content,
                "char_start": start + leading_spaces,
                "char_end": end - trailing_spaces,
            })

        if end >= len(text):
            break

        start = max(
            start + 1,
            end - overlap,
        )

    return chunks


def load_document_metadata(
    document_name,
    registry_path=REGISTRY_PATH,
):
    """Retrieve one document's existing registry record."""

    registry_path = Path(registry_path)

    with registry_path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        matches = [
            row
            for row in csv.DictReader(file)
            if row["file_name"] == document_name
        ]

    if not matches:
        raise ValueError(
            f"Document not registered: {document_name}"
        )

    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous document: {document_name}"
        )

    return matches[0]


def create_chunks(
    document,
    metadata,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP,
):
    """Create searchable chunks with source references."""

    if document["status"] != "complete":
        raise ValueError(
            "Cannot index an incomplete extraction."
        )

    if (
        document["document_hash"]
        != metadata["sha256"]
    ):
        raise ValueError(
            "Document hash does not match registry. "
            "Refresh the document registry."
        )

    chunks = []

    for page in document["pages"]:

        page_number = page["page_number"]

        passages = split_text(
            page["text"],
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for index, passage in enumerate(
            passages,
            start=1,
        ):

            identity = (
                f"{document['document_hash']}:"
                f"{document['extraction_version']}:"
                f"{CHUNK_VERSION}:"
                f"{chunk_size}:{overlap}:"
                f"{page_number}:"
                f"{passage['char_start']}:"
                f"{passage['char_end']}"
            )

            chunk_id = hashlib.sha256(
                identity.encode("utf-8")
            ).hexdigest()

            chunks.append({
                "chunk_id": chunk_id,
                "document_id": metadata["document_id"],
                "document_hash": document["document_hash"],
                "document_name": document["document_name"],
                "company_name": metadata["company_name"],
                "ticker": metadata.get("ticker", ""),
                "document_type": metadata["document_type"],
                "reporting_period": metadata["reporting_period"],
                "source_url": metadata.get("source_url", ""),
                "pdf_page_number": page_number,
                "chunk_index": index,
                "char_start": passage["char_start"],
                "char_end": passage["char_end"],
                "chunk_version": CHUNK_VERSION,
                "verification_status": "unverified",
                "text": passage["text"],
            })

    return chunks


def main():

    parser = argparse.ArgumentParser(
        description="FinGuard AI Document Chunking"
    )

    parser.add_argument(
        "--document",
        required=True,
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=CHUNK_SIZE,
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=CHUNK_OVERLAP,
    )

    args = parser.parse_args()

    metadata = load_document_metadata(
        args.document
    )

    pdf_path = (
        PROJECT_ROOT / metadata["relative_path"]
    )

    document, cache_hit = extract_document(
        pdf_path
    )

    chunks = create_chunks(
        document,
        metadata,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

    print("\n=== FinGuard AI | Document Chunking ===\n")

    print("Document:", document["document_name"])
    print("Company:", metadata["company_name"])
    print("Reporting period:", metadata["reporting_period"])
    print("PDF pages:", document["total_pdf_pages"])
    print("Extraction cache hit:", cache_hit)
    print("Chunk size:", args.chunk_size)
    print("Overlap:", args.overlap)
    print("Total chunks:", len(chunks))

    if chunks:

        lengths = [
            len(chunk["text"])
            for chunk in chunks
        ]

        print(
            "Average chunk length:",
            round(sum(lengths) / len(lengths), 1),
        )

        print("Maximum chunk length:", max(lengths))

        print(
            "Unique chunk IDs:",
            len({c["chunk_id"] for c in chunks}),
        )

        print("\n=== Sample Chunk ===\n")

        sample = next(
            (
                chunk
                for chunk in chunks
                if chunk["pdf_page_number"] == 2
            ),
            chunks[0],
        )

        for key, value in sample.items():

            if key != "text":
                print(f"{key}: {value}")

        print("\nEvidence text:\n")
        print(sample["text"])

    else:
        print("Warning: No searchable text found.")

    print("\nChunking completed.")


if __name__ == "__main__":
    main()
