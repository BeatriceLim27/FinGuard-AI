"""
FinGuard AI - Lightweight PDF Extraction.

Extracts and caches page-level text for RAG.
Supports targeted layout and table extraction
for financial evidence verification.
"""

import argparse
import hashlib
import json
import logging
import os
import tempfile

from pathlib import Path

import pdfplumber

from app.ingestion.registry import (
    PROJECT_ROOT,
    DOCUMENT_DIRECTORIES,
    discover_documents,
)


EXTRACTION_DIR = (
    PROJECT_ROOT / "data" / "processed" / "extracted"
)

EXTRACTION_VERSION = "1.0.0"

logger = logging.getLogger(__name__)


def document_hash(pdf_path):
    """Generate a SHA-256 document fingerprint."""

    with Path(pdf_path).open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def save_json(data, output_path):
    """Save compact JSON using an atomic file replacement."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            delete=False,
        ) as file:

            temporary_path = Path(file.name)

            json.dump(
                data,
                file,
                ensure_ascii=False,
                separators=(",", ":"),
            )

        os.replace(temporary_path, output_path)

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def extract_document(
    pdf_path,
    max_pages=None,
    cache_dir=EXTRACTION_DIR,
    force=False,
):
    """Extract and cache page-level PDF text."""

    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    if max_pages is not None and max_pages < 1:
        raise ValueError("max_pages must be positive.")

    fingerprint = document_hash(pdf_path)

    scope = (
        "full"
        if max_pages is None
        else f"first_{max_pages}"
    )

    cache_path = Path(cache_dir) / (
        f"{fingerprint}"
        f"_v{EXTRACTION_VERSION}"
        f"_{scope}.json"
    )

    # Reuse previously extracted content.
    if cache_path.exists() and not force:

        try:
            cached = json.loads(
                cache_path.read_text(encoding="utf-8")
            )

            if (
                cached["document_hash"] == fingerprint
                and cached["extraction_version"]
                == EXTRACTION_VERSION
                and cached["extraction_engine_version"]
                == pdfplumber.__version__
                and cached["scope"] == scope
                and cached["status"] == "complete"
                and len(cached["pages"])
                == cached["extracted_page_count"]
            ):
                return {
                    **cached,
                    "document_name": pdf_path.name,
                }, True

        except (OSError, ValueError, KeyError, TypeError):
            logger.warning(
                "Invalid extraction cache: %s",
                cache_path.name,
            )

    pages = []
    failed_pages = []

    with pdfplumber.open(pdf_path) as pdf:

        total_pages = len(pdf.pages)

        selected_pages = (
            pdf.pages
            if max_pages is None
            else pdf.pages[:max_pages]
        )

        for page in selected_pages:

            try:
                text = page.extract_text() or ""

                pages.append({
                    "page_number": page.page_number,
                    "text": text,
                    "has_text": bool(text.strip()),
                })

            except Exception as error:

                failed_pages.append(page.page_number)

                logger.warning(
                    "Page %s extraction failed: %s",
                    page.page_number,
                    error,
                )

            finally:
                page.close()

    result = {
        "document_name": pdf_path.name,
        "document_hash": fingerprint,
        "extraction_version": EXTRACTION_VERSION,
        "extraction_engine": "pdfplumber",
        "extraction_engine_version": pdfplumber.__version__,
        "scope": scope,
        "total_pdf_pages": total_pages,
        "extracted_page_count": len(pages),
        "pages_without_text": [
            page["page_number"]
            for page in pages
            if not page["has_text"]
        ],
        "failed_pages": failed_pages,
        "status": (
            "incomplete"
            if failed_pages
            else "complete"
        ),
        "verification_status": "unverified",
        "pages": pages,
    }

    # Do not cache incomplete extractions as successful.
    if not failed_pages:
        save_json(result, cache_path)

    return result, False


def extract_financial_page(
    pdf_path,
    page_number,
    include_tables=True,
):
    """Extract detailed evidence from one selected PDF page."""

    pdf_path = Path(pdf_path)

    with pdfplumber.open(pdf_path) as pdf:

        if not 1 <= page_number <= len(pdf.pages):
            raise ValueError("Invalid PDF page number.")

        page = pdf.pages[page_number - 1]

        tables = []
        warnings = []

        if include_tables:

            try:
                for table in page.find_tables():

                    tables.append({
                        "bounding_box": list(table.bbox),
                        "rows": table.extract(),
                    })

            except Exception as error:
                warnings.append(
                    f"Table extraction failed: {error}"
                )

        if tables:
            warnings.append(
                "Raw tables require numerical "
                "and structural verification."
            )

        return {
            "document_name": pdf_path.name,
            "document_hash": document_hash(pdf_path),
            "page_number": page_number,
            "text": page.extract_text() or "",
            "layout_text": (
                page.extract_text(layout=True) or ""
            ),
            "tables": tables,
            "warnings": warnings,
            "verification_status": "unverified",
        }


def main():

    parser = argparse.ArgumentParser(
        description="FinGuard AI PDF Extraction"
    )

    parser.add_argument(
        "--document",
        required=True,
    )

    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--force",
        action="store_true",
    )

    args = parser.parse_args()

    matches = [
        path
        for path in discover_documents(
            DOCUMENT_DIRECTORIES
        )
        if path.name == args.document
    ]

    if len(matches) != 1:
        parser.error(
            "Document missing or filename ambiguous."
        )

    result, cache_hit = extract_document(
        matches[0],
        max_pages=args.max_pages,
        force=args.force,
    )

    print("\n=== FinGuard AI | PDF Extraction ===\n")

    print("Document:", result["document_name"])
    print("Total pages:", result["total_pdf_pages"])
    print("Extracted pages:", result["extracted_page_count"])
    print("Scope:", result["scope"])
    print("Cache hit:", cache_hit)
    print("Pages without text:", result["pages_without_text"])
    print("Failed pages:", result["failed_pages"])
    print("Status:", result["status"])
    print("Verification:", result["verification_status"])

    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
