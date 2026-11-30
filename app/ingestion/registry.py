"""Document discovery, classification and registration for FinGuard AI."""

import csv
import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from app.ingestion.provenance import (
    PROVENANCE_FIELDS,
    load_source_manifest,
    get_document_provenance,
)

# Resolve the project root without hardcoding a local file path.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENT_DIRECTORIES = [
    PROJECT_ROOT / "data" / "research_documents",
    PROJECT_ROOT / "data" / "sample_documents",
]

REGISTRY_PATH = (
    PROJECT_ROOT / "data" / "processed" / "document_registry.csv"
)

SOURCE_MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "source_manifest.csv"
)

COMPANIES = {
    "sia": ("Singapore Airlines", "C6L"),
    "singtel": ("Singtel", "Z74"),
    "mas": ("Monetary Authority of Singapore", ""),
}

REGISTRY_FIELDS = [
    "document_id",
    "company_name",
    "ticker",
    "document_type",
    "reporting_period",
    "file_name",
    "relative_path",
    "file_size_bytes",
    "sha256",
    *PROVENANCE_FIELDS,
    "registered_at",
    "classification_status",
    "is_duplicate",
    "duplicate_of",
]


def discover_documents(directories):
    """Recursively discover PDF files."""

    documents = []

    for directory in directories:
        if directory.exists():
            documents.extend(
                path
                for path in directory.rglob("*")
                if path.is_file()
                and path.suffix.lower() == ".pdf"
            )

    return sorted(set(documents))


def calculate_sha256(file_path):
    """Generate a SHA-256 fingerprint for a file."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def classify_document(file_path):
    """Infer document metadata from its filename."""

    filename = file_path.stem.lower()
    prefix = filename.split("_")[0]

    company_name, ticker = COMPANIES.get(
        prefix, ("Unknown", "")
    )

    document_type = "unknown"

    if "annual_report" in filename:
        document_type = "annual_report"

    elif "financial_statements" in filename:
        document_type = "financial_statements"

    elif "operating_results" in filename:
        document_type = "operating_results"

    elif "financial_stability_review" in filename:
        document_type = "financial_stability_review"

    elif "announcement" in filename:
        document_type = "announcement"

    reporting_period = ""

    fiscal_year = re.search(
        r"fy(\d{4})(?:_(h[12]|q[1-4]))?",
        filename,
    )

    calendar_month = re.search(
        r"(?<!\d)(20\d{2})_(0[1-9]|1[0-2])(?!\d)",
        filename,
    )

    calendar_year = re.search(r"20\d{2}", filename)

    if fiscal_year:
        reporting_period = f"FY{fiscal_year.group(1)}"

        if fiscal_year.group(2):
            reporting_period += (
                f"_{fiscal_year.group(2).upper()}"
            )

    elif document_type == "operating_results" and calendar_month:
        reporting_period = (
            f"{calendar_month.group(1)}-"
            f"{calendar_month.group(2)}"
        )

    elif document_type == "financial_stability_review" and calendar_year:
        reporting_period = calendar_year.group()

    classification_status = "inferred"

    if (
        company_name == "Unknown"
        or document_type == "unknown"
    ):
        classification_status = "needs_review"

    return {
        "company_name": company_name,
        "ticker": ticker,
        "document_type": document_type,
        "reporting_period": reporting_period,
        "classification_status": classification_status,
    }

def build_registry(
    documents,
    project_root=PROJECT_ROOT,
    sources=None,
):
    """Create document records with source provenance."""

    records = []
    seen_hashes = {}

    if sources is None:
        sources = {}

    # Count filenames to avoid ambiguous source matching.
    filename_counts = {}

    for file_path in documents:
        filename_counts[file_path.name] = (
            filename_counts.get(file_path.name, 0) + 1
        )

    registered_at = datetime.now(
        timezone.utc
    ).isoformat()

    for file_path in documents:
        file_hash = calculate_sha256(file_path)
        metadata = classify_document(file_path)

        if filename_counts[file_path.name] > 1:
            provenance = get_document_provenance(
                file_path.name, {}
            )
            provenance["provenance_status"] = (
                "ambiguous_filename"
            )
        else:
            provenance = get_document_provenance(
                file_path.name, sources
            )

        document_id = f"doc_{file_hash}"

        duplicate_of = seen_hashes.get(file_hash, "")

        record = {
            "document_id": document_id,
            **metadata,
            "file_name": file_path.name,
            "relative_path": file_path.relative_to(
                project_root
            ).as_posix(),
            "file_size_bytes": file_path.stat().st_size,
            "sha256": file_hash,
            **provenance,
            "registered_at": registered_at,
            "is_duplicate": bool(duplicate_of),
            "duplicate_of": duplicate_of,
        }

        if file_hash not in seen_hashes:
            seen_hashes[file_hash] = record["relative_path"]

        records.append(record)

    return records

def save_registry(records, output_path):
    """Save document records as a CSV file."""

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=REGISTRY_FIELDS
        )

        writer.writeheader()
        writer.writerows(records)



def main():
    """Run the document registration workflow."""

    documents = discover_documents(DOCUMENT_DIRECTORIES)

    sources = load_source_manifest(SOURCE_MANIFEST_PATH)

    records = build_registry(
        documents,
        sources=sources,
    )

    save_registry(records, REGISTRY_PATH)

    duplicate_count = sum(
        record["is_duplicate"]
        for record in records
    )

    review_count = sum(
        record["classification_status"] == "needs_review"
        for record in records
    )

    source_count = sum(
        bool(record["source_url"])
        for record in records
    )

    print("\n=== FinGuard AI | Document Registry ===\n")

    for record in records:
        print(
            f"{record['company_name']} | "
            f"{record['document_type']} | "
            f"{record['reporting_period']} | "
            f"{record['file_name']}"
        )

    print("\n--- Registration Summary ---")
    print(f"Documents discovered: {len(documents)}")
    print(f"Unique documents: {len(records) - duplicate_count}")
    print(f"Exact duplicates: {duplicate_count}")
    print(f"Classifications requiring review: {review_count}")
    print(f"Documents with source URLs: {source_count}")
    print(
        f"Documents without source URLs: "
        f"{len(records) - source_count}"
    )
    print(f"Registry saved to: {REGISTRY_PATH}")


if __name__ == "__main__":
    main()
