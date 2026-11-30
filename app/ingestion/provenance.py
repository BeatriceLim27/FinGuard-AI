"""Source provenance management for FinGuard AI."""

import csv
from pathlib import Path


PROVENANCE_FIELDS = [
    "source_organisation",
    "source_url",
    "direct_pdf_url",
    "publication_date",
    "download_date",
    "redistribution_status",
    "provenance_status",
]

MANIFEST_FIELDS = [
    "file_name",
    *PROVENANCE_FIELDS,
]


def load_source_manifest(manifest_path):
    """Load source metadata indexed by filename."""

    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        return {}

    sources = {}

    with manifest_path.open(
        encoding="utf-8-sig", newline=""
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames != MANIFEST_FIELDS:
            raise ValueError(
                "Invalid source manifest headers."
            )

        for row in reader:

            if None in row or None in row.values():
                raise ValueError(
                    f"Invalid CSV row: {reader.line_num}"
                )

            filename = row["file_name"].strip()

            if not filename:
                raise ValueError(
                    "Manifest contains an empty filename."
                )

            if filename in sources:
                raise ValueError(
                    f"Duplicate manifest filename: {filename}"
                )

            sources[filename] = {
                field: row[field].strip()
                for field in PROVENANCE_FIELDS
            }

    return sources


def get_document_provenance(filename, sources):
    """Return source metadata or explicit unknown values."""

    if filename in sources:
        return {
            field: sources[filename][field]
            for field in PROVENANCE_FIELDS
        }

    return {
        "source_organisation": "",
        "source_url": "",
        "direct_pdf_url": "",
        "publication_date": "",
        "download_date": "",
        "redistribution_status": "not_verified",
        "provenance_status": "source_not_registered",
    }
