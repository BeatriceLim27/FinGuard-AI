"""Unit tests for document source provenance."""

import csv
import tempfile
import unittest
from pathlib import Path

from app.ingestion.provenance import (
    MANIFEST_FIELDS,
    load_source_manifest,
    get_document_provenance,
)

from app.ingestion.registry import build_registry


class TestProvenance(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.manifest = self.root / "source_manifest.csv"

        self.sample = {
            "file_name": "sia_annual_report_fy2026.pdf",
            "source_organisation": "Test publisher",
            "source_url": "https://example.com/report",
            "direct_pdf_url": "",
            "publication_date": "",
            "download_date": "",
            "redistribution_status": "not_verified",
            "provenance_status": "official_listing_found",
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_manifest(self, records):
        with self.manifest.open(
            "w", encoding="utf-8", newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=MANIFEST_FIELDS,
            )

            writer.writeheader()
            writer.writerows(records)

    def test_load_manifest(self):
        self.write_manifest([self.sample])

        sources = load_source_manifest(self.manifest)

        self.assertEqual(len(sources), 1)
        self.assertIn(
            self.sample["file_name"], sources
        )

    def test_missing_manifest(self):
        sources = load_source_manifest(self.manifest)

        self.assertEqual(sources, {})

    def test_known_document(self):
        self.write_manifest([self.sample])

        sources = load_source_manifest(self.manifest)

        result = get_document_provenance(
            self.sample["file_name"], sources
        )

        self.assertEqual(
            result["source_url"],
            self.sample["source_url"],
        )

    def test_unknown_document(self):
        result = get_document_provenance(
            "unknown.pdf", {}
        )

        self.assertEqual(
            result["provenance_status"],
            "source_not_registered",
        )

        self.assertEqual(result["source_url"], "")

    def test_duplicate_manifest_filename(self):
        self.write_manifest(
            [self.sample, self.sample]
        )

        with self.assertRaises(ValueError):
            load_source_manifest(self.manifest)

    def test_invalid_headers(self):
        self.manifest.write_text(
            "wrong_header\nvalue\n",
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):
            load_source_manifest(self.manifest)

    def test_registry_integration(self):
        self.write_manifest([self.sample])

        sources = load_source_manifest(self.manifest)

        document = self.root / self.sample["file_name"]
        document.write_bytes(b"test document")

        records = build_registry(
            [document],
            project_root=self.root,
            sources=sources,
        )

        self.assertEqual(
            records[0]["source_url"],
            self.sample["source_url"],
        )

        self.assertEqual(
            records[0]["provenance_status"],
            "official_listing_found",
        )

    def test_ambiguous_filename(self):
        self.write_manifest([self.sample])
        sources = load_source_manifest(self.manifest)

        first_dir = self.root / "first"
        second_dir = self.root / "second"

        first_dir.mkdir()
        second_dir.mkdir()

        first = first_dir / self.sample["file_name"]
        second = second_dir / self.sample["file_name"]

        first.write_bytes(b"first document")
        second.write_bytes(b"second document")

        records = build_registry(
            [first, second],
            project_root=self.root,
            sources=sources,
        )

        for record in records:
            self.assertEqual(
                record["provenance_status"],
                "ambiguous_filename",
            )
            self.assertEqual(record["source_url"], "")


if __name__ == "__main__":
    unittest.main()
