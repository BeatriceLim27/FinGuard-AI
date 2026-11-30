
"""Unit tests for the FinGuard AI document registry"""

import tempfile
import unittest
from pathlib import Path

from app.ingestion.registry import (
    build_registry,
    calculate_sha256,
    classify_document,
    discover_documents,
    save_registry,
)


class TestDocumentRegistry(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_pdf_discovery(self):
        nested = self.root / "reports"
        nested.mkdir()

        (nested / "report.PDF").write_bytes(b"test")
        (nested / "notes.txt").write_text("Ignore me")

        documents = discover_documents([self.root])

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].name, "report.PDF")

    def test_annual_report_classification(self):
        result = classify_document(
            Path("sia_annual_report_fy2026.pdf")
        )

        self.assertEqual(
            result["company_name"], "Singapore Airlines"
        )
        self.assertEqual(
            result["document_type"], "annual_report"
        )
        self.assertEqual(
            result["reporting_period"], "FY2026"
        )

    def test_financial_statement_classification(self):
        result = classify_document(
            Path("singtel_financial_statements_fy2027_h1.pdf")
        )

        self.assertEqual(
            result["document_type"], "financial_statements"
        )
        self.assertEqual(
            result["reporting_period"], "FY2027_H1"
        )

    def test_operating_results_classification(self):
        result = classify_document(
            Path("sia_operating_results_2026_10.pdf")
        )

        self.assertEqual(
            result["document_type"], "operating_results"
        )
        self.assertEqual(
            result["reporting_period"], "2026-10"
        )

    def test_mas_classification(self):
        result = classify_document(
            Path("mas_financial_stability_review_2025.pdf")
        )

        self.assertEqual(
            result["document_type"],
            "financial_stability_review",
        )
        self.assertEqual(
            result["reporting_period"], "2025"
        )

    def test_unknown_document(self):
        result = classify_document(
            Path("unknown_document.pdf")
        )

        self.assertEqual(
            result["classification_status"], "needs_review"
        )

    def test_sha256(self):
        file_path = self.root / "report.pdf"
        file_path.write_bytes(b"abc")

        self.assertEqual(
            calculate_sha256(file_path),
            "ba7816bf8f01cfea414140de5dae2223"
            "b00361a396177a9cb410ff61f20015ad",
        )

    def test_duplicate_detection(self):
        first = self.root / "first.pdf"
        second = self.root / "second.pdf"

        first.write_bytes(b"identical content")
        second.write_bytes(b"identical content")

        records = build_registry(
            [first, second],
            project_root=self.root,
        )

        self.assertFalse(records[0]["is_duplicate"])
        self.assertTrue(records[1]["is_duplicate"])
        self.assertEqual(
            records[0]["document_id"],
            records[1]["document_id"],
        )
        self.assertEqual(
            records[1]["duplicate_of"], "first.pdf"
        )

    def test_csv_export(self):
        file_path = self.root / "report.pdf"
        file_path.write_bytes(b"test content")

        records = build_registry(
            [file_path],
            project_root=self.root,
        )

        output_path = self.root / "output" / "registry.csv"

        save_registry(records, output_path)

        self.assertTrue(output_path.exists())
        self.assertIn(
            "document_id",
            output_path.read_text(encoding="utf-8"),
        )


if __name__ == "__main__":
    unittest.main()
