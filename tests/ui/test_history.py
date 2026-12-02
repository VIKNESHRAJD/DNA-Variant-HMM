
"""
GeneInsight AI - History and Report Tests.

Uses temporary databases and illustrative data.
Does not modify the real prediction history.
"""

import tempfile
import unittest

from pathlib import Path

from application.history import (
    HistoryDatabase,
    matching_explanation
)

from application.report_generator import (
    generate_pdf
)


class HistoryTests(unittest.TestCase):

    def setUp(self):

        self.folder = tempfile.TemporaryDirectory()

        self.path = (
            Path(self.folder.name)
            / "test_history.sqlite3"
        )

        self.database = HistoryDatabase(
            self.path
        )

        self.payload = {
            "example": "Test variant"
        }

    def tearDown(self):

        self.folder.cleanup()

    def test_save_and_retrieve(self):

        record_id, inserted = self.database.save(
            "Single",
            "chr1:101 A>G",
            "Test prediction",
            self.payload
        )

        self.assertTrue(inserted)

        record = self.database.get_record(
            record_id
        )

        self.assertEqual(
            record["payload"],
            self.payload
        )

    def test_duplicate_prevention(self):

        first_id, _ = self.database.save(
            "Single",
            "Example",
            "Test",
            self.payload
        )

        second_id, inserted = self.database.save(
            "Single",
            "Example",
            "Test",
            self.payload
        )

        self.assertEqual(
            first_id,
            second_id
        )

        self.assertFalse(inserted)

        self.assertEqual(
            self.database.statistics()["total"],
            1
        )

    def test_persistence(self):

        record_id, _ = self.database.save(
            "Single",
            "Example",
            "Test",
            self.payload
        )

        reopened = HistoryDatabase(
            self.path
        )

        self.assertIsNotNone(
            reopened.get_record(record_id)
        )

    def test_search(self):

        self.database.save(
            "Single",
            "chr17:123456 A>G",
            "Test",
            self.payload
        )

        records = self.database.list_records(
            search="chr17"
        )

        self.assertEqual(
            len(records), 1
        )

        self.assertEqual(
            len(
                self.database.list_records(
                    search="chr22"
                )
            ),
            0
        )

    def test_filter(self):

        self.database.save(
            "Single",
            "Example",
            "Test",
            self.payload
        )

        self.database.save(
            "Batch",
            "sample.csv",
            "Test",
            self.payload
        )

        records = self.database.list_records(
            kind="Batch"
        )

        self.assertEqual(
            len(records), 1
        )

        self.assertEqual(
            records[0]["kind"],
            "Batch"
        )

    def test_delete(self):

        record_id, _ = self.database.save(
            "Single",
            "Example",
            "Test",
            self.payload
        )

        self.assertTrue(
            self.database.delete(record_id)
        )

        self.assertIsNone(
            self.database.get_record(record_id)
        )

    def test_clear(self):

        self.database.save(
            "Single",
            "Example",
            "Test",
            self.payload
        )

        self.database.clear()

        self.assertEqual(
            self.database.statistics()["total"],
            0
        )

    def test_missing_xai(self):

        self.assertFalse(
            matching_explanation(
                None, None
            )
        )

    def test_pdf_generation(self):

        record = {
            "id": "GI-TEST",
            "created_at": "2026-01-01T00:00:00Z",
            "kind": "Batch",
            "title": "test.csv",
            "summary": "Illustrative test",
            "payload": {
                "batch": {
                    "filename": "test.csv",
                    "elapsed": 0.1,
                    "results": [
                        {
                            "source_row": 2,
                            "chromosome": "1",
                            "position": 101,
                            "REF": "A",
                            "ALT": "G",
                            "status": "Rejected",
                            "classification": "",
                            "calibrated_score": "",
                            "error": "Synthetic test"
                        }
                    ]
                }
            }
        }

        pdf = generate_pdf(record)

        self.assertTrue(
            pdf.startswith(b"%PDF-")
        )

        self.assertGreater(
            len(pdf), 1000
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)

