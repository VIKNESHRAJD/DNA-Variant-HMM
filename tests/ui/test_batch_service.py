
"""
Unit tests for GeneInsight AI batch processing.

Uses mock inference for isolated unit testing.
Does not retrain or load real model checkpoints.
"""

import csv
import io
import unittest

from application.batch_service import (
    MAX_VARIANTS,
    MAX_FILE_BYTES,
    parse_upload,
    predict_batch,
    summarize_results,
    export_csv
)


class MockGenome:

    def extract_sequences(
        self, chromosome, position, ref, alt
    ):

        if (
            chromosome != "1"
            or position != "101"
            or ref != "A"
            or alt != "G"
        ):

            raise ValueError(
                "Invalid demonstration variant."
            )

        return {
            "variant": {
                "chromosome": "chr1",
                "position": 101,
                "reference": "A",
                "alternate": "G"
            },
            "reference_sequence": "A" * 201,
            "alternate_sequence": (
                "A" * 100 + "G" + "A" * 100
            )
        }


class MockEngine:

    def predict(
        self,
        reference,
        alternate,
        operating_point
    ):

        return {
            "classification": "Pathogenic",
            "predicted_label": 1,
            "raw_score": 0.8,
            "calibrated_score": 0.6,
            "threshold": 0.4,
            "model": "joint_hybrid",
            "model_sha256": "mock",
            "protocol_sha256": "mock",
            "hmm_features": {
                "benign_ref_logp_per_base": -1.2,
                "benign_delta_logp": -0.5,
                "pathogenic_ref_logp_per_base": -1.3,
                "pathogenic_delta_logp": 0.4
            }
        }


class BatchServiceTests(unittest.TestCase):

    def test_valid_csv(self):

        data = (
            b"chromosome,position,REF,ALT\n"
            b"1,101,A,G\n"
        )

        records = parse_upload(
            "variants.csv", data
        )

        self.assertEqual(len(records), 1)

        self.assertEqual(
            records[0]["REF"], "A"
        )

    def test_valid_vcf(self):

        data = (
            "##fileformat=VCFv4.2\n"
            "#CHROM\tPOS\tID\tREF\tALT"
            "\tQUAL\tFILTER\tINFO\n"
            "1\t101\t.\tA\tG\t.\t.\t.\n"
        ).encode()

        records = parse_upload(
            "variants.vcf", data
        )

        self.assertEqual(len(records), 1)

        self.assertEqual(
            records[0]["ALT"], "G"
        )

    def test_missing_csv_columns(self):

        with self.assertRaises(ValueError):

            parse_upload(
                "variants.csv",
                b"chromosome,position\n1,101\n"
            )

    def test_duplicate_csv_columns(self):

        with self.assertRaises(ValueError):

            parse_upload(
                "variants.csv",
                b"chromosome,position,REF,REF,ALT\n"
            )

    def test_empty_file(self):

        with self.assertRaises(ValueError):

            parse_upload(
                "variants.csv",
                b""
            )

    def test_unsupported_file(self):

        with self.assertRaises(ValueError):

            parse_upload(
                "variants.txt",
                b"example"
            )

    def test_file_size_limit(self):

        with self.assertRaises(ValueError):

            parse_upload(
                "variants.csv",
                b"x" * (MAX_FILE_BYTES + 1)
            )

    def test_variant_limit(self):

        data = (
            "chromosome,position,REF,ALT\n"
            + "1,101,A,G\n" * (MAX_VARIANTS + 1)
        ).encode()

        with self.assertRaises(ValueError):

            parse_upload(
                "variants.csv", data
            )

    def test_vcf_sample_columns_rejected(self):

        data = (
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL"
            "\tFILTER\tINFO\tFORMAT\tSAMPLE\n"
        ).encode()

        with self.assertRaises(ValueError):

            parse_upload(
                "variants.vcf", data
            )

    def test_batch_continues_after_rejection(self):

        data = (
            b"chromosome,position,REF,ALT\n"
            b"1,101,A,G\n"
            b"1,101,A,A\n"
            b"1,101,A,G,T\n"
            b"1,101,A,G\n"
        )

        records = parse_upload(
            "variants.csv", data
        )

        results = predict_batch(
            records,
            MockEngine(),
            MockGenome()
        )

        summary = summarize_results(
            results
        )

        self.assertEqual(
            summary["total"], 4
        )

        self.assertEqual(
            summary["successful"], 2
        )

        self.assertEqual(
            summary["rejected"], 2
        )

        self.assertEqual(
            summary["pathogenic"], 2
        )

    def test_csv_export(self):

        results = [{
            "chromosome": "chr1",
            "position": 101,
            "classification": "Pathogenic",
            "calibrated_score": 0.6,
            "status": "Success"
        }]

        exported = export_csv(
            results
        ).decode("utf-8-sig")

        self.assertIn(
            "calibrated_score", exported
        )

        self.assertIn(
            "Pathogenic", exported
        )

    def test_spreadsheet_injection_protection(self):

        exported = export_csv(
            [{"chromosome": "=1+1"}]
        ).decode("utf-8-sig")

        reader = csv.DictReader(
            io.StringIO(exported)
        )

        row = next(reader)

        self.assertEqual(
            row["chromosome"], "'=1+1"
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)

