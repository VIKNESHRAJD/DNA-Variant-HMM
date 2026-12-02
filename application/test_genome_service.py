
"""
Stage 13 - Genome extraction integration tests.

Uses existing validation examples only.
Does not modify the dataset or trained models.
"""

import csv
from itertools import islice

import numpy as np

from genome_service import GenomeService, ROOT
from inference import GeneInsightEngine


VALIDATION_PATH = (
    ROOT / "data" / "processed"
    / "splits" / "validation.csv"
)


def test_genome_extraction():

    service = GenomeService()
    engine = GeneInsightEngine()

    try:

        with VALIDATION_PATH.open(
            encoding="utf-8",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            rows = list(islice(reader, 1000))

        assert len(rows) >= 10

        rng = np.random.default_rng(42)

        indices = rng.choice(
            len(rows),
            size=10,
            replace=False
        )

        print("\nREAL GENOME INTEGRATION TEST")
        print("-" * 60)

        for index in indices:

            row = rows[index]

            result = service.extract_sequences(
                row["vcf_chromosome"],
                row["vcf_position"],
                row["REF"],
                row["ALT"]
            )

            assert (
                result["reference_sequence"]
                == row["reference_sequence"].upper()
            ), "Reference sequence mismatch"

            assert (
                result["alternate_sequence"]
                == row["alternate_sequence"].upper()
            ), "Alternate sequence mismatch"

            assert result["sequence_length"] == 201
            assert result["mutation_index"] == 100

            prediction = engine.predict(
                result["reference_sequence"],
                result["alternate_sequence"]
            )

            assert (
                0 <= prediction["calibrated_score"] <= 1
            )

            print(
                f"{result['variant']['chromosome']}:"
                f"{result['variant']['position']} | "
                f"{result['mutation']} | "
                f"{prediction['classification']} | "
                f"Score: "
                f"{prediction['calibrated_score']:.4f}"
            )

        print("-" * 60)
        print("Reference sequence matching: PASS")
        print("Alternate sequence matching: PASS")
        print("Model inference integration: PASS")
        print("Verified examples: 10")

        test_invalid_inputs(service, rows[0])

    finally:
        service.close()


def test_invalid_inputs(service, example):

    chromosome = example["vcf_chromosome"]
    position = example["vcf_position"]

    ref = example["REF"].upper()
    alt = example["ALT"].upper()

    invalid = [
        ("999", position, ref, alt),
        (chromosome, 0, ref, alt),
        (chromosome, 1, ref, alt),
        (chromosome, 999999999999, ref, alt),
        (chromosome, position, ref, ref),
        (chromosome, position, "N", alt),
        (chromosome, position, ref, "GG"),
        (chromosome, position, alt, ref),
        (chromosome, "1.5", ref, alt)
    ]

    for arguments in invalid:

        try:
            service.extract_sequences(*arguments)

        except ValueError:
            continue

        raise AssertionError(
            f"Invalid input accepted: {arguments}"
        )

    print(
        f"Invalid input tests: "
        f"{len(invalid)}/{len(invalid)} PASS"
    )


if __name__ == "__main__":

    test_genome_extraction()

    print("\nFINAL STATUS: PASS")

