"""
Build 201-base reference and alternate DNA sequence windows.

Input:
    Matched ClinVar variants with REF and ALT alleles.

Checks:
    - Chromosome exists in the reference FASTA.
    - Full 201-base window fits inside the chromosome.
    - Window contains only A, C, G, and T.
    - Centre base matches the ClinVar VCF REF allele.
    - ALT is a different single DNA base.

Output:
    Verified sequence windows and a processing report.

These sequences are candidates for modeling. They must still undergo
leakage checks and gene-disjoint splitting.
"""

from collections import Counter
from pathlib import Path

import pandas as pd
from pyfaidx import Fasta


INPUT_FILE = Path(
    "data/processed/clinvar_alleles/matched_variants.csv"
)

REFERENCE_FILE = Path(
    "data/raw/reference/hg38.fa"
)

OUTPUT_DIR = Path(
    "data/processed/sequence_windows"
)

OUTPUT_FILE = OUTPUT_DIR / "verified_sequences.csv"
REPORT_FILE = OUTPUT_DIR / "sequence_report.txt"

FLANK_SIZE = 100
WINDOW_SIZE = 2 * FLANK_SIZE + 1
CHUNK_SIZE = 10_000
BASES = {"A", "C", "G", "T"}


def main():
    for path in [INPUT_FILE, REFERENCE_FILE]:
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    existing = [
        str(path)
        for path in [OUTPUT_FILE, REPORT_FILE]
        if path.exists()
    ]

    if existing:
        raise FileExistsError(
            "Output files already exist. Move or rename the previous "
            f"output before rerunning: {existing}"
        )

    header = pd.read_csv(
        INPUT_FILE,
        nrows=0,
    ).columns.tolist()

    required_columns = [
        "#AlleleID",
        "GeneSymbol",
        "Chromosome",
        "Start",
        "REF",
        "ALT",
        "label",
    ]

    missing = [
        column
        for column in required_columns
        if column not in header
    ]

    if missing:
        raise ValueError(f"Required columns missing: {missing}")

    print("=" * 60)
    print("DNA SEQUENCE WINDOW CONSTRUCTION")
    print("=" * 60)
    print(f"Window size: {WINDOW_SIZE} bases")
    print("Opening the reference genome.")
    print("The first run may take time while the FASTA index is built.\n")

    # pyfaidx creates hg38.fa.fai if the index is not present.
    genome = Fasta(
        str(REFERENCE_FILE),
        as_raw=True,
    )

    counts = Counter()
    wrote_header = False

    try:
        reader = pd.read_csv(
            INPUT_FILE,
            dtype=str,
            keep_default_na=False,
            chunksize=CHUNK_SIZE,
        )

        for chunk in reader:
            output_rows = []

            for row in chunk.to_dict(orient="records"):
                counts["input_rows"] += 1

                chromosome = row["Chromosome"].strip()
                contig = f"chr{chromosome}"

                ref = row["REF"].strip().upper()
                alt = row["ALT"].strip().upper()

                if ref not in BASES or alt not in BASES or ref == alt:
                    counts["invalid_alleles"] += 1
                    continue

                try:
                    position = int(row["Start"])
                except ValueError:
                    counts["invalid_positions"] += 1
                    continue

                if contig not in genome:
                    counts["missing_contig"] += 1
                    continue

                center_index = position - 1
                start_index = center_index - FLANK_SIZE
                end_index = center_index + FLANK_SIZE + 1

                if (
                    start_index < 0
                    or end_index > len(genome[contig])
                ):
                    counts["window_out_of_bounds"] += 1
                    continue

                reference_sequence = str(
                    genome[contig][start_index:end_index]
                ).upper()

                if len(reference_sequence) != WINDOW_SIZE:
                    counts["wrong_window_length"] += 1
                    continue

                if not set(reference_sequence).issubset(BASES):
                    counts["ambiguous_sequence_bases"] += 1
                    continue

                if reference_sequence[FLANK_SIZE] != ref:
                    counts["reference_base_mismatch"] += 1
                    continue

                alternate_sequence = (
                    reference_sequence[:FLANK_SIZE]
                    + alt
                    + reference_sequence[FLANK_SIZE + 1:]
                )

                row["reference_sequence"] = reference_sequence
                row["alternate_sequence"] = alternate_sequence
                row["window_start_0based"] = start_index
                row["window_end_0based_exclusive"] = end_index

                output_rows.append(row)
                counts["verified_sequences"] += 1

            if output_rows:
                pd.DataFrame(output_rows).to_csv(
                    OUTPUT_FILE,
                    mode="a",
                    header=not wrote_header,
                    index=False,
                )
                wrote_header = True

            print(f"Rows processed: {counts['input_rows']:,}")

    finally:
        genome.close()

    if not wrote_header:
        raise RuntimeError(
            "No verified sequences were created. "
            "Check the input and reference genome before continuing."
        )

    report_keys = [
        "input_rows",
        "verified_sequences",
        "invalid_alleles",
        "invalid_positions",
        "missing_contig",
        "window_out_of_bounds",
        "wrong_window_length",
        "ambiguous_sequence_bases",
        "reference_base_mismatch",
    ]

    lines = [
        "DNA SEQUENCE CONSTRUCTION REPORT",
        "=" * 60,
        f"Input: {INPUT_FILE}",
        f"Reference genome: {REFERENCE_FILE}",
        f"Window size: {WINDOW_SIZE}",
        f"Variant centre index: {FLANK_SIZE}",
        "",
    ]

    lines.extend(
        f"{key}: {counts[key]:,}"
        for key in report_keys
    )

    lines.extend(
        [
            "",
            "The output requires leakage checks and gene-disjoint splitting.",
            "REF/ALT windows are written in reference-genome orientation.",
        ]
    )

    report = "\n".join(lines)

    REPORT_FILE.write_text(
        report + "\n",
        encoding="utf-8",
    )

    print("\n" + report)
    print(f"\nSequences saved: {OUTPUT_FILE}")
    print(f"Report saved: {REPORT_FILE}")
    print("\nSequence construction completed.")


if __name__ == "__main__":
    main()
