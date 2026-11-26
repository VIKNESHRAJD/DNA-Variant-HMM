"""
Create an initial filtered dataset from the ClinVar variant summary.

Selection:
- GRCh38 assembly
- Single-nucleotide variants
- A single, named gene
- Valid chromosome and position fields

Classification groups:
- labeled: benign / likely benign or pathogenic / likely pathogenic
- uncertain: uncertain significance
- conflicting: conflicting classifications
- other: all remaining classifications

This is an initial filtering step. Further quality checks, duplicate
resolution, allele verification, and gene-disjoint splitting are needed.
"""
"""Filter the ClinVar summary into GRCh38 single-nucleotide variant groups."""

from collections import Counter
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "data/raw/variant_summary.txt.gz"
OUTPUT_DIR = PROJECT_DIR / "data/processed/clinvar_initial"

CHUNK_SIZE = 100_000
GROUPS = ("labeled", "uncertain", "conflicting", "other")

VALID_CHROMOSOMES = {str(number) for number in range(1, 23)} | {"X", "Y"}

BENIGN_LABELS = {
    "benign",
    "likely benign",
    "benign/likely benign",
}

PATHOGENIC_LABELS = {
    "pathogenic",
    "likely pathogenic",
    "pathogenic/likely pathogenic",
}


def classify(value):
    """Return the classification group and its optional binary label."""
    text = value.strip().lower()

    if text in BENIGN_LABELS:
        return "labeled", 0

    if text in PATHOGENIC_LABELS:
        return "labeled", 1

    if "conflict" in text:
        return "conflicting", None

    if text == "uncertain significance":
        return "uncertain", None

    return "other", None


def main():
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(f"ClinVar input file not found: {INPUT_FILE}")

    header = pd.read_csv(INPUT_FILE, sep="\t", nrows=0).columns.tolist()

    required = [
        "#AlleleID",
        "Type",
        "Assembly",
        "GeneSymbol",
        "Chromosome",
        "Start",
        "Stop",
    ]

    missing = [column for column in required if column not in header]
    if missing:
        raise ValueError(f"Required columns missing from ClinVar: {missing}")

    if "GermlineClassification" in header:
        classification_column = "GermlineClassification"
    elif "ClinicalSignificance" in header:
        classification_column = "ClinicalSignificance"
    else:
        raise ValueError("No recognized ClinVar classification column was found.")

    optional = [
        "VariationID",
        "GeneID",
        "Name",
        "ReviewStatus",
        "LastEvaluated",
        "ReferenceAllele",
        "AlternateAllele",
        "MolecularConsequence",
    ]

    selected_columns = required + [classification_column]
    selected_columns += [column for column in optional if column in header]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_files = {group: OUTPUT_DIR / f"{group}.csv" for group in GROUPS}

    existing = [path.name for path in output_files.values() if path.exists()]
    if existing:
        raise FileExistsError(
            f"Existing files in {OUTPUT_DIR}: {', '.join(existing)}. "
            "Move them to a backup folder before intentionally rebuilding the dataset."
        )

    counts = Counter()
    written = set()

    print("CLINVAR INITIAL FILTERING")
    print(f"Classification column: {classification_column}")
    print(f"Reading {CHUNK_SIZE:,} rows per chunk...")

    with pd.read_csv(
        INPUT_FILE,
        sep="\t",
        compression="gzip",
        usecols=selected_columns,
        dtype=str,
        keep_default_na=False,
        chunksize=CHUNK_SIZE,
    ) as reader:
        for chunk_number, chunk in enumerate(reader, start=1):
            counts["input_rows"] += len(chunk)

            # Select GRCh38 single-nucleotide variants.
            is_snv = (
                chunk["Assembly"].str.strip().eq("GRCh38")
                & chunk["Type"].str.strip().str.lower().eq("single nucleotide variant")
            )
            chunk = chunk.loc[is_snv].copy()
            counts["grch38_snv_rows"] += len(chunk)

            # Keep single-position records with one named gene on chromosomes 1–22, X or Y.
            gene = chunk["GeneSymbol"].str.strip()
            chromosome = chunk["Chromosome"].str.strip()
            start = pd.to_numeric(chunk["Start"], errors="coerce")
            stop = pd.to_numeric(chunk["Stop"], errors="coerce")

            eligible = (
                ~gene.isin(["", "-"])
                & ~gene.str.contains(r"[,;|]", regex=True)
                & chromosome.isin(VALID_CHROMOSOMES)
                & start.gt(0)
                & start.eq(stop)
            )
            chunk = chunk.loc[eligible].copy()
            counts["eligible_rows"] += len(chunk)

            if not chunk.empty:
                classifications = chunk[classification_column].map(classify)

                chunk["classification_group"] = [
                    group for group, label in classifications
                ]

                # Nullable integers preserve 0 and 1 even when a chunk
                # also contains uncertain or conflicting rows with no label.
                chunk["label"] = pd.array(
                    [label for group, label in classifications],
                    dtype="Int64",
                )

                for group, rows in chunk.groupby("classification_group", sort=False):
                    rows.to_csv(
                        output_files[group],
                        mode="a",
                        header=group not in written,
                        index=False,
                        na_rep="",
                    )
                    written.add(group)
                    counts[group] += len(rows)

            if chunk_number % 10 == 0:
                print(f"Input rows processed: {counts['input_rows']:,}", flush=True)

    grouped_rows = sum(counts[group] for group in GROUPS)
    if grouped_rows != counts["eligible_rows"]:
        raise RuntimeError("The group counts do not add up to the eligible row count.")

    print("\nFILTERING SUMMARY")
    for key in ("input_rows", "grch38_snv_rows", "eligible_rows", *GROUPS):
        print(f"{key}: {counts[key]:,}")

    print(f"\nOutput folder: {OUTPUT_DIR}")
    print("Filtering completed.")


if __name__ == "__main__":
    main()
