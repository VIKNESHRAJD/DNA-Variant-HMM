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

from collections import Counter
from pathlib import Path

import pandas as pd


INPUT_FILE = Path("data/raw/variant_summary.txt.gz")
OUTPUT_DIR = Path("data/processed/clinvar_initial")
CHUNK_SIZE = 100_000

# Exact classifications accepted for the two-class task.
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


def classification_group(value):
    """Return a group and, when appropriate, a binary label."""
    text = str(value).strip().lower()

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
        raise FileNotFoundError(f"ClinVar file not found: {INPUT_FILE}")

    header = pd.read_csv(
        INPUT_FILE,
        sep="\t",
        nrows=0,
        compression="gzip",
    ).columns.tolist()

    required = [
        "Type",
        "Assembly",
        "GeneSymbol",
        "Chromosome",
        "Start",
        "Stop",
    ]

    missing = [column for column in required if column not in header]

    if missing:
        raise ValueError(f"Required columns missing from file: {missing}")

    if "GermlineClassification" in header:
        classification_column = "GermlineClassification"
    elif "ClinicalSignificance" in header:
        classification_column = "ClinicalSignificance"
    else:
        raise ValueError("No recognized classification column found.")

    optional = [
        "#AlleleID",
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
    selected_columns += [col for col in optional if col in header]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_files = {
        group: OUTPUT_DIR / f"{group}.csv"
        for group in ["labeled", "uncertain", "conflicting", "other"]
    }

    # Avoid accidentally replacing a previous filtered dataset.
    existing = [str(path) for path in output_files.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "Output files already exist. Move or rename the previous "
            f"results before running again: {existing}"
        )

    counts = Counter()
    written = set()

    print("=" * 60)
    print("CLINVAR INITIAL FILTERING")
    print("=" * 60)
    print(f"Input: {INPUT_FILE}")
    print(f"Classification column: {classification_column}")
    print("Processing in chunks...\n")

    reader = pd.read_csv(
        INPUT_FILE,
        sep="\t",
        compression="gzip",
        usecols=selected_columns,
        dtype=str,
        chunksize=CHUNK_SIZE,
        keep_default_na=False,
    )

    for chunk_number, chunk in enumerate(reader, start=1):
        counts["input_rows"] += len(chunk)

        # Keep the selected assembly and variant type.
        mask = (
            chunk["Assembly"].str.strip().eq("GRCh38")
            & chunk["Type"].str.strip().str.lower().eq(
                "single nucleotide variant"
            )
        )

        chunk = chunk.loc[mask].copy()
        counts["grch38_snv_rows"] += len(chunk)

        # Keep records with one named gene and standard chromosomes.
        gene = chunk["GeneSymbol"].str.strip()
        chromosome = chunk["Chromosome"].str.strip()

        valid_chromosomes = {str(i) for i in range(1, 23)} | {"X", "Y"}

        start = pd.to_numeric(chunk["Start"], errors="coerce")
        stop = pd.to_numeric(chunk["Stop"], errors="coerce")

        valid = (
            gene.ne("")
            & gene.ne("-")
            & ~gene.str.contains(r"[,;|]", regex=True)
            & chromosome.isin(valid_chromosomes)
            & start.notna()
            & stop.notna()
            & start.gt(0)
            & start.eq(stop)
        )

        chunk = chunk.loc[valid].copy()
        counts["eligible_rows"] += len(chunk)

        if chunk.empty:
            continue

        classifications = chunk[classification_column].map(
            classification_group
        )

        chunk["classification_group"] = classifications.map(lambda x: x[0])
        chunk["label"] = classifications.map(lambda x: x[1])

        for group, group_data in chunk.groupby(
            "classification_group",
            sort=False,
        ):
            output_path = output_files[group]

            group_data.to_csv(
                output_path,
                mode="a",
                header=group not in written,
                index=False,
            )

            written.add(group)
            counts[group] += len(group_data)

        if chunk_number % 10 == 0:
            print(f"Input rows processed: {counts['input_rows']:,}")

    print("\n" + "=" * 60)
    print("FILTERING SUMMARY")
    print("=" * 60)

    for key in [
        "input_rows",
        "grch38_snv_rows",
        "eligible_rows",
        "labeled",
        "uncertain",
        "conflicting",
        "other",
    ]:
        print(f"{key}: {counts[key]:,}")

    print(f"\nOutput folder: {OUTPUT_DIR}")
    print("Filtering completed.")


if __name__ == "__main__":
    main()
