"""
Audit the initially filtered ClinVar dataset.

The audit:
1. Checks required columns and missing values.
2. Examines duplicate variant identifiers.
3. Identifies identifiers associated with multiple labels or genes.
4. Saves an audit report and a candidate dataset.

Further work is still required:
- Obtain and verify REF/ALT alleles against GRCh38.
- Check overlapping genomic sequence windows.
- Create and verify gene-disjoint data splits.
"""

from pathlib import Path

import pandas as pd


INPUT_FILE = Path(
    "data/processed/clinvar_initial/labeled.csv"
)

OUTPUT_DIR = Path(
    "data/processed/clinvar_audited"
)

REPORT_FILE = OUTPUT_DIR / "audit_report.txt"
CANDIDATE_FILE = OUTPUT_DIR / "candidate_variants.csv"


def main():
    print("=" * 60)
    print("CLINVAR DATA QUALITY AUDIT")
    print("=" * 60)

    if not INPUT_FILE.is_file():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Protect previous outputs from being overwritten.
    existing = [
        str(path)
        for path in [REPORT_FILE, CANDIDATE_FILE]
        if path.exists()
    ]

    if existing:
        raise FileExistsError(
            "Audit output already exists. Move or rename the previous "
            f"output before running again: {existing}"
        )

    print("\nLoading the labeled dataset...")

    # Read all columns as text to preserve identifiers exactly.
    df = pd.read_csv(
        INPUT_FILE,
        dtype=str,
        keep_default_na=False,
    )

    required_columns = [
        "#AlleleID",
        "GeneSymbol",
        "Chromosome",
        "Start",
        "Stop",
        "label",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns are missing: {missing_columns}"
        )

    # Remove leading and trailing spaces from key fields.
    for column in required_columns:
        df[column] = df[column].str.strip()

    initial_rows = len(df)

    # Identify missing identifiers and fields needed for the audit.
    missing_id = df["#AlleleID"].isin(["", "-"])
    missing_gene = df["GeneSymbol"].isin(["", "-"])
    invalid_label = ~df["label"].isin(["0", "1"])

    invalid_rows = missing_id | missing_gene | invalid_label

    # Keep only rows with usable identifiers, genes, and labels.
    valid = df.loc[~invalid_rows].copy()

    # Count rows belonging to identifiers that appear more than once.
    duplicate_rows = valid["#AlleleID"].duplicated(
        keep=False
    )

    # Identify allele IDs associated with more than one class.
    label_counts = valid.groupby("#AlleleID")["label"].nunique()
    conflicting_ids = set(
        label_counts[label_counts > 1].index
    )

    # Identify allele IDs associated with more than one gene.
    gene_counts = valid.groupby("#AlleleID")["GeneSymbol"].nunique()
    multiple_gene_ids = set(
        gene_counts[gene_counts > 1].index
    )

    excluded_ids = conflicting_ids | multiple_gene_ids

    candidate = valid.loc[
        ~valid["#AlleleID"].isin(excluded_ids)
    ].copy()

    # For repeated IDs with the same label and gene, keep one row.
    # We will perform additional coordinate and allele checks later.
    before_deduplication = len(candidate)

    candidate = candidate.drop_duplicates(
        subset=["#AlleleID"],
        keep="first",
    )

    removed_duplicate_rows = before_deduplication - len(candidate)

    candidate.to_csv(CANDIDATE_FILE, index=False)

    class_counts = candidate["label"].value_counts().sort_index()

    report_lines = [
        "CLINVAR DATA QUALITY AUDIT",
        "=" * 60,
        f"Input file: {INPUT_FILE}",
        f"Initial rows: {initial_rows:,}",
        f"Rows with missing allele ID: {missing_id.sum():,}",
        f"Rows with missing gene: {missing_gene.sum():,}",
        f"Rows with invalid label: {invalid_label.sum():,}",
        f"Rows failing one or more required checks: {invalid_rows.sum():,}",
        f"Valid rows before identifier checks: {len(valid):,}",
        (
            "Rows with a repeated allele ID: "
            f"{duplicate_rows.sum():,}"
        ),
        (
            "Allele IDs associated with multiple labels: "
            f"{len(conflicting_ids):,}"
        ),
        (
            "Allele IDs associated with multiple genes: "
            f"{len(multiple_gene_ids):,}"
        ),
        (
            "Duplicate rows removed after exclusions: "
            f"{removed_duplicate_rows:,}"
        ),
        f"Candidate rows: {len(candidate):,}",
        (
            "Unique genes in candidate dataset: "
            f"{candidate['GeneSymbol'].nunique():,}"
        ),
        "",
        "Candidate class counts:",
        f"  Benign / likely benign (0): {class_counts.get('0', 0):,}",
        (
            "  Pathogenic / likely pathogenic (1): "
            f"{class_counts.get('1', 0):,}"
        ),
        "",
        "Note: This is a candidate dataset, not the final model input.",
        "Allele, sequence, overlap, and split checks are still required.",
    ]

    report_text = "\n".join(report_lines)

    REPORT_FILE.write_text(
        report_text + "\n",
        encoding="utf-8",
    )

    print()
    print(report_text)
    print()
    print(f"Audit report saved: {REPORT_FILE}")
    print(f"Candidate data saved: {CANDIDATE_FILE}")
    print("\nAudit completed.")


if __name__ == "__main__":
    main()
