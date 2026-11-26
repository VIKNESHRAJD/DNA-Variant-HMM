"""Audit labeled ClinVar rows and write one candidate per consistent allele ID."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data/processed/clinvar_initial/labeled.csv"
OUTPUT = ROOT / "data/processed/clinvar_audited"

ID = "#AlleleID"
FIELDS = ["GeneSymbol", "Chromosome", "Start", "Stop", "label"]


def read_candidates(path):
    """Normalize labels, exclude inconsistent IDs, and remove repeated rows."""
    df = pd.read_csv(
        path,
        usecols=[ID, *FIELDS],
        dtype=str,
        keep_default_na=False,
    )

    for col in [ID, *FIELDS]:
        df[col] = df[col].str.strip()

    # Accept both the older CSV labels and the corrected integer labels.
    df["label"] = df["label"].replace({"0.0": "0", "1.0": "1"})

    missing_id = df[ID].isin(["", "-"])
    missing_gene = df["GeneSymbol"].isin(["", "-"])
    invalid_label = ~df["label"].isin(["0", "1"])

    valid_site = (
        df["Chromosome"].isin([str(i) for i in range(1, 23)] + ["X", "Y"])
        & df["Start"].str.fullmatch(r"[1-9][0-9]*")
        & df["Start"].eq(df["Stop"])
    )

    valid = df.loc[
        ~(missing_id | missing_gene | invalid_label) & valid_site
    ]

    # First remove rows that agree on ID, gene, coordinates, and label.
    distinct = valid.drop_duplicates(subset=[ID, *FIELDS])

    # If an ID still appears twice, its records disagree on at least one field.
    repeated = distinct[ID].duplicated(keep=False)
    conflicts = distinct.loc[repeated].groupby(ID)[FIELDS].nunique()
    candidates = distinct.loc[~repeated].copy()

    stats = {
        "original_summary_rows": len(df),
        "missing_allele_id_rows": int(missing_id.sum()),
        "missing_gene_rows": int(missing_gene.sum()),
        "invalid_label_rows": int(invalid_label.sum()),
        "invalid_site_rows": int((~valid_site).sum()),
        "valid_rows_before_consistency_check": len(valid),
        "repeated_rows_removed": len(valid) - len(distinct),
        "ids_with_multiple_labels": int(conflicts["label"].gt(1).sum()),
        "ids_with_multiple_genes": int(conflicts["GeneSymbol"].gt(1).sum()),
        "inconsistent_allele_ids_excluded": len(conflicts),
        "summary_candidates": len(candidates),
    }

    return candidates, stats


def save_outputs(folder, csv_name, report_name, data, report):
    """Finish writing the CSV and report before moving them into place."""
    folder.mkdir(parents=True, exist_ok=True)

    for name in (csv_name, report_name):
        if (folder / name).exists():
            raise FileExistsError(f"Previous output exists: {folder / name}")

    with TemporaryDirectory(dir=folder) as tmp:
        staged = Path(tmp)
        data.to_csv(staged / csv_name, index=False)
        (staged / report_name).write_text(report + "\n", encoding="utf-8")

        for name in (csv_name, report_name):
            (staged / name).replace(folder / name)


def main():
    print("Checking the labeled dataset...", flush=True)
    candidates, stats = read_candidates(INPUT)
    counts = candidates["label"].value_counts()

    report = "\n".join([
        "CLINVAR DATA QUALITY AUDIT",
        *(f"{key}: {value:,}" for key, value in stats.items()),
        f"Valid rows before identifier checks: {stats['valid_rows_before_consistency_check']:,}",
        f"Candidate rows: {len(candidates):,}",
        f"Unique genes: {candidates['GeneSymbol'].nunique():,}",
        f"Benign / likely benign (0): {counts.get('0', 0):,}",
        f"Pathogenic / likely pathogenic (1): {counts.get('1', 0):,}",
    ])

    print(report)

    if candidates.empty:
        raise SystemExit("No candidates passed. Check the counts above.")

    save_outputs(
        OUTPUT,
        "candidate_variants.csv",
        "audit_report.txt",
        candidates,
        report,
    )

    print(f"Audit completed. Files saved in {OUTPUT}")


if __name__ == "__main__":
    main()
