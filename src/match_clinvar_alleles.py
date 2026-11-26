"""
Match filtered ClinVar variants to REF and ALT alleles in a GRCh38 VCF.

This program:
1. Rechecks duplicate IDs in the original filtered CSV.
2. Excludes IDs with inconsistent gene, label, or coordinates.
3. Reads the ClinVar VCF and extracts single-base REF/ALT alleles.
4. Matches records by Allele ID, chromosome, and position.
5. Saves a candidate dataset and matching report.

The resulting REF allele must still be verified against the GRCh38
reference genome before DNA windows are constructed.
"""

from collections import Counter
from pathlib import Path
import gzip

import pandas as pd


SUMMARY_FILE = Path(
    "data/processed/clinvar_initial/labeled.csv"
)

VCF_FILE = Path(
    "data/raw/clinvar_grch38.vcf.gz"
)

OUTPUT_DIR = Path(
    "data/processed/clinvar_alleles"
)

OUTPUT_FILE = OUTPUT_DIR / "matched_variants.csv"
REPORT_FILE = OUTPUT_DIR / "matching_report.txt"

BASES = {"A", "C", "G", "T"}


def read_summary():
    """Load and conservatively resolve duplicate summary records."""
    df = pd.read_csv(
        SUMMARY_FILE,
        dtype=str,
        keep_default_na=False,
    )

    required = [
        "#AlleleID",
        "GeneSymbol",
        "Chromosome",
        "Start",
        "Stop",
        "label",
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for column in required:
        df[column] = df[column].str.strip()

    df["label"] = df["label"].replace({"0.0": "0", "1.0": "1"})

    original_rows = len(df)

    valid = (
        df["#AlleleID"].ne("")
        & df["#AlleleID"].ne("-")
        & df["GeneSymbol"].ne("")
        & df["GeneSymbol"].ne("-")
        & df["label"].isin(["0", "1"])
        & df["Start"].str.fullmatch(r"[0-9]+")
        & df["Stop"].str.fullmatch(r"[0-9]+")
        & df["Start"].eq(df["Stop"])
    )

    df = df.loc[valid].copy()

    # Exclude allele IDs with inconsistent gene, label, or coordinates.
    checked_fields = [
        "GeneSymbol",
        "Chromosome",
        "Start",
        "Stop",
        "label",
    ]

    per_id_counts = df.groupby("#AlleleID")[checked_fields].nunique()

    inconsistent_ids = set(
        per_id_counts.index[
            per_id_counts.gt(1).any(axis=1)
        ]
    )

    df = df.loc[
        ~df["#AlleleID"].isin(inconsistent_ids)
    ].copy()

    rows_before_dedup = len(df)

    df = df.drop_duplicates(
        subset=["#AlleleID"],
        keep="first",
    )

    summary_stats = {
        "original_summary_rows": original_rows,
        "valid_rows_before_consistency_check": int(valid.sum()),
        "inconsistent_allele_ids_excluded": len(inconsistent_ids),
        "repeated_rows_removed": rows_before_dedup - len(df),
        "summary_candidates": len(df),
    }

    return df, summary_stats


def read_vcf(target_ids):
    """
    Read matching single-base VCF records.

    Multi-allelic records are skipped because the mapping between ALT
    values and identifiers needs separate handling.
    """
    records = []
    stats = Counter()

    with gzip.open(VCF_FILE, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue

            stats["vcf_data_rows"] += 1
            fields = line.rstrip("\n").split("\t")

            if len(fields) < 8:
                stats["malformed_rows"] += 1
                continue

            chromosome, position, _, ref, alt, _, _, info = fields[:8]

            info_fields = {}

            for item in info.split(";"):
                if "=" in item:
                    key, value = item.split("=", 1)
                    info_fields[key] = value

            allele_id = info_fields.get("ALLELEID", "")

            if allele_id not in target_ids:
                continue

            stats["vcf_rows_with_target_id"] += 1

            ref = ref.upper()
            alt = alt.upper()

            if ref not in BASES or alt not in BASES or ref == alt:
                stats["invalid_or_multiallelic_rows"] += 1
                continue

            records.append(
                {
                    "#AlleleID": allele_id,
                    "vcf_chromosome": chromosome.removeprefix("chr"),
                    "vcf_position": position,
                    "REF": ref,
                    "ALT": alt,
                }
            )

    columns = [
        "#AlleleID",
        "vcf_chromosome",
        "vcf_position",
        "REF",
        "ALT",
    ]

    vcf_df = pd.DataFrame(records, columns=columns).drop_duplicates()

    # Exclude IDs that still have multiple distinct VCF records.
    ambiguous_ids = set(
        vcf_df.loc[
            vcf_df["#AlleleID"].duplicated(keep=False),
            "#AlleleID",
        ]
    )

    stats["ambiguous_vcf_ids"] = len(ambiguous_ids)

    vcf_df = vcf_df.loc[
        ~vcf_df["#AlleleID"].isin(ambiguous_ids)
    ].copy()

    stats["usable_vcf_records"] = len(vcf_df)

    return vcf_df, stats


def main():
    for path in [SUMMARY_FILE, VCF_FILE]:
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    existing = [
        str(path)
        for path in [OUTPUT_FILE, REPORT_FILE]
        if path.exists()
    ]

    if existing:
        raise FileExistsError(
            "Output already exists. Move or rename the previous "
            f"output before rerunning: {existing}"
        )

    print("Loading and checking the summary dataset...")
    summary, summary_stats = read_summary()

    print("Reading the VCF file. This may take a few minutes...")
    vcf, vcf_stats = read_vcf(set(summary["#AlleleID"]))

    merged = summary.merge(
        vcf,
        on="#AlleleID",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    has_vcf = merged["_merge"].eq("both")

    same_position = (
        merged["Chromosome"].eq(merged["vcf_chromosome"])
        & merged["Start"].eq(merged["vcf_position"])
    )

    matched = merged.loc[
        has_vcf & same_position
    ].drop(columns=["_merge"]).copy()

    unmatched = int((~has_vcf).sum())
    position_mismatch = int((has_vcf & ~same_position).sum())

    matched.to_csv(OUTPUT_FILE, index=False)

    lines = [
        "CLINVAR ALLELE MATCHING REPORT",
        "=" * 60,
        *[
            f"{key}: {value:,}"
            for key, value in summary_stats.items()
        ],
        *[
            f"{key}: {value:,}"
            for key, value in sorted(vcf_stats.items())
        ],
        f"summary_ids_without_usable_vcf_match: {unmatched:,}",
        f"coordinate_mismatches: {position_mismatch:,}",
        f"matched_variants: {len(matched):,}",
        "",
        "REF bases still require verification against GRCh38.",
        "Record and compare the releases used for both input files.",
    ]

    report = "\n".join(lines)
    REPORT_FILE.write_text(report + "\n", encoding="utf-8")

    print("\n" + report)
    print(f"\nMatched data saved: {OUTPUT_FILE}")
    print(f"Report saved: {REPORT_FILE}")
    print("\nAllele matching completed.")


if __name__ == "__main__":
    main()
