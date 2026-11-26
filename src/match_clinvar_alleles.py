"""Match audited ClinVar SNVs to GRCh38 VCF alleles and coordinates."""

import gzip
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from audit_clinvar import ID, read_candidates, save_outputs


ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data/processed/clinvar_initial/labeled.csv"
VCF = ROOT / "data/raw/clinvar_grch38.vcf.gz"
OUTPUT = ROOT / "data/processed/clinvar_alleles"

ALLELE_TAG = re.compile(r"(?:^|;)ALLELEID=([^;]+)")
BASES = {"A", "C", "G", "T"}
VCF_FIELDS = [ID, "vcf_chromosome", "vcf_position", "REF", "ALT"]


def read_vcf(target_ids):
    """Read single-base VCF records for the candidate ClinVar allele IDs."""
    records = []
    stats = Counter()

    with gzip.open(VCF, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue

            stats["vcf_data_rows"] += 1
            fields = line.rstrip("\r\n").split("\t", 8)

            if len(fields) < 8:
                stats["malformed_vcf_rows"] += 1
                continue

            tag = ALLELE_TAG.search(fields[7])
            if tag is None or tag[1] not in target_ids:
                continue

            stats["vcf_rows_with_target_id"] += 1

            chrom, pos, _, ref, alt = fields[:5]
            ref, alt = ref.upper(), alt.upper()

            if ref not in BASES or alt not in BASES or ref == alt:
                stats["non_snv_or_multiallelic_target_rows"] += 1
                continue

            records.append((tag[1], chrom.removeprefix("chr"), pos, ref, alt))

    distinct = pd.DataFrame.from_records(
        records,
        columns=VCF_FIELDS,
    ).drop_duplicates()

    # Exclude IDs with multiple distinct VCF records.
    ambiguous = distinct[ID].duplicated(keep=False)
    usable = distinct.loc[~ambiguous]

    stats["ambiguous_vcf_ids"] = distinct.loc[ambiguous, ID].nunique()
    stats["usable_vcf_records"] = len(usable)

    return usable, stats


def main():
    print("Checking labels, IDs, and coordinates...", flush=True)
    candidates, stats = read_candidates(INPUT)

    print(
        f"Valid summary rows: {stats['valid_rows_before_consistency_check']:,}",
        flush=True,
    )

    if candidates.empty:
        raise SystemExit("Zero summary candidates. Check the audit counts.")

    print("Scanning the GRCh38 VCF...", flush=True)
    vcf, vcf_stats = read_vcf(set(candidates[ID]))
    stats.update(vcf_stats)

    joined = candidates.merge(
        vcf,
        on=ID,
        how="inner",
        validate="one_to_one",
    )

    same_site = (
        joined["Chromosome"].eq(joined["vcf_chromosome"])
        & joined["Start"].eq(joined["vcf_position"])
    )
    matched = joined.loc[same_site]

    stats["summary_ids_without_usable_vcf_match"] = len(candidates) - len(joined)
    stats["coordinate_mismatches"] = int((~same_site).sum())
    stats["matched_variants"] = len(matched)

    report = "CLINVAR ALLELE MATCHING REPORT\n" + "\n".join(
        f"{key}: {value:,}" for key, value in stats.items()
    )
    print(report)

    if matched.empty:
        raise SystemExit("Zero matched variants. Check the report above.")

    save_outputs(
        OUTPUT,
        "matched_variants.csv",
        "matching_report.txt",
        matched,
        report,
    )

    print(f"Allele matching completed. Files saved in {OUTPUT}")


if __name__ == "__main__":
    main()
