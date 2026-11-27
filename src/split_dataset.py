
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import re
import tempfile

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data/processed/sequence_windows"
    / "verified_sequences.csv"
)

OUTPUT_DIR = ROOT / "data/processed/splits"

EXPECTED_ROWS = 1535029

CHUNK_SIZE = 20000
WINDOW_SIZE = 201
CENTER = 100

SEED = 42
N_TRIALS = 512

SPLITS = ["train", "validation", "test"]

TARGET = np.array([0.70, 0.15, 0.15])

DNA_PATTERN = re.compile(r"[ACGT]{201}")

COMPLEMENT = str.maketrans("ACGT", "TGCA")

REQUIRED_COLUMNS = [
    "#AlleleID",
    "GeneSymbol",
    "Chromosome",
    "Start",
    "Stop",
    "label",
    "vcf_chromosome",
    "vcf_position",
    "REF",
    "ALT",
    "reference_sequence",
    "alternate_sequence",
    "window_start_0based",
    "window_end_0based_exclusive"
]


# ============================================================
# UNION-FIND DATA STRUCTURE
# ============================================================

class UnionFind:

    def __init__(self, n):

        self.parent = np.arange(
            n, dtype=np.int32
        )

        self.size = np.ones(
            n, dtype=np.int32
        )

    def find(self, x):

        while self.parent[x] != x:

            self.parent[x] = (
                self.parent[self.parent[x]]
            )

            x = int(self.parent[x])

        return x

    def union(self, a, b):

        a = self.find(a)
        b = self.find(b)

        if a == b:
            return

        if self.size[a] < self.size[b]:
            a, b = b, a

        self.parent[b] = a
        self.size[a] += self.size[b]


# ============================================================
# INPUT UTILITIES
# ============================================================

def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        while True:

            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def read_chunks(path, columns=None):

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        usecols=columns,
        chunksize=CHUNK_SIZE
    )


def normalize_chromosome(value):

    chromosome = value.strip().upper()

    if chromosome.startswith("CHR"):
        chromosome = chromosome[3:]

    if chromosome == "M":
        chromosome = "MT"

    return chromosome


def parse_genes(value):

    invalid = {
        "",
        "-",
        ".",
        "-1",
        "0",
        "NA",
        "N/A",
        "NONE",
        "NULL",
        "NAN",
        "UNKNOWN",
        "NOT SPECIFIED"
    }

    value = value.strip().upper()

    if value in invalid:
        return []

    genes = re.split(
        r"[;,|/]+", value
    )

    return sorted({
        gene.strip()
        for gene in genes
        if gene.strip() not in invalid
    })


def parse_label(value):

    value = str(value).strip()

    if value in {"0", "0.0"}:
        return 0

    if value in {"1", "1.0"}:
        return 1

    raise ValueError(
        f"Invalid label: {value}"
    )


def sequence_key(sequence):

    reverse = (
        sequence.translate(COMPLEMENT)[::-1]
    )

    canonical = min(sequence, reverse)

    return hashlib.blake2b(
        canonical.encode("ascii"),
        digest_size=16
    ).digest()


# ============================================================
# VALIDATE EACH DNA VARIANT
# ============================================================

def validate_record(row):

    allele = row["#AlleleID"].strip()

    if not allele.isdigit() or int(allele) <= 0:
        raise ValueError("Invalid AlleleID")

    allele = int(allele)

    genes = parse_genes(
        row["GeneSymbol"]
    )

    if not genes:
        raise ValueError("Missing gene annotation")

    chromosome = normalize_chromosome(
        row["vcf_chromosome"]
    )

    summary_chromosome = normalize_chromosome(
        row["Chromosome"]
    )

    valid_chromosomes = {
        str(i) for i in range(1, 23)
    } | {"X", "Y", "MT"}

    if chromosome not in valid_chromosomes:
        raise ValueError("Invalid chromosome")

    if chromosome != summary_chromosome:
        raise ValueError("Chromosome mismatch")

    position = int(row["vcf_position"])

    start = int(
        row["window_start_0based"]
    )

    end = int(
        row["window_end_0based_exclusive"]
    )

    if start < 0:
        raise ValueError("Negative window start")

    if end - start != WINDOW_SIZE:
        raise ValueError("Invalid window length")

    if position != start + CENTER + 1:
        raise ValueError("Incorrect variant centre")

    label = parse_label(row["label"])

    ref = row["REF"].strip().upper()
    alt = row["ALT"].strip().upper()

    ref_seq = (
        row["reference_sequence"]
        .strip().upper()
    )

    alt_seq = (
        row["alternate_sequence"]
        .strip().upper()
    )

    if not DNA_PATTERN.fullmatch(ref_seq):
        raise ValueError("Invalid reference sequence")

    if not DNA_PATTERN.fullmatch(alt_seq):
        raise ValueError("Invalid alternate sequence")

    if ref not in {"A", "C", "G", "T"}:
        raise ValueError("Invalid REF allele")

    if alt not in {"A", "C", "G", "T"}:
        raise ValueError("Invalid ALT allele")

    if ref == alt:
        raise ValueError("REF equals ALT")

    if ref_seq[CENTER] != ref:
        raise ValueError("Reference centre mismatch")

    if alt_seq[CENTER] != alt:
        raise ValueError("Alternate centre mismatch")

    expected_alt = (
        ref_seq[:CENTER]
        + alt
        + ref_seq[CENTER + 1:]
    )

    if alt_seq != expected_alt:
        raise ValueError("Invalid SNV substitution")

    return (
        allele,
        genes,
        chromosome,
        start,
        end,
        label,
        ref_seq,
        alt_seq
    )


# ============================================================
# CONNECT RELATED VARIANTS
# ============================================================

def build_groups():

    dsu = UnionFind(EXPECTED_ROWS)

    gene_owner = {}
    allele_owner = {}
    sequence_owner = {}

    intervals = defaultdict(list)

    labels = np.empty(
        EXPECTED_ROWS, dtype=np.int8
    )

    errors = Counter()

    row_index = 0
    duplicate_alleles = 0

    for chunk in read_chunks(
        INPUT_FILE, REQUIRED_COLUMNS
    ):

        chunk = chunk[REQUIRED_COLUMNS]

        for values in chunk.itertuples(
            index=False, name=None
        ):

            if row_index >= EXPECTED_ROWS:
                raise RuntimeError(
                    "Input exceeds expected row count."
                )

            row = dict(
                zip(REQUIRED_COLUMNS, values)
            )

            try:

                (
                    allele,
                    genes,
                    chromosome,
                    start,
                    end,
                    label,
                    ref_seq,
                    alt_seq
                ) = validate_record(row)

            except (ValueError, TypeError) as error:

                errors[str(error)] += 1

                row_index += 1

                continue

            labels[row_index] = label

            # Connect shared allele identifiers.

            if allele in allele_owner:
                duplicate_alleles += 1

            previous = allele_owner.setdefault(
                allele, row_index
            )

            dsu.union(row_index, previous)

            # Connect every associated gene.

            for gene in genes:

                previous = gene_owner.setdefault(
                    gene, row_index
                )

                dsu.union(row_index, previous)

            # Connect exact DNA sequences and
            # reverse complements.

            for sequence in (ref_seq, alt_seq):

                key = sequence_key(sequence)

                previous = sequence_owner.setdefault(
                    key, row_index
                )

                dsu.union(row_index, previous)

            # Store actual half-open genomic
            # intervals: [start, end).

            intervals[chromosome].append(
                (start, end, row_index)
            )

            row_index += 1

        print(
            f"Validated rows: {row_index:,}",
            flush=True
        )

    if row_index != EXPECTED_ROWS:

        raise RuntimeError(
            f"Expected {EXPECTED_ROWS:,} rows; "
            f"found {row_index:,}."
        )

    if errors:

        print("\nVALIDATION ERRORS")

        for reason, count in errors.items():
            print(f"{reason}: {count:,}")

        raise RuntimeError(
            "Input validation failed. "
            "No datasets were generated."
        )

    print("\nConnecting overlapping windows...")

    for chromosome, records in intervals.items():

        records.sort()

        max_end = -1
        owner = None

        for start, end, index in records:

            if start < max_end:

                dsu.union(index, owner)

            if end > max_end:

                max_end = end
                owner = index

    roots = np.fromiter(
        (
            dsu.find(i)
            for i in range(EXPECTED_ROWS)
        ),
        dtype=np.int32,
        count=EXPECTED_ROWS
    )

    print(
        f"Unique annotated gene tokens: "
        f"{len(gene_owner):,}"
    )

    print(
        f"Repeated allele IDs: "
        f"{duplicate_alleles:,}"
    )

    return roots, labels, duplicate_alleles


# ============================================================
# BALANCED GROUP ASSIGNMENT
# ============================================================

def assign_splits(roots, labels):

    unique_roots, groups = np.unique(
        roots, return_inverse=True
    )

    n_groups = len(unique_roots)

    if n_groups < 3:
        raise RuntimeError(
            "Fewer than three independent groups."
        )

    sizes = np.bincount(groups)

    positives = np.bincount(
        groups, weights=labels
    )

    negatives = sizes - positives

    total_positive = positives.sum()
    total_negative = negatives.sum()

    if (
        total_positive == 0
        or total_negative == 0
    ):

        raise RuntimeError(
            "Both classes must be present."
        )

    rng = np.random.default_rng(SEED)

    best_score = float("inf")
    best_assignment = None

    largest_group = int(sizes.max())

    print(
        f"Connected groups: {n_groups:,}"
    )

    print(
        f"Largest group: {largest_group:,}"
    )

    print(
        f"Largest group percentage: "
        f"{100 * largest_group / len(labels):.2f}%"
    )

    for trial in range(N_TRIALS):

        assignment = rng.choice(
            3,
            size=n_groups,
            p=TARGET
        )

        row_counts = np.bincount(
            assignment,
            weights=sizes,
            minlength=3
        )

        positive_counts = np.bincount(
            assignment,
            weights=positives,
            minlength=3
        )

        negative_counts = np.bincount(
            assignment,
            weights=negatives,
            minlength=3
        )

        if np.any(positive_counts == 0):
            continue

        if np.any(negative_counts == 0):
            continue

        size_error = np.sum(
            (
                row_counts / len(labels)
                - TARGET
            ) ** 2
        )

        positive_error = np.sum(
            (
                positive_counts / total_positive
                - TARGET
            ) ** 2
        )

        negative_error = np.sum(
            (
                negative_counts / total_negative
                - TARGET
            ) ** 2
        )

        score = (
            size_error
            + positive_error
            + negative_error
        )

        if score < best_score:

            best_score = score

            best_assignment = assignment.copy()

    if best_assignment is None:

        raise RuntimeError(
            "Could not find three groups of data "
            "with both classes in every split."
        )

    split_ids = best_assignment[groups]

    return (
        split_ids,
        n_groups,
        largest_group,
        best_score
    )


# ============================================================
# EXPORT DATASETS
# ============================================================

def export_datasets(
    roots,
    split_ids,
    folder
):

    offset = 0

    for chunk in read_chunks(INPUT_FILE):

        length = len(chunk)

        end = offset + length

        destinations = split_ids[offset:end]

        chunk["label"] = (
            chunk["label"]
            .map(parse_label)
            .astype(int)
        )

        chunk["leakage_group_id"] = (
            roots[offset:end]
        )

        chunk["source_row_index"] = np.arange(
            offset, end
        )

        for split_id, name in enumerate(SPLITS):

            mask = destinations == split_id

            if not mask.any():
                continue

            output = chunk.loc[mask].copy()

            output["split"] = name

            path = folder / f"{name}.csv"

            output.to_csv(
                path,
                mode="a",
                header=not path.exists(),
                index=False
            )

        offset = end

        print(
            f"Exported rows: {offset:,}",
            flush=True
        )

    if offset != EXPECTED_ROWS:

        raise RuntimeError(
            "Exported row count mismatch."
        )


# ============================================================
# INDEPENDENT OUTPUT LEAKAGE AUDIT
# ============================================================

def audit_datasets(
    folder,
    roots,
    split_ids
):

    gene_owner = {}
    allele_owner = {}
    sequence_owner = {}
    group_owner = {}

    intervals = defaultdict(list)

    counts = np.zeros(
        (3, 2), dtype=np.int64
    )

    gene_sets = [
        set(), set(), set()
    ]

    seen = np.zeros(
        EXPECTED_ROWS, dtype=bool
    )

    violations = Counter()

    audit_columns = REQUIRED_COLUMNS + [
        "leakage_group_id",
        "source_row_index",
        "split"
    ]

    def check_owner(
        dictionary,
        key,
        split_id,
        category
    ):

        previous = dictionary.setdefault(
            key, split_id
        )

        if previous != split_id:

            violations[category] += 1

    for split_id, name in enumerate(SPLITS):

        path = folder / f"{name}.csv"

        print(f"\nAuditing {name}.csv")

        for chunk in read_chunks(
            path, audit_columns
        ):

            chunk = chunk[audit_columns]

            for values in chunk.itertuples(
                index=False, name=None
            ):

                row = dict(
                    zip(audit_columns, values)
                )

                (
                    allele,
                    genes,
                    chromosome,
                    start,
                    end,
                    label,
                    ref_seq,
                    alt_seq
                ) = validate_record(row)

                group = int(
                    row["leakage_group_id"]
                )

                index = int(
                    row["source_row_index"]
                )

                if not 0 <= index < EXPECTED_ROWS:

                    raise RuntimeError(
                        "Invalid source row index."
                    )

                if seen[index]:

                    violations[
                        "duplicate_source_rows"
                    ] += 1

                seen[index] = True

                if row["split"] != name:

                    violations[
                        "wrong_split_column"
                    ] += 1

                if split_ids[index] != split_id:

                    violations[
                        "wrong_split_assignment"
                    ] += 1

                if roots[index] != group:

                    violations[
                        "wrong_group_assignment"
                    ] += 1

                counts[split_id, label] += 1

                check_owner(
                    group_owner,
                    group,
                    split_id,
                    "shared_groups"
                )

                check_owner(
                    allele_owner,
                    allele,
                    split_id,
                    "shared_allele_ids"
                )

                for gene in genes:

                    gene_sets[split_id].add(gene)

                    check_owner(
                        gene_owner,
                        gene,
                        split_id,
                        "shared_genes"
                    )

                for sequence in (ref_seq, alt_seq):

                    check_owner(
                        sequence_owner,
                        sequence_key(sequence),
                        split_id,
                        "shared_sequences"
                    )

                intervals[chromosome].append(
                    (start, end, split_id)
                )

        print(
            f"{name}: "
            f"{counts[split_id].sum():,} records"
        )

    print("\nChecking genomic window overlap...")

    for records in intervals.values():

        records.sort()

        max_end = [-1, -1, -1]

        for start, end, split_id in records:

            for other in range(3):

                if other == split_id:
                    continue

                if start < max_end[other]:

                    violations[
                        "genomic_overlap"
                    ] += 1

            max_end[split_id] = max(
                max_end[split_id], end
            )

    violations["missing_source_rows"] = int(
        (~seen).sum()
    )

    if counts.sum() != EXPECTED_ROWS:

        violations["total_count_mismatch"] += 1

    if np.any(counts == 0):

        violations["missing_class"] += 1

    pairwise_genes = {
        "Train-validation": len(
            gene_sets[0] & gene_sets[1]
        ),
        "Train-test": len(
            gene_sets[0] & gene_sets[2]
        ),
        "Validation-test": len(
            gene_sets[1] & gene_sets[2]
        )
    }

    if sum(pairwise_genes.values()) > 0:

        violations[
            "pairwise_gene_overlap"
        ] += sum(pairwise_genes.values())

    return (
        counts,
        gene_sets,
        pairwise_genes,
        violations
    )


# ============================================================
# RESEARCH REPORT
# ============================================================

def create_report(
    counts,
    gene_sets,
    pairwise_genes,
    violations,
    n_groups,
    largest_group,
    score,
    duplicate_alleles,
    source_hash
):

    lines = [
        "DNA VARIANT HMM - STAGE 5 REPORT",
        "=" * 60,
        f"Input records: {EXPECTED_ROWS:,}",
        f"Exported records: {counts.sum():,}",
        f"Source SHA256: {source_hash}",
        f"Random seed: {SEED}",
        f"Search trials: {N_TRIALS}",
        f"Connected groups: {n_groups:,}",
        f"Largest group: {largest_group:,}",
        f"Repeated allele IDs: {duplicate_alleles:,}",
        f"Assignment score: {score:.8f}",
        "",
        "DATASET DISTRIBUTION"
    ]

    balance_warning = False

    for i, name in enumerate(SPLITS):

        total = int(counts[i].sum())

        actual = 100 * total / EXPECTED_ROWS

        target = 100 * TARGET[i]

        if abs(actual - target) > 5:

            balance_warning = True

        pathogenic_rate = (
            100 * counts[i, 1] / total
            if total else 0
        )

        lines.extend([
            "",
            name.upper(),
            f"Records: {total:,}",
            f"Target percentage: {target:.2f}%",
            f"Actual percentage: {actual:.2f}%",
            f"Benign: {counts[i, 0]:,}",
            f"Pathogenic: {counts[i, 1]:,}",
            f"Pathogenic rate: {pathogenic_rate:.2f}%",
            f"Unique gene tokens: {len(gene_sets[i]):,}"
        ])

    lines.extend([
        "",
        "PAIRWISE GENE OVERLAP"
    ])

    for pair, count in pairwise_genes.items():

        lines.append(
            f"{pair}: {count}"
        )

    lines.extend([
        "",
        "LEAKAGE AND INTEGRITY AUDIT"
    ])

    checks = [
        "shared_groups",
        "shared_genes",
        "shared_allele_ids",
        "shared_sequences",
        "genomic_overlap",
        "duplicate_source_rows",
        "missing_source_rows",
        "wrong_split_column",
        "wrong_split_assignment",
        "wrong_group_assignment",
        "total_count_mismatch",
        "pairwise_gene_overlap",
        "missing_class"
    ]

    for check in checks:

        lines.append(
            f"{check}: {violations[check]}"
        )

    passed = (
        sum(violations.values()) == 0
    )

    lines.extend([
        "",
        "Balance warning: " + (
            "YES" if balance_warning else "NO"
        ),
        "",
        "FINAL STATUS: " + (
            "PASS" if passed else "FAIL"
        )
    ])

    return "\n".join(lines) + "\n", passed


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 60)
    print("STAGE 5: GENE-DISJOINT SPLITTING")
    print("=" * 60)

    if not INPUT_FILE.exists():

        raise FileNotFoundError(INPUT_FILE)

    columns = pd.read_csv(
        INPUT_FILE, nrows=0
    ).columns.tolist()

    missing = set(
        REQUIRED_COLUMNS
    ) - set(columns)

    if missing:

        raise RuntimeError(
            f"Missing columns: {sorted(missing)}"
        )

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    existing = [
        OUTPUT_DIR / filename
        for filename in [
            "train.csv",
            "validation.csv",
            "test.csv",
            "split_report.txt"
        ]
    ]

    if any(path.exists() for path in existing):

        raise RuntimeError(
            "Existing split files detected. "
            "Back them up before rerunning."
        )

    print("\nCalculating source checksum...")

    source_hash = file_hash(INPUT_FILE)

    print("\nValidating and grouping variants...")

    roots, labels, duplicate_alleles = (
        build_groups()
    )

    print("\nSearching for balanced assignments...")

    (
        split_ids,
        n_groups,
        largest_group,
        score
    ) = assign_splits(roots, labels)

    with tempfile.TemporaryDirectory(
        dir=OUTPUT_DIR
    ) as temporary_directory:

        folder = Path(temporary_directory)

        print("\nExporting datasets...")

        export_datasets(
            roots,
            split_ids,
            folder
        )

        print("\nRunning independent audit...")

        (
            counts,
            gene_sets,
            pairwise_genes,
            violations
        ) = audit_datasets(
            folder,
            roots,
            split_ids
        )

        # Check the exported class counts against
        # the original assignments.

        expected_counts = np.zeros(
            (3, 2), dtype=np.int64
        )

        np.add.at(
            expected_counts,
            (split_ids, labels),
            1
        )

        if not np.array_equal(
            expected_counts, counts
        ):

            raise RuntimeError(
                "Exported class counts do not "
                "match original assignments."
            )

        if file_hash(INPUT_FILE) != source_hash:

            raise RuntimeError(
                "Source dataset changed during processing."
            )

        report, passed = create_report(
            counts,
            gene_sets,
            pairwise_genes,
            violations,
            n_groups,
            largest_group,
            score,
            duplicate_alleles,
            source_hash
        )

        print("\n" + report)

        if not passed:

            failure = (
                OUTPUT_DIR / "split_failed_report.txt"
            )

            failure.write_text(
                report, encoding="utf-8"
            )

            raise RuntimeError(
                "Leakage audit failed. "
                "No new splits published."
            )

        (folder / "split_report.txt").write_text(
            report, encoding="utf-8"
        )

        for filename in [
            "train.csv",
            "validation.csv",
            "test.csv",
            "split_report.txt"
        ]:

            (folder / filename).replace(
                OUTPUT_DIR / filename
            )

    print("\nSUCCESS: Stage 5 datasets created.")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":

    main()

