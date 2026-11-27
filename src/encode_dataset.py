
from pathlib import Path
import hashlib
import json
import shutil
import tempfile

import numpy as np
import pandas as pd

from dna_encoding import (
    BASES,
    CENTER,
    WINDOW_SIZE,
    FEATURE_NAMES,
    N_FEATURES,
    encode_sequences,
    validate_pair,
    extract_features
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SPLIT_DIR = (
    ROOT / "data/processed/splits"
)

OUTPUT_DIR = (
    ROOT / "data/processed/encoded"
)

EXPECTED_ROWS = 1535029

CHUNK_SIZE = 20000

SPLITS = [
    "train",
    "validation",
    "test"
]

REQUIRED_COLUMNS = [
    "#AlleleID",
    "REF",
    "ALT",
    "reference_sequence",
    "alternate_sequence",
    "label",
    "source_row_index",
    "split"
]

FILE_SPECS = {
    "reference": (
        np.uint8, (WINDOW_SIZE,)
    ),
    "alternate": (
        np.uint8, (WINDOW_SIZE,)
    ),
    "features": (
        np.float32, (N_FEATURES,)
    ),
    "labels": (
        np.uint8, ()
    ),
    "allele_ids": (
        np.int64, ()
    ),
    "source_rows": (
        np.int64, ()
    )
}


# ============================================================
# INPUT UTILITIES
# ============================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        while True:

            block = file.read(
                1024 * 1024
            )

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def read_chunks(path):

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        usecols=REQUIRED_COLUMNS,
        chunksize=CHUNK_SIZE
    )


def parse_labels(values):

    mapping = {
        "0": 0,
        "0.0": 0,
        "1": 1,
        "1.0": 1
    }

    result = values.str.strip().map(
        mapping
    )

    if result.isna().any():

        raise ValueError(
            "Invalid classification labels."
        )

    return result.to_numpy(
        dtype=np.uint8
    )


def parse_ids(values):

    cleaned = values.str.strip()

    if not cleaned.str.fullmatch(
        r"[0-9]+"
    ).all():

        raise ValueError(
            "Invalid numerical identifier."
        )

    return cleaned.to_numpy(
        dtype=np.int64
    )


# ============================================================
# ENCODE ONE CSV CHUNK
# ============================================================

def encode_chunk(chunk, split_name):

    if not chunk["split"].eq(
        split_name
    ).all():

        raise ValueError(
            f"Incorrect split values in {split_name}."
        )

    ref_codes = encode_sequences(
        chunk["reference_sequence"]
    )

    alt_codes = encode_sequences(
        chunk["alternate_sequence"]
    )

    validate_pair(
        ref_codes,
        alt_codes
    )

    # Verify the reference and alternate
    # central bases against VCF alleles.

    base_mapping = {
        base: i
        for i, base in enumerate(BASES)
    }

    ref_bases = (
        chunk["REF"]
        .str.strip()
        .str.upper()
        .map(base_mapping)
    )

    alt_bases = (
        chunk["ALT"]
        .str.strip()
        .str.upper()
        .map(base_mapping)
    )

    if (
        ref_bases.isna().any()
        or alt_bases.isna().any()
    ):

        raise ValueError(
            "Invalid REF or ALT nucleotide."
        )

    if not np.array_equal(
        ref_codes[:, CENTER],
        ref_bases.to_numpy(dtype=np.uint8)
    ):

        raise ValueError(
            "Reference centre mismatch."
        )

    if not np.array_equal(
        alt_codes[:, CENTER],
        alt_bases.to_numpy(dtype=np.uint8)
    ):

        raise ValueError(
            "Alternate centre mismatch."
        )

    labels = parse_labels(
        chunk["label"]
    )

    allele_ids = parse_ids(
        chunk["#AlleleID"]
    )

    source_rows = parse_ids(
        chunk["source_row_index"]
    )

    if np.any(allele_ids <= 0):

        raise ValueError(
            "Invalid ClinVar allele ID."
        )

    if np.any(
        source_rows >= EXPECTED_ROWS
    ):

        raise ValueError(
            "Source row index out of range."
        )

    features = extract_features(
        ref_codes,
        alt_codes
    )

    if not np.isfinite(
        features
    ).all():

        raise ValueError(
            "Non-finite statistical features."
        )

    return {
        "reference": ref_codes,
        "alternate": alt_codes,
        "features": features,
        "labels": labels,
        "allele_ids": allele_ids,
        "source_rows": source_rows
    }


# ============================================================
# COUNT RECORDS
# ============================================================

def count_records(path):

    total = 0

    for chunk in pd.read_csv(
        path,
        usecols=["label"],
        dtype=str,
        keep_default_na=False,
        chunksize=CHUNK_SIZE
    ):

        total += len(chunk)

    return total


# ============================================================
# ENCODE ONE DATASET
# ============================================================

def encode_split(
    name,
    folder,
    n_rows
):

    input_path = (
        SPLIT_DIR / f"{name}.csv"
    )

    output_folder = folder / name

    output_folder.mkdir(
        parents=True
    )

    input_hash = sha256_file(
        input_path
    )

    arrays = {}

    try:

        # Create disk-backed NumPy arrays.

        for key, (
            dtype, tail_shape
        ) in FILE_SPECS.items():

            arrays[key] = (
                np.lib.format.open_memmap(
                    output_folder / f"{key}.npy",
                    mode="w+",
                    dtype=dtype,
                    shape=(n_rows,) + tail_shape
                )
            )

        offset = 0

        class_counts = np.zeros(
            2, dtype=np.int64
        )

        print(f"\nENCODING {name.upper()}")

        for chunk in read_chunks(
            input_path
        ):

            encoded = encode_chunk(
                chunk, name
            )

            end = offset + len(chunk)

            if end > n_rows:

                raise RuntimeError(
                    "Unexpected extra input rows."
                )

            for key in FILE_SPECS:

                arrays[key][offset:end] = (
                    encoded[key]
                )

            class_counts += np.bincount(
                encoded["labels"],
                minlength=2
            )

            offset = end

            print(
                f"{name}: "
                f"{offset:,}/{n_rows:,}",
                flush=True
            )

        if offset != n_rows:

            raise RuntimeError(
                "Encoded row count mismatch."
            )

        if np.any(class_counts == 0):

            raise RuntimeError(
                "Both classes must exist."
            )

        for key in arrays:

            arrays[key].flush()

    finally:

        arrays.clear()

    # Recheck input file integrity.

    if sha256_file(input_path) != input_hash:

        raise RuntimeError(
            f"{name} input changed during encoding."
        )

    # Record output array information.

    file_information = {}

    for key, (
        dtype, tail_shape
    ) in FILE_SPECS.items():

        path = (
            output_folder / f"{key}.npy"
        )

        array = np.load(
            path,
            mmap_mode="r",
            allow_pickle=False
        )

        expected_shape = (
            (n_rows,) + tail_shape
        )

        if array.shape != expected_shape:

            raise RuntimeError(
                f"Incorrect shape: {path}"
            )

        if array.dtype != np.dtype(dtype):

            raise RuntimeError(
                f"Incorrect dtype: {path}"
            )

        file_information[key] = {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path)
        }

        del array

    print(
        f"{name}: encoding completed."
    )

    return {
        "records": n_rows,
        "benign": int(class_counts[0]),
        "pathogenic": int(class_counts[1]),
        "input_sha256": input_hash,
        "files": file_information
    }


# ============================================================
# GENERATE ENCODING REPORT
# ============================================================

def create_report(manifest):

    lines = [
        "DNA VARIANT HMM - STAGE 6 ENCODING REPORT",
        "=" * 60,
        f"Total records: {EXPECTED_ROWS:,}",
        f"Window size: {WINDOW_SIZE}",
        f"Mutation centre: {CENTER}",
        f"Statistical features: {N_FEATURES}",
        "CNN channels: 13",
        "Nucleotide mapping: A=0, C=1, G=2, T=3",
        ""
    ]

    total_bytes = 0

    for name in SPLITS:

        info = manifest["splits"][name]

        lines.extend([
            name.upper(),
            f"Records: {info['records']:,}",
            f"Benign: {info['benign']:,}",
            f"Pathogenic: {info['pathogenic']:,}"
        ])

        for key, file_info in (
            info["files"].items()
        ):

            lines.append(
                f"{key}: "
                f"{file_info['shape']} | "
                f"{file_info['dtype']}"
            )

            total_bytes += file_info["bytes"]

        lines.append("")

    lines.extend([
        f"Encoded storage: "
        f"{total_bytes / 1e9:.3f} GB",
        "",
        "ENCODING STATUS: PASS",
        "Independent verification: REQUIRED"
    ])

    return "\n".join(lines) + "\n"


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 60)
    print("STAGE 6: DNA DATASET ENCODING")
    print("=" * 60)

    stage5_report = (
        SPLIT_DIR / "split_report.txt"
    )

    if not stage5_report.exists():

        raise FileNotFoundError(
            stage5_report
        )

    report = stage5_report.read_text(
        encoding="utf-8"
    )

    if "FINAL STATUS: PASS" not in report:

        raise RuntimeError(
            "Stage 5 audit has not passed."
        )

    if "Balance warning: NO" not in report:

        raise RuntimeError(
            "Stage 5 balance requires review."
        )

    if OUTPUT_DIR.exists():

        raise RuntimeError(
            "Encoded output already exists. "
            "Back it up before rerunning."
        )

    counts = {}

    for name in SPLITS:

        path = SPLIT_DIR / f"{name}.csv"

        if not path.exists():

            raise FileNotFoundError(path)

        counts[name] = count_records(path)

        if counts[name] <= 0:

            raise RuntimeError(
                f"{name} dataset is empty."
            )

        print(
            f"{name}: {counts[name]:,} records"
        )

    if sum(counts.values()) != EXPECTED_ROWS:

        raise RuntimeError(
            "Total input row count mismatch."
        )

    if shutil.disk_usage(
        OUTPUT_DIR.parent
    ).free < 3_000_000_000:

        raise RuntimeError(
            "At least 3 GB free storage recommended."
        )

    manifest = {
        "version": 1,
        "window_size": WINDOW_SIZE,
        "centre_index": CENTER,
        "nucleotide_mapping": {
            base: i
            for i, base in enumerate(BASES)
        },
        "feature_names": FEATURE_NAMES,
        "cnn_channels": 13,
        "total_records": EXPECTED_ROWS,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "stage5_report_sha256": (
            sha256_file(stage5_report)
        ),
        "splits": {}
    }

    # Generate outputs in a temporary directory.
    # Failed runs do not publish partial datasets.

    with tempfile.TemporaryDirectory(
        dir=OUTPUT_DIR.parent
    ) as temporary:

        folder = Path(temporary) / "encoded"

        folder.mkdir()

        for name in SPLITS:

            manifest["splits"][name] = (
                encode_split(
                    name,
                    folder,
                    counts[name]
                )
            )

        (folder / "encoding_manifest.json").write_text(
            json.dumps(
                manifest,
                indent=2
            ) + "\n",
            encoding="utf-8"
        )

        report = create_report(
            manifest
        )

        (folder / "encoding_report.txt").write_text(
            report,
            encoding="utf-8"
        )

        if OUTPUT_DIR.exists():

            raise RuntimeError(
                "Output directory appeared during processing."
            )

        folder.rename(
            OUTPUT_DIR
        )

    print("\n" + report)

    print("SUCCESS: Encoding completed.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":

    main()

