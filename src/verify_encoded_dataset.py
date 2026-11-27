
from pathlib import Path
import json

import numpy as np

from dna_encoding import (
    CENTER,
    WINDOW_SIZE,
    FEATURE_NAMES,
    mutation_aware_input
)

from encode_dataset import (
    EXPECTED_ROWS,
    SPLITS,
    FILE_SPECS,
    sha256_file,
    read_chunks,
    encode_chunk
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SPLIT_DIR = (
    ROOT / "data/processed/splits"
)

ENCODED_DIR = (
    ROOT / "data/processed/encoded"
)

MANIFEST_PATH = (
    ENCODED_DIR / "encoding_manifest.json"
)

REPORT_PATH = (
    ENCODED_DIR / "verification_report.txt"
)


# ============================================================
# VERIFY ONE DATASET
# ============================================================

def verify_split(
    name,
    manifest,
    seen_rows
):

    print(
        f"\nVERIFYING {name.upper()}"
    )

    info = manifest["splits"][name]

    folder = ENCODED_DIR / name

    input_path = (
        SPLIT_DIR / f"{name}.csv"
    )

    expected_rows = info["records"]

    # Verify original CSV checksum.

    if sha256_file(input_path) != (
        info["input_sha256"]
    ):

        raise RuntimeError(
            f"{name}: source CSV checksum mismatch."
        )

    arrays = {}

    # Verify each output file.

    for key, (
        dtype, tail_shape
    ) in FILE_SPECS.items():

        path = folder / f"{key}.npy"

        file_info = info["files"][key]

        if sha256_file(path) != (
            file_info["sha256"]
        ):

            raise RuntimeError(
                f"Checksum mismatch: {path}"
            )

        array = np.load(
            path,
            mmap_mode="r",
            allow_pickle=False
        )

        expected_shape = (
            (expected_rows,) + tail_shape
        )

        if array.shape != expected_shape:

            raise RuntimeError(
                f"Invalid array shape: {path}"
            )

        if array.dtype != np.dtype(dtype):

            raise RuntimeError(
                f"Invalid data type: {path}"
            )

        arrays[key] = array

    # Re-encode the source dataset in chunks
    # and compare every numerical value.

    offset = 0

    class_counts = np.zeros(
        2, dtype=np.int64
    )

    for chunk in read_chunks(input_path):

        expected = encode_chunk(
            chunk, name
        )

        end = offset + len(chunk)

        if end > expected_rows:

            raise RuntimeError(
                "Unexpected extra source rows."
            )

        for key in FILE_SPECS:

            actual = arrays[key][offset:end]

            if not np.array_equal(
                actual,
                expected[key]
            ):

                raise RuntimeError(
                    f"{name}: {key} mismatch "
                    f"at source CSV offset {offset}."
                )

        # Verify that source rows do not
        # repeat within or across datasets.

        indexes = expected["source_rows"]

        if len(np.unique(indexes)) != (
            len(indexes)
        ):

            raise RuntimeError(
                "Repeated source rows within a batch."
            )

        if np.any(seen_rows[indexes]):

            raise RuntimeError(
                "Repeated source rows across batches."
            )

        seen_rows[indexes] = True

        class_counts += np.bincount(
            expected["labels"],
            minlength=2
        )

        offset = end

        print(
            f"{name}: verified "
            f"{offset:,}/{expected_rows:,}",
            flush=True
        )

    if offset != expected_rows:

        raise RuntimeError(
            "Verified row count mismatch."
        )

    if list(class_counts) != [
        info["benign"],
        info["pathogenic"]
    ]:

        raise RuntimeError(
            "Class distribution mismatch."
        )

    # Test the CNN representation using a
    # small batch rather than the full dataset.

    batch_size = min(
        32, expected_rows
    )

    cnn_input = mutation_aware_input(
        arrays["reference"][:batch_size],
        arrays["alternate"][:batch_size]
    )

    if cnn_input.shape != (
        batch_size,
        WINDOW_SIZE,
        13
    ):

        raise RuntimeError(
            "Incorrect CNN input shape."
        )

    mutation_mask = cnn_input[:, :, 12]

    if not np.all(
        mutation_mask.sum(axis=1) == 1
    ):

        raise RuntimeError(
            "Invalid mutation mask."
        )

    if not np.all(
        mutation_mask[:, CENTER] == 1
    ):

        raise RuntimeError(
            "Incorrect mutation centre."
        )

    if sha256_file(input_path) != (
        info["input_sha256"]
    ):

        raise RuntimeError(
            "Source CSV changed during verification."
        )

    print(f"{name}: PASS")

    return {
        "records": expected_rows,
        "benign": int(class_counts[0]),
        "pathogenic": int(class_counts[1]),
        "cnn_batch_shape": list(
            cnn_input.shape
        )
    }


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 60)
    print("STAGE 6: ENCODED DATASET VERIFICATION")
    print("=" * 60)

    if not MANIFEST_PATH.exists():

        raise FileNotFoundError(
            MANIFEST_PATH
        )

    # Remove an obsolete verification report
    # so a failed rerun cannot leave a stale PASS.

    REPORT_PATH.unlink(
        missing_ok=True
    )

    manifest = json.loads(
        MANIFEST_PATH.read_text(
            encoding="utf-8"
        )
    )

    if manifest["total_records"] != (
        EXPECTED_ROWS
    ):

        raise RuntimeError(
            "Manifest row count mismatch."
        )

    if manifest["window_size"] != WINDOW_SIZE:

        raise RuntimeError(
            "Manifest window size mismatch."
        )

    if manifest["centre_index"] != CENTER:

        raise RuntimeError(
            "Manifest centre index mismatch."
        )

    if manifest["feature_names"] != (
        FEATURE_NAMES
    ):

        raise RuntimeError(
            "Feature definitions mismatch."
        )

    if manifest["nucleotide_mapping"] != {
        "A": 0,
        "C": 1,
        "G": 2,
        "T": 3
    }:

        raise RuntimeError(
            "Nucleotide mapping mismatch."
        )

    stage5_report = (
        SPLIT_DIR / "split_report.txt"
    )

    if sha256_file(stage5_report) != (
        manifest["stage5_report_sha256"]
    ):

        raise RuntimeError(
            "Stage 5 report has changed."
        )

    seen_rows = np.zeros(
        EXPECTED_ROWS,
        dtype=bool
    )

    results = {}

    for name in SPLITS:

        results[name] = verify_split(
            name,
            manifest,
            seen_rows
        )

    if not seen_rows.all():

        raise RuntimeError(
            "Some original variants are missing."
        )

    total = sum(
        item["records"]
        for item in results.values()
    )

    if total != EXPECTED_ROWS:

        raise RuntimeError(
            "Total record count mismatch."
        )

    lines = [
        "DNA VARIANT HMM - STAGE 6 VERIFICATION",
        "=" * 60,
        f"Total verified rows: {total:,}",
        ""
    ]

    for name in SPLITS:

        result = results[name]

        lines.extend([
            name.upper(),
            f"Verified rows: {result['records']:,}",
            f"Benign: {result['benign']:,}",
            f"Pathogenic: {result['pathogenic']:,}",
            f"CNN sample shape: "
            f"{result['cnn_batch_shape']}",
            "STATUS: PASS",
            ""
        ])

    lines.extend([
        "Source CSV checksums: PASS",
        "Encoded array checksums: PASS",
        "Array dimensions and dtypes: PASS",
        "Nucleotide encoding comparison: PASS",
        "Statistical feature comparison: PASS",
        "Label alignment: PASS",
        "Allele identifier alignment: PASS",
        "Source row alignment: PASS",
        "Missing source rows: 0",
        "Duplicate source rows: 0",
        "Mutation position: PASS",
        "CNN batch construction: PASS",
        "",
        "FINAL STATUS: PASS"
    ])

    report = "\n".join(lines) + "\n"

    REPORT_PATH.write_text(
        report,
        encoding="utf-8"
    )

    print("\n" + report)


if __name__ == "__main__":

    main()

