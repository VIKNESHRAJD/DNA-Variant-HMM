
from pathlib import Path
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import sklearn

from dna_encoding import FEATURE_NAMES


ROOT = Path(__file__).resolve().parents[1]

ENCODED_DIR = ROOT / "data/processed/encoded"

BASELINE_DIR = ROOT / "data/processed/baselines"

MODEL_DIR = ROOT / "models/baselines"

REPORT_DIR = ROOT / "reports/stage7"

FIGURE_DIR = REPORT_DIR / "figures"

SEED = 42

N_FEATURES = 27

EXPECTED_ROWS = 1535029

POSITIVE_CLASS = 1


def prepare_directories():

    for folder in [
        BASELINE_DIR,
        MODEL_DIR,
        REPORT_DIR,
        FIGURE_DIR
    ]:

        folder.mkdir(
            parents=True,
            exist_ok=True
        )


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def load_manifest():

    verification_path = (
        ENCODED_DIR
        / "verification_report.txt"
    )

    if not verification_path.exists():

        raise FileNotFoundError(
            verification_path
        )

    report = verification_path.read_text(
        encoding="utf-8"
    )

    if "FINAL STATUS: PASS" not in report:

        raise RuntimeError(
            "Stage 6 verification has not passed."
        )

    manifest = json.loads(
        (
            ENCODED_DIR
            / "encoding_manifest.json"
        ).read_text(encoding="utf-8")
    )

    if manifest["feature_names"] != FEATURE_NAMES:

        raise RuntimeError(
            "Feature names do not match."
        )

    if manifest["total_records"] != EXPECTED_ROWS:

        raise RuntimeError(
            "Encoded dataset count mismatch."
        )

    return manifest


def load_split(name):

    # The test dataset remains reserved
    # for Stage 11.

    if name not in {
        "train", "validation"
    }:

        raise ValueError(
            "Stage 7 permits train and validation only."
        )

    manifest = load_manifest()

    folder = ENCODED_DIR / name

    X_path = folder / "features.npy"
    y_path = folder / "labels.npy"

    info = manifest["splits"][name]

    for key, path in [
        ("features", X_path),
        ("labels", y_path)
    ]:

        if sha256_file(path) != (
            info["files"][key]["sha256"]
        ):

            raise RuntimeError(
                f"Checksum mismatch: {path}"
            )

    X = np.load(
        X_path,
        mmap_mode="r",
        allow_pickle=False
    )

    y = np.load(
        y_path,
        mmap_mode="r",
        allow_pickle=False
    )

    if X.shape != (
        info["records"], N_FEATURES
    ):

        raise RuntimeError(
            "Invalid feature dimensions."
        )

    if y.shape != (
        info["records"],
    ):

        raise RuntimeError(
            "Invalid label dimensions."
        )

    if X.dtype != np.float32:

        raise RuntimeError(
            "Unexpected feature data type."
        )

    if y.dtype != np.uint8:

        raise RuntimeError(
            "Unexpected label data type."
        )

    if not np.isfinite(X).all():

        raise RuntimeError(
            "Non-finite feature values."
        )

    if not np.array_equal(
        np.unique(y),
        [0, 1]
    ):

        raise RuntimeError(
            "Expected both binary classes."
        )

    counts = np.bincount(
        y, minlength=2
    )

    if list(counts) != [
        info["benign"],
        info["pathogenic"]
    ]:

        raise RuntimeError(
            "Class counts do not match manifest."
        )

    return X, y


def save_json(path, value):

    path = Path(path)

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    temporary.replace(path)


def dataset_fingerprint():

    return sha256_file(
        ENCODED_DIR
        / "encoding_manifest.json"
    )


def environment_information():

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "random_seed": SEED
    }

