
from pathlib import Path
import argparse
import gc
import hashlib
import json
import platform
import time
import warnings

import joblib
import numpy as np
import sklearn

from sklearn.dummy import DummyClassifier

from sklearn.linear_model import (
    LogisticRegression
)

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)

from sklearn.preprocessing import (
    StandardScaler
)

from sklearn.pipeline import Pipeline

from sklearn.exceptions import (
    ConvergenceWarning
)

from threadpoolctl import (
    threadpool_limits
)

from dna_encoding import FEATURE_NAMES
from encoded_loader import EncodedDataset


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    ROOT / "artifacts/baseline_models"
)

REPORT_DIR = ROOT / "reports/stage7"

ENCODED_DIR = (
    ROOT / "data/processed/encoded"
)

SEED = 42

N_JOBS = 4

MODEL_NAMES = [
    "dummy",
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting"
]


# ============================================================
# CHECKSUM
# ============================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def create_model(name):

    if name == "dummy":

        return DummyClassifier(
            strategy="most_frequent"
        )

    if name == "logistic_regression":

        return Pipeline([
            (
                "scaler",
                StandardScaler()
            ),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    solver="lbfgs",
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=SEED
                )
            )
        ])

    if name == "random_forest":

        return RandomForestClassifier(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=10,
            max_features="sqrt",
            bootstrap=True,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=N_JOBS,
            verbose=1
        )

    if name == "hist_gradient_boosting":

        return HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.1,
            max_depth=8,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=False,
            random_state=SEED,
            verbose=1
        )

    raise ValueError(
        f"Unknown model: {name}"
    )


# ============================================================
# TRAIN ONE MODEL
# ============================================================

def train_model(
    name,
    x_train,
    y_train,
    source_hash
):

    model_path = (
        MODEL_DIR / f"{name}.joblib"
    )

    metadata_path = (
        MODEL_DIR / f"{name}_metadata.json"
    )

    if (
        model_path.exists()
        or metadata_path.exists()
    ):

        raise RuntimeError(
            f"Existing model found: {name}. "
            "Back up its files before retraining."
        )

    model = create_model(name)

    print("\n" + "=" * 60)
    print(f"TRAINING: {name.upper()}")
    print("=" * 60)

    start = time.perf_counter()

    # Limit native library threads to reduce
    # excessive CPU and memory usage.

    with warnings.catch_warnings():

        warnings.simplefilter(
            "error",
            ConvergenceWarning
        )

        with threadpool_limits(
            limits=N_JOBS
        ):

            model.fit(
                x_train,
                y_train
            )

    training_seconds = (
        time.perf_counter() - start
    )

    if not np.array_equal(
        model.classes_,
        np.array([0, 1])
    ):

        raise RuntimeError(
            "Incorrect model class ordering."
        )

    # Basic prediction sanity check.

    sample = x_train[:128]

    probabilities = model.predict_proba(
        sample
    )

    if (
        probabilities.shape != (
            len(sample), 2
        )
        or not np.isfinite(
            probabilities
        ).all()
        or not np.allclose(
            probabilities.sum(axis=1),
            1.0
        )
    ):

        raise RuntimeError(
            "Invalid probability output."
        )

    temporary_model = (
        MODEL_DIR / f"{name}.tmp.joblib"
    )

    joblib.dump(
        model,
        temporary_model,
        compress=3
    )

    temporary_model.replace(
        model_path
    )

    metadata = {
        "model": name,
        "parameters": model.get_params(
            deep=True
        ),
        "training_records": len(y_train),
        "training_class_counts": np.bincount(
            y_train,
            minlength=2
        ).tolist(),
        "training_seconds": training_seconds,
        "features": FEATURE_NAMES,
        "seed": SEED,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "python_version": (
            platform.python_version()
        ),
        "encoding_manifest_sha256": (
            source_hash
        ),
        "model_sha256": sha256_file(
            model_path
        ),
        "model_size_bytes": (
            model_path.stat().st_size
        )
    }

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            default=str
        ) + "\n"
    )

    print(
        f"Training seconds: "
        f"{training_seconds:.2f}"
    )

    print(
        f"Model saved: {model_path}"
    )

    print(f"{name}: TRAINING PASS")

    del model
    del probabilities

    gc.collect()


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["all"] + MODEL_NAMES,
        default="all"
    )

    args = parser.parse_args()

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    verification = (
        ENCODED_DIR / "verification_report.txt"
    )

    if (
        not verification.exists()
        or "FINAL STATUS: PASS"
        not in verification.read_text()
    ):

        raise RuntimeError(
            "Stage 6 verification has not passed."
        )

    eda_report = (
        REPORT_DIR / "eda/eda_report.txt"
    )

    if (
        not eda_report.exists()
        or "FINAL STATUS: PASS"
        not in eda_report.read_text()
    ):

        raise RuntimeError(
            "Complete Step 75 first."
        )

    manifest_path = (
        ENCODED_DIR / "encoding_manifest.json"
    )

    source_hash = sha256_file(
        manifest_path
    )

    manifest = json.loads(
        manifest_path.read_text()
    )

    if manifest["feature_names"] != (
        FEATURE_NAMES
    ):

        raise RuntimeError(
            "Feature order mismatch."
        )

    eda_metadata = json.loads(
        (
            REPORT_DIR
            / "eda/eda_metadata.json"
        ).read_text()
    )

    if eda_metadata[
        "manifest_sha256"
    ] != source_hash:

        raise RuntimeError(
            "EDA was generated from a different dataset."
        )

    # Confirm training inputs have not changed.

    for key in ["features", "labels"]:

        path = (
            ENCODED_DIR
            / "train"
            / f"{key}.npy"
        )

        expected_hash = manifest[
            "splits"
        ]["train"]["files"][key]["sha256"]

        if sha256_file(path) != expected_hash:

            raise RuntimeError(
                f"Training checksum mismatch: {key}"
            )

    dataset = EncodedDataset("train")

    x_train = np.asarray(
        dataset.features
    )

    y_train = np.asarray(
        dataset.labels
    )

    if x_train.shape != (
        len(y_train),
        len(FEATURE_NAMES)
    ):

        raise RuntimeError(
            "Training array shape mismatch."
        )

    if not np.isfinite(x_train).all():

        raise RuntimeError(
            "Invalid training feature values."
        )

    if set(np.unique(y_train)) != {0, 1}:

        raise RuntimeError(
            "Invalid training classes."
        )

    print("=" * 60)
    print("STAGE 7: BASELINE MODEL TRAINING")
    print("=" * 60)

    print("Training shape:", x_train.shape)
    print("Label shape:", y_train.shape)
    print("Features:", len(FEATURE_NAMES))
    print("Class counts:", np.bincount(y_train))
    print("Test dataset used: NO")

    models = (
        MODEL_NAMES
        if args.model == "all"
        else [args.model]
    )

    for name in models:

        train_model(
            name,
            x_train,
            y_train,
            source_hash
        )

    print("\nREQUESTED TRAINING: PASS")


if __name__ == "__main__":

    main()

