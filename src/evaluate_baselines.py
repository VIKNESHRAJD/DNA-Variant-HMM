
from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import sklearn

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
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

OUTPUT_DIR = (
    ROOT / "reports/stage7/evaluation"
)

ENCODED_DIR = (
    ROOT / "data/processed/encoded"
)

MODEL_NAMES = [
    "dummy",
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting"
]

DISPLAY_NAMES = {
    "dummy": "Dummy Classifier",
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "Histogram Gradient Boosting"
}


# ============================================================
# UTILITY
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


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# THRESHOLD SELECTION
# ============================================================

def choose_threshold(labels, scores):

    precision, recall, thresholds = (
        precision_recall_curve(
            labels, scores
        )
    )

    if not len(thresholds):

        return 0.5

    precision = precision[:-1]
    recall = recall[:-1]

    denominator = precision + recall

    f1 = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0
    )

    best_value = f1.max()

    candidates = np.flatnonzero(
        np.isclose(
            f1,
            best_value,
            rtol=0,
            atol=1e-12
        )
    )

    # Resolve ties using the threshold
    # closest to 0.5.

    best_index = candidates[
        np.argmin(
            np.abs(
                thresholds[candidates] - 0.5
            )
        )
    ]

    return float(
        thresholds[best_index]
    )


# ============================================================
# COMPUTE EVALUATION METRICS
# ============================================================

def calculate_metrics(
    labels,
    scores,
    threshold
):

    predicted = (
        scores >= threshold
    ).astype(np.uint8)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predicted,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else 0.0
    )

    return {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(
                labels, predicted
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                labels, predicted
            )
        ),
        "precision": float(
            precision_score(
                labels,
                predicted,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                labels,
                predicted,
                zero_division=0
            )
        ),
        "specificity": float(
            specificity
        ),
        "f1": float(
            f1_score(
                labels,
                predicted,
                zero_division=0
            )
        ),
        "mcc": float(
            matthews_corrcoef(
                labels, predicted
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                labels, scores
            )
        ),
        "average_precision": float(
            average_precision_score(
                labels, scores
            )
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# ============================================================
# CONFUSION MATRIX PLOT
# ============================================================

def plot_confusion(
    name,
    metrics,
    operating_point
):

    matrix = np.array([
        [
            metrics["tn"],
            metrics["fp"]
        ],
        [
            metrics["fn"],
            metrics["tp"]
        ]
    ])

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    image = ax.imshow(
        matrix,
        cmap="Blues"
    )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels([
        "Benign", "Pathogenic"
    ])

    ax.set_yticklabels([
        "Benign", "Pathogenic"
    ])

    for i in range(2):

        for j in range(2):

            count = matrix[i, j]

            percentage = (
                100 * count / matrix[i].sum()
            )

            ax.text(
                j,
                i,
                f"{count:,}\n"
                f"{percentage:.2f}%",
                ha="center",
                va="center",
                fontsize=11,
                color=(
                    "white"
                    if count > matrix.max() / 2
                    else "black"
                )
            )

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")

    ax.set_title(
        f"{DISPLAY_NAMES[name]}\n"
        f"Validation threshold: "
        f"{metrics['threshold']:.4f}"
    )

    fig.colorbar(
        image,
        ax=ax
    )

    save_figure(
        fig,
        f"{name}_{operating_point}_confusion.png"
    )


# ============================================================
# EVALUATE ONE MODEL
# ============================================================

def evaluate_model(
    name,
    features,
    labels,
    manifest_hash,
    training_records
):

    model_path = (
        MODEL_DIR / f"{name}.joblib"
    )

    metadata_path = (
        MODEL_DIR / f"{name}_metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text()
    )

    if metadata["features"] != FEATURE_NAMES:

        raise RuntimeError(
            f"{name}: feature definitions changed."
        )

    if metadata[
        "encoding_manifest_sha256"
    ] != manifest_hash:

        raise RuntimeError(
            f"{name}: dataset mismatch."
        )

    if metadata[
        "training_records"
    ] != training_records:

        raise RuntimeError(
            f"{name}: training row count mismatch."
        )

    if metadata[
        "sklearn_version"
    ] != sklearn.__version__:

        raise RuntimeError(
            f"{name}: scikit-learn version mismatch."
        )

    if metadata["model_sha256"] != (
        sha256_file(model_path)
    ):

        raise RuntimeError(
            f"{name}: model checksum mismatch."
        )

    # Load only trusted local model files.

    model = joblib.load(
        model_path
    )

    if not np.array_equal(
        model.classes_,
        np.array([0, 1])
    ):

        raise RuntimeError(
            f"{name}: incorrect class ordering."
        )

    with threadpool_limits(limits=4):

        scores = model.predict_proba(
            features
        )[:, 1]

    if (
        not np.isfinite(scores).all()
        or np.any(scores < 0)
        or np.any(scores > 1)
    ):

        raise RuntimeError(
            f"{name}: invalid predictions."
        )

    default = calculate_metrics(
        labels,
        scores,
        0.5
    )

    # The dummy classifier is kept at its
    # default majority-class operating point.

    threshold = (
        0.5
        if name == "dummy"
        else choose_threshold(
            labels,
            scores
        )
    )

    selected = calculate_metrics(
        labels,
        scores,
        threshold
    )

    plot_confusion(
        name,
        default,
        "default"
    )

    plot_confusion(
        name,
        selected,
        "selected"
    )

    default.update({
        "model": name,
        "operating_point": "default",
        "training_seconds": (
            metadata["training_seconds"]
        )
    })

    selected.update({
        "model": name,
        "operating_point": "selected",
        "training_seconds": (
            metadata["training_seconds"]
        )
    })

    print("\n" + "=" * 60)
    print(DISPLAY_NAMES[name])
    print("=" * 60)

    print(
        f"Average Precision: "
        f"{selected['average_precision']:.6f}"
    )

    print(
        f"ROC-AUC: "
        f"{selected['roc_auc']:.6f}"
    )

    print(
        f"Default F1: "
        f"{default['f1']:.6f}"
    )

    print(
        f"Selected threshold: "
        f"{threshold:.6f}"
    )

    print(
        f"Selected F1: "
        f"{selected['f1']:.6f}"
    )

    print(
        f"Selected MCC: "
        f"{selected['mcc']:.6f}"
    )

    return default, selected, scores


# ============================================================
# ROC AND PRECISION-RECALL CURVES
# ============================================================

def plot_curves(labels, all_scores):

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    for name, scores in all_scores.items():

        fpr, tpr, _ = roc_curve(
            labels,
            scores
        )

        auc = roc_auc_score(
            labels,
            scores
        )

        ax.plot(
            fpr,
            tpr,
            label=(
                f"{DISPLAY_NAMES[name]} "
                f"({auc:.4f})"
            )
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random ranking"
    )

    ax.set_xlabel(
        "False positive rate"
    )

    ax.set_ylabel(
        "True positive rate"
    )

    ax.set_title(
        "Validation ROC Curves"
    )

    ax.legend(
        loc="lower right",
        fontsize=8
    )

    save_figure(
        fig,
        "roc_curves.png"
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    prevalence = np.mean(labels)

    for name, scores in all_scores.items():

        precision, recall, _ = (
            precision_recall_curve(
                labels,
                scores
            )
        )

        ap = average_precision_score(
            labels,
            scores
        )

        ax.step(
            recall,
            precision,
            where="post",
            label=(
                f"{DISPLAY_NAMES[name]} "
                f"(AP={ap:.4f})"
            )
        )

    ax.axhline(
        prevalence,
        linestyle="--",
        color="gray",
        label=(
            f"Prevalence baseline "
            f"({prevalence:.4f})"
        )
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.set_title(
        "Validation Precision-Recall Curves"
    )

    ax.legend(fontsize=8)

    save_figure(
        fig,
        "precision_recall_curves.png"
    )


# ============================================================
# MODEL COMPARISON PLOT
# ============================================================

def plot_comparison(result):

    metrics = [
        "average_precision",
        "roc_auc",
        "balanced_accuracy",
        "f1",
        "mcc"
    ]

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    x = np.arange(len(metrics))

    width = 0.18

    for i, (_, row) in enumerate(
        result.iterrows()
    ):

        values = [
            row[m] for m in metrics
        ]

        ax.bar(
            x + (i - 1.5) * width,
            values,
            width=width,
            label=DISPLAY_NAMES[
                row["model"]
            ]
        )

    ax.set_xticks(x)

    ax.set_xticklabels([
        "Average\nPrecision",
        "ROC-AUC",
        "Balanced\nAccuracy",
        "F1-score",
        "MCC"
    ])

    ax.set_ylabel("Metric value")

    ax.set_title(
        "Validation Model Comparison\n"
        "Selected operating points"
    )

    ax.axhline(
        0,
        color="black",
        linewidth=0.6
    )

    ax.legend(fontsize=8)

    save_figure(
        fig,
        "model_comparison.png"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        OUTPUT_DIR
        / "baseline_evaluation_report.txt"
    )

    report_path.unlink(
        missing_ok=True
    )

    manifest_path = (
        ENCODED_DIR
        / "encoding_manifest.json"
    )

    manifest_hash = sha256_file(
        manifest_path
    )

    manifest = json.loads(
        manifest_path.read_text()
    )

    if manifest["feature_names"] != FEATURE_NAMES:

        raise RuntimeError(
            "Manifest feature order mismatch."
        )

    # Verify validation arrays against
    # the Stage 6 manifest.

    for key in ["features", "labels"]:

        path = (
            ENCODED_DIR
            / "validation"
            / f"{key}.npy"
        )

        expected = manifest[
            "splits"
        ]["validation"]["files"][key]["sha256"]

        if sha256_file(path) != expected:

            raise RuntimeError(
                f"Validation checksum mismatch: {key}"
            )

    dataset = EncodedDataset(
        "validation"
    )

    features = np.asarray(
        dataset.features
    )

    labels = np.asarray(
        dataset.labels
    )

    if features.shape != (
        len(labels), len(FEATURE_NAMES)
    ):

        raise RuntimeError(
            "Validation feature shape mismatch."
        )

    if (
        not np.isfinite(features).all()
        or set(np.unique(labels)) != {0, 1}
    ):

        raise RuntimeError(
            "Invalid validation arrays."
        )

    print("=" * 60)
    print("STAGE 7: BASELINE EVALUATION")
    print("=" * 60)

    print(
        f"Validation records: {len(labels):,}"
    )

    print("Test dataset used: NO")

    all_metrics = []
    all_scores = {}

    for name in MODEL_NAMES:

        default, selected, scores = (
            evaluate_model(
                name,
                features,
                labels,
                manifest_hash,
                manifest["splits"]["train"]["records"]
            )
        )

        all_metrics.extend([
            default,
            selected
        ])

        all_scores[name] = scores

    result = pd.DataFrame(
        all_metrics
    )

    result.to_csv(
        OUTPUT_DIR
        / "all_validation_metrics.csv",
        index=False
    )

    selected_result = result.loc[
        result["operating_point"]
        == "selected"
    ].copy()

    selected_result = (
        selected_result.sort_values(
            [
                "average_precision",
                "roc_auc",
                "model"
            ],
            ascending=[False, False, True]
        )
    )

    selected_result.to_csv(
        OUTPUT_DIR
        / "model_comparison.csv",
        index=False
    )

    plot_curves(
        labels,
        all_scores
    )

    plot_comparison(
        selected_result
    )

    # Only learned models are eligible
    # for the selected baseline.

    eligible = selected_result.loc[
        selected_result["model"] != "dummy"
    ]

    best = eligible.iloc[0]

    dummy_ap = float(
        selected_result.loc[
            selected_result["model"] == "dummy",
            "average_precision"
        ].iloc[0]
    )

    selection = {
        "evaluation_split": "validation",
        "primary_metric": "average_precision",
        "best_learned_baseline": (
            best["model"]
        ),
        "best_average_precision": float(
            best["average_precision"]
        ),
        "dummy_average_precision": dummy_ap,
        "beats_dummy_ap": bool(
            best["average_precision"] > dummy_ap
        ),
        "threshold_selection": (
            "Maximum validation F1 for learned models"
        ),
        "thresholds": {
            row["model"]: float(
                row["threshold"]
            )
            for _, row in (
                selected_result.iterrows()
            )
        },
        "encoding_manifest_sha256": (
            manifest_hash
        ),
        "test_evaluated": False
    }

    (
        OUTPUT_DIR / "baseline_selection.json"
    ).write_text(
        json.dumps(
            selection,
            indent=2
        ) + "\n"
    )

    display_columns = [
        "model",
        "average_precision",
        "roc_auc",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "mcc"
    ]

    table = selected_result[
        display_columns
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )

    report = "\n".join([
        "DNA VARIANT HMM - STAGE 7 EVALUATION",
        "=" * 60,
        "Evaluation split: VALIDATION",
        f"Validation records: {len(labels):,}",
        f"Pathogenic prevalence: {labels.mean():.6f}",
        "Primary selection metric: Average Precision",
        "",
        table,
        "",
        f"Best learned baseline: {best['model']}",
        f"Best Average Precision: "
        f"{best['average_precision']:.6f}",
        f"Dummy Average Precision: {dummy_ap:.6f}",
        f"Beats dummy AP: {selection['beats_dummy_ap']}",
        f"Selected threshold: {best['threshold']:.6f}",
        "",
        "Selected-threshold metrics are exploratory.",
        "Test dataset evaluated: NO",
        "FINAL STATUS: PASS",
        ""
    ])

    report_path.write_text(report)

    print("\n" + report)


if __name__ == "__main__":

    main()

