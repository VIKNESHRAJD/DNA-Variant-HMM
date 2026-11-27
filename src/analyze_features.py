
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from dna_encoding import FEATURE_NAMES
from encoded_loader import EncodedDataset


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "reports/stage7/eda"

ENCODED_DIR = ROOT / "data/processed/encoded"

CORRELATION_THRESHOLD = 0.90


# ============================================================
# UTILITIES
# ============================================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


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
# CLASS DISTRIBUTION
# ============================================================

def analyze_classes(labels):

    counts = np.bincount(
        labels,
        minlength=2
    )

    if np.any(counts == 0):

        raise ValueError(
            "Training data must contain both classes."
        )

    total = len(labels)

    weights = total / (
        2 * counts
    )

    distribution = pd.DataFrame({
        "label": [0, 1],
        "class": ["Benign", "Pathogenic"],
        "records": counts,
        "percentage": (
            counts / total * 100
        ),
        "balanced_weight": weights
    })

    distribution.to_csv(
        OUTPUT_DIR / "class_distribution.csv",
        index=False
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    bars = ax.bar(
        ["Benign", "Pathogenic"],
        counts,
        color=["#2878B5", "#E07A35"]
    )

    for bar, count in zip(bars, counts):

        ax.annotate(
            f"{count:,}\n"
            f"({100 * count / total:.2f}%)",
            (
                bar.get_x()
                + bar.get_width() / 2,
                bar.get_height()
            ),
            ha="center",
            va="bottom",
            fontsize=10
        )

    ax.set_ylim(
        0, counts.max() * 1.2
    )

    ax.set_title(
        "Training Dataset Class Distribution"
    )

    ax.set_ylabel("Number of variants")

    save_figure(
        fig,
        "01_class_distribution.png"
    )

    print("\nCLASS DISTRIBUTION")
    print(distribution.to_string(index=False))

    return counts, weights


# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================

def descriptive_statistics(df):

    statistics = df.describe().T

    statistics["variance"] = (
        df.var(ddof=1)
    )

    statistics["iqr"] = (
        statistics["75%"]
        - statistics["25%"]
    )

    statistics["missing_values"] = (
        df.isna().sum()
    )

    statistics["unique_values"] = (
        df.nunique()
    )

    statistics.to_csv(
        OUTPUT_DIR / "descriptive_statistics.csv",
        index_label="feature"
    )

    print(
        "\nDescriptive statistics generated."
    )

    return statistics


# ============================================================
# CLASS-SPECIFIC EFFECT SIZES
# ============================================================

def compare_classes(features, labels):

    results = []

    x0 = features[labels == 0]
    x1 = features[labels == 1]

    n0 = len(x0)
    n1 = len(x1)

    for index, name in enumerate(
        FEATURE_NAMES
    ):

        benign = x0[:, index]
        pathogenic = x1[:, index]

        mean0 = np.mean(
            benign, dtype=np.float64
        )

        mean1 = np.mean(
            pathogenic, dtype=np.float64
        )

        std0 = np.std(
            benign,
            ddof=1,
            dtype=np.float64
        )

        std1 = np.std(
            pathogenic,
            ddof=1,
            dtype=np.float64
        )

        pooled_std = np.sqrt(
            (
                (n0 - 1) * std0 ** 2
                + (n1 - 1) * std1 ** 2
            )
            / (n0 + n1 - 2)
        )

        if pooled_std > 0:

            effect = (
                mean1 - mean0
            ) / pooled_std

        else:

            effect = np.nan

        results.append({
            "feature": name,
            "benign_mean": mean0,
            "pathogenic_mean": mean1,
            "mean_difference": mean1 - mean0,
            "benign_std": std0,
            "pathogenic_std": std1,
            "cohens_d": effect,
            "absolute_effect": abs(effect)
        })

    result = pd.DataFrame(
        results
    ).sort_values(
        "absolute_effect",
        ascending=False
    )

    result.to_csv(
        OUTPUT_DIR / "class_feature_comparison.csv",
        index=False
    )

    top = (
        result
        .dropna(subset=["cohens_d"])
        .head(15)
        .iloc[::-1]
    )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    colors = [
        "#C44E52" if value < 0
        else "#2878B5"
        for value in top["cohens_d"]
    ]

    ax.barh(
        top["feature"],
        top["cohens_d"],
        color=colors
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_title(
        "Training Feature Effect Sizes"
    )

    ax.set_xlabel(
        "Cohen's d (Pathogenic minus Benign)"
    )

    save_figure(
        fig,
        "02_feature_effect_sizes.png"
    )

    print("\nTOP FEATURE EFFECT SIZES")

    print(
        result[
            ["feature", "cohens_d"]
        ].head(10).to_string(index=False)
    )

    return result


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

def analyze_correlation(df):

    correlation = df.corr(
        method="pearson"
    )

    correlation.to_csv(
        OUTPUT_DIR / "correlation_matrix.csv"
    )

    pairs = []

    for i in range(len(FEATURE_NAMES)):

        for j in range(
            i + 1,
            len(FEATURE_NAMES)
        ):

            value = correlation.iloc[i, j]

            if (
                np.isfinite(value)
                and abs(value)
                >= CORRELATION_THRESHOLD
            ):

                pairs.append({
                    "feature_1": FEATURE_NAMES[i],
                    "feature_2": FEATURE_NAMES[j],
                    "correlation": value,
                    "absolute_correlation": abs(value)
                })

    result = pd.DataFrame(
        pairs,
        columns=[
            "feature_1",
            "feature_2",
            "correlation",
            "absolute_correlation"
        ]
    )

    result = result.sort_values(
        "absolute_correlation",
        ascending=False
    )

    result.to_csv(
        OUTPUT_DIR / "high_correlation_pairs.csv",
        index=False
    )

    fig, ax = plt.subplots(
        figsize=(13, 11)
    )

    image = ax.imshow(
        correlation.to_numpy(),
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    positions = np.arange(
        len(FEATURE_NAMES)
    )

    ax.set_xticks(positions)
    ax.set_yticks(positions)

    ax.set_xticklabels(
        FEATURE_NAMES,
        rotation=90,
        fontsize=7
    )

    ax.set_yticklabels(
        FEATURE_NAMES,
        fontsize=7
    )

    ax.set_title(
        "Training Feature Pearson Correlation"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Pearson r"
    )

    save_figure(
        fig,
        "03_correlation_heatmap.png"
    )

    print(
        f"\nHighly correlated feature pairs: "
        f"{len(result)}"
    )

    return result


# ============================================================
# MUTATION SUBSTITUTION ANALYSIS
# ============================================================

def analyze_substitutions(features, labels):

    substitution_names = (
        FEATURE_NAMES[:12]
    )

    results = []

    for label in [0, 1]:

        subset = features[
            labels == label,
            :12
        ]

        counts = subset.sum(
            axis=0,
            dtype=np.float64
        )

        if counts.sum() != len(subset):

            raise ValueError(
                "Invalid substitution encoding."
            )

        for name, count in zip(
            substitution_names,
            counts
        ):

            results.append({
                "label": label,
                "mutation": name,
                "records": int(count),
                "percentage": (
                    100 * count / len(subset)
                )
            })

    result = pd.DataFrame(results)

    result.to_csv(
        OUTPUT_DIR / "mutation_distribution.csv",
        index=False
    )

    benign = result.loc[
        result["label"] == 0,
        "percentage"
    ].to_numpy()

    pathogenic = result.loc[
        result["label"] == 1,
        "percentage"
    ].to_numpy()

    x = np.arange(12)

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    ax.bar(
        x - 0.2,
        benign,
        width=0.4,
        label="Benign"
    )

    ax.bar(
        x + 0.2,
        pathogenic,
        width=0.4,
        label="Pathogenic"
    )

    ax.set_xticks(x)

    ax.set_xticklabels([
        name.replace(
            "sub_", ""
        ).replace("_to_", " -> ")
        for name in substitution_names
    ])

    ax.set_ylabel(
        "Percentage within class"
    )

    ax.set_title(
        "Mutation Substitution Distribution"
    )

    ax.legend()

    save_figure(
        fig,
        "04_mutation_distribution.png"
    )


# ============================================================
# GC CONTENT DISTRIBUTION
# ============================================================

def analyze_gc_content(features, labels):

    columns = [
        "reference_gc",
        "reference_local_gc",
        "delta_gc",
        "delta_local_gc"
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 8)
    )

    for ax, name in zip(
        axes.ravel(),
        columns
    ):

        index = FEATURE_NAMES.index(name)

        values0 = features[
            labels == 0, index
        ]

        values1 = features[
            labels == 1, index
        ]

        low = min(
            values0.min(),
            values1.min()
        )

        high = max(
            values0.max(),
            values1.max()
        )

        if low == high:

            low -= 0.01
            high += 0.01

        bins = np.linspace(
            low, high, 31
        )

        for values, class_name in [
            (values0, "Benign"),
            (values1, "Pathogenic")
        ]:

            ax.hist(
                values,
                bins=bins,
                weights=np.full(
                    len(values),
                    100.0 / len(values)
                ),
                alpha=0.55,
                label=class_name
            )

        ax.set_title(name)

        ax.set_ylabel(
            "Percentage within class"
        )

        ax.legend()

    save_figure(
        fig,
        "05_gc_content_distribution.png"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("STAGE 7: TRAINING FEATURE ANALYSIS")
    print("=" * 60)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    status_path = (
        OUTPUT_DIR / "eda_report.txt"
    )

    status_path.unlink(
        missing_ok=True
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
            "Stage 6 verification must pass."
        )

    dataset = EncodedDataset("train")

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
            "Feature shape mismatch."
        )

    if not np.isfinite(features).all():

        raise RuntimeError(
            "Non-finite feature values detected."
        )

    if set(np.unique(labels)) != {0, 1}:

        raise RuntimeError(
            "Invalid class labels."
        )

    df = pd.DataFrame(
        features,
        columns=FEATURE_NAMES
    )

    print(f"Training rows: {len(labels):,}")
    print(f"Features: {features.shape[1]}")

    counts, weights = analyze_classes(
        labels
    )

    statistics = descriptive_statistics(
        df
    )

    effects = compare_classes(
        features,
        labels
    )

    correlations = analyze_correlation(
        df
    )

    analyze_substitutions(
        features,
        labels
    )

    analyze_gc_content(
        features,
        labels
    )

    constant_features = (
        statistics.index[
            statistics["unique_values"] == 1
        ].tolist()
    )

    strongest = effects.dropna(
        subset=["cohens_d"]
    ).head(5)

    lines = [
        "DNA VARIANT HMM - STAGE 7 EDA",
        "=" * 60,
        "Dataset used: TRAIN ONLY",
        f"Training records: {len(labels):,}",
        f"Features: {len(FEATURE_NAMES)}",
        f"Benign: {counts[0]:,}",
        f"Pathogenic: {counts[1]:,}",
        f"Benign weight: {weights[0]:.6f}",
        f"Pathogenic weight: {weights[1]:.6f}",
        f"Missing values: "
        f"{int(df.isna().sum().sum())}",
        f"Highly correlated pairs: "
        f"{len(correlations)}",
        f"Constant features: {constant_features}",
        "",
        "TOP FIVE EFFECT SIZES"
    ]

    for _, row in strongest.iterrows():

        lines.append(
            f"{row['feature']}: "
            f"{row['cohens_d']:.6f}"
        )

    lines.extend([
        "",
        "Validation feature analysis: NOT PERFORMED",
        "Test feature analysis: NOT PERFORMED",
        "Feature removal: NONE",
        "FINAL STATUS: PASS"
    ])

    report = "\n".join(lines) + "\n"

    metadata = {
        "dataset": "train",
        "training_rows": len(labels),
        "feature_names": FEATURE_NAMES,
        "class_counts": counts.tolist(),
        "class_weights": weights.tolist(),
        "correlation_threshold": (
            CORRELATION_THRESHOLD
        ),
        "manifest_sha256": sha256_file(
            ENCODED_DIR / "encoding_manifest.json"
        )
    }

    (
        OUTPUT_DIR / "eda_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2
        ) + "\n"
    )

    status_path.write_text(report)

    print("\n" + report)

    print(
        f"Reports saved to: {OUTPUT_DIR}"
    )


if __name__ == "__main__":

    main()

