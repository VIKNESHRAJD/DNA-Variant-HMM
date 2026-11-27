
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.stats import skew, kurtosis

from baseline_utils import (
    FEATURE_NAMES,
    REPORT_DIR,
    FIGURE_DIR,
    prepare_directories,
    load_split
)


def describe_features(X):

    records = []

    for i, name in enumerate(
        FEATURE_NAMES
    ):

        values = np.asarray(
            X[:, i],
            dtype=np.float64
        )

        q1, median, q3 = np.percentile(
            values,
            [25, 50, 75]
        )

        variance = float(
            values.var(ddof=1)
        )

        is_constant = (
            values.min() == values.max()
        )

        records.append({
            "feature": name,
            "count": len(values),
            "mean": values.mean(),
            "median": median,
            "variance": variance,
            "std": np.sqrt(variance),
            "min": values.min(),
            "max": values.max(),
            "q1": q1,
            "q3": q3,
            "iqr": q3 - q1,
            "skewness": (
                np.nan
                if is_constant
                else skew(values)
            ),
            "excess_kurtosis": (
                np.nan
                if is_constant
                else kurtosis(values)
            ),
            "missing_values": int(
                np.isnan(values).sum()
            ),
            "unique_values": len(
                np.unique(values)
            ),
            "constant_feature": is_constant
        })

    return pd.DataFrame(records)


def classwise_statistics(X, y):

    records = []

    for i, name in enumerate(
        FEATURE_NAMES
    ):

        benign = X[y == 0, i].astype(
            np.float64
        )

        pathogenic = X[y == 1, i].astype(
            np.float64
        )

        records.append({
            "feature": name,
            "benign_mean": benign.mean(),
            "benign_std": benign.std(ddof=1),
            "pathogenic_mean": pathogenic.mean(),
            "pathogenic_std": pathogenic.std(ddof=1),
            "mean_difference": (
                pathogenic.mean()
                - benign.mean()
            )
        })

    return pd.DataFrame(records)


def plot_distributions(X, y):

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 8)
    )

    selected = [
        "reference_gc",
        "alternate_gc",
        "delta_gc",
        "reference_local_gc",
        "alternate_local_gc",
        "delta_local_gc"
    ]

    for ax, name in zip(
        axes.ravel(), selected
    ):

        index = FEATURE_NAMES.index(name)

        values = X[:, index]

        bins = np.histogram_bin_edges(
            values,
            bins=30
        )

        for label, title in [
            (0, "Benign"),
            (1, "Pathogenic")
        ]:

            ax.hist(
                values[y == label],
                bins=bins,
                density=True,
                alpha=0.5,
                label=title
            )

        ax.set_title(name)
        ax.set_ylabel("Density")
        ax.legend()

    fig.suptitle(
        "Training Feature Distributions"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "feature_distributions.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_substitutions(X, y):

    names = FEATURE_NAMES[:12]

    positions = np.arange(12)

    fig, ax = plt.subplots(
        figsize=(13, 5)
    )

    benign_rates = X[
        y == 0, :12
    ].mean(axis=0)

    pathogenic_rates = X[
        y == 1, :12
    ].mean(axis=0)

    ax.bar(
        positions - 0.2,
        benign_rates,
        width=0.4,
        label="Benign"
    )

    ax.bar(
        positions + 0.2,
        pathogenic_rates,
        width=0.4,
        label="Pathogenic"
    )

    ax.set_xticks(
        positions,
        [
            name.replace(
                "sub_", ""
            ).replace("_to_", " > ")
            for name in names
        ]
    )

    ax.set_ylabel(
        "Within-class proportion"
    )

    ax.set_title(
        "Mutation Substitution Distribution"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "substitution_distribution.png",
        dpi=180
    )

    plt.close(fig)


def main():

    prepare_directories()

    X, y = load_split("train")

    print("=" * 60)
    print("STAGE 7: EXPLORATORY FEATURE ANALYSIS")
    print("=" * 60)

    print("Training shape:", X.shape)
    print("Label shape:", y.shape)

    statistics = describe_features(X)

    statistics.to_csv(
        REPORT_DIR
        / "descriptive_statistics.csv",
        index=False
    )

    classwise_statistics(
        X, y
    ).to_csv(
        REPORT_DIR
        / "classwise_statistics.csv",
        index=False
    )

    plot_distributions(X, y)

    plot_substitutions(X, y)

    print("\nFEATURE SUMMARY")

    print(
        statistics[
            [
                "feature",
                "mean",
                "std",
                "min",
                "max"
            ]
        ].to_string(index=False)
    )

    print(
        "\nMissing values:",
        statistics["missing_values"].sum()
    )

    print(
        "Constant features:",
        statistics["constant_feature"].sum()
    )

    print("\nFINAL STATUS: PASS")


if __name__ == "__main__":

    main()

