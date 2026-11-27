
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import ttest_ind

from baseline_utils import (
    FEATURE_NAMES,
    REPORT_DIR,
    FIGURE_DIR,
    prepare_directories,
    load_split
)


def benjamini_hochberg(p_values):

    p_values = np.asarray(
        p_values,
        dtype=np.float64
    )

    result = np.full(
        p_values.shape,
        np.nan
    )

    valid = np.isfinite(p_values)

    p = p_values[valid]

    if len(p) == 0:

        return result

    order = np.argsort(p)

    ranked = p[order]

    m = len(ranked)

    adjusted = (
        ranked * m
        / np.arange(1, m + 1)
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(
        adjusted, 0, 1
    )

    restored = np.empty_like(
        adjusted
    )

    restored[order] = adjusted

    result[valid] = restored

    return result


def calculate_correlations(X):

    frame = pd.DataFrame(
        X,
        columns=FEATURE_NAMES
    )

    correlation = frame.corr(
        method="pearson"
    )

    correlation.to_csv(
        REPORT_DIR
        / "feature_correlation.csv"
    )

    strong_pairs = []

    for i in range(len(FEATURE_NAMES)):

        for j in range(
            i + 1,
            len(FEATURE_NAMES)
        ):

            value = correlation.iloc[i, j]

            if (
                np.isfinite(value)
                and abs(value) >= 0.90
            ):

                strong_pairs.append({
                    "feature_1": FEATURE_NAMES[i],
                    "feature_2": FEATURE_NAMES[j],
                    "correlation": value,
                    "absolute_correlation": abs(value)
                })

    pairs = pd.DataFrame(
        strong_pairs,
        columns=[
            "feature_1",
            "feature_2",
            "correlation",
            "absolute_correlation"
        ]
    )

    pairs.sort_values(
        "absolute_correlation",
        ascending=False
    ).to_csv(
        REPORT_DIR
        / "strong_correlations.csv",
        index=False
    )

    fig, ax = plt.subplots(
        figsize=(15, 12)
    )

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax
    )

    ax.set_title(
        "Training Feature Correlation Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / "correlation_heatmap.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    return pairs


def compare_classes(X, y):

    records = []

    for i, name in enumerate(
        FEATURE_NAMES
    ):

        group0 = X[
            y == 0, i
        ].astype(np.float64)

        group1 = X[
            y == 1, i
        ].astype(np.float64)

        n0 = len(group0)
        n1 = len(group1)

        mean0 = group0.mean()
        mean1 = group1.mean()

        var0 = group0.var(ddof=1)
        var1 = group1.var(ddof=1)

        pooled_variance = (
            (n0 - 1) * var0
            + (n1 - 1) * var1
        ) / (n0 + n1 - 2)

        effect_size = np.nan

        if pooled_variance > 0:

            effect_size = (
                mean1 - mean0
            ) / np.sqrt(pooled_variance)

        standard_error = np.sqrt(
            var0 / n0 + var1 / n1
        )

        if standard_error > 0:

            result = ttest_ind(
                group1,
                group0,
                equal_var=False
            )

            t_stat = float(result.statistic)
            p_value = float(result.pvalue)

        else:

            t_stat = np.nan
            p_value = np.nan

        # Point-biserial correlation is
        # equivalent to Pearson correlation
        # with a binary label.

        feature = X[:, i].astype(
            np.float64
        )

        if feature.min() != feature.max():

            target_correlation = (
                np.corrcoef(feature, y)[0, 1]
            )

        else:

            target_correlation = np.nan

        records.append({
            "feature": name,
            "benign_mean": mean0,
            "pathogenic_mean": mean1,
            "mean_difference": mean1 - mean0,
            "welch_t": t_stat,
            "exploratory_p_value": p_value,
            "cohens_d": effect_size,
            "absolute_cohens_d": abs(effect_size),
            "target_correlation": target_correlation
        })

    table = pd.DataFrame(records)

    table["bh_adjusted_p"] = (
        benjamini_hochberg(
            table["exploratory_p_value"]
        )
    )

    return table.sort_values(
        "absolute_cohens_d",
        ascending=False
    )


def plot_effect_sizes(table):

    ordered = table.sort_values(
        "cohens_d"
    )

    fig, ax = plt.subplots(
        figsize=(10, 9)
    )

    ax.barh(
        ordered["feature"],
        ordered["cohens_d"]
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1
    )

    ax.set_xlabel(
        "Cohen's d: Pathogenic minus Benign"
    )

    ax.set_title(
        "Standardized Feature Differences"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "feature_effect_sizes.png",
        dpi=180
    )

    plt.close(fig)


def main():

    prepare_directories()

    X, y = load_split("train")

    print("=" * 60)
    print("STAGE 7: FEATURE STATISTICS")
    print("=" * 60)

    pairs = calculate_correlations(X)

    statistics = compare_classes(X, y)

    statistics.to_csv(
        REPORT_DIR
        / "feature_statistical_tests.csv",
        index=False
    )

    plot_effect_sizes(statistics)

    print(
        "\nStrongly correlated feature pairs:",
        len(pairs)
    )

    print("\nTOP FEATURES BY EFFECT SIZE")

    print(
        statistics[
            [
                "feature",
                "cohens_d",
                "target_correlation",
                "bh_adjusted_p"
            ]
        ].head(10).to_string(index=False)
    )

    print(
        "\nNOTE: P-values are exploratory."
    )

    print(
        "Variants may be dependent within genes."
    )

    print("\nFINAL STATUS: PASS")


if __name__ == "__main__":

    main()

