
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.utils.class_weight import (
    compute_class_weight
)

from baseline_utils import (
    REPORT_DIR,
    FIGURE_DIR,
    prepare_directories,
    load_split,
    save_json
)


def main():

    prepare_directories()

    print("=" * 60)
    print("STAGE 7: CLASS IMBALANCE ANALYSIS")
    print("=" * 60)

    records = []

    for name in [
        "train", "validation"
    ]:

        _, y = load_split(name)

        counts = np.bincount(
            y, minlength=2
        )

        n = len(y)

        records.append({
            "split": name,
            "total": n,
            "benign": int(counts[0]),
            "pathogenic": int(counts[1]),
            "benign_percentage": (
                100 * counts[0] / n
            ),
            "pathogenic_percentage": (
                100 * counts[1] / n
            ),
            "benign_to_pathogenic_ratio": (
                counts[0] / counts[1]
            ),
            "majority_accuracy": (
                counts.max() / n
            )
        })

    table = pd.DataFrame(records)

    table.to_csv(
        REPORT_DIR
        / "class_distribution.csv",
        index=False
    )

    _, y_train = load_split("train")

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=y_train
    )

    information = {
        "computed_from": "train",
        "class_0_weight": float(weights[0]),
        "class_1_weight": float(weights[1]),
        "training_prevalence": float(
            y_train.mean()
        ),
        "strategy": "balanced_class_weighting",
        "resampling": False
    }

    save_json(
        REPORT_DIR / "class_weights.json",
        information
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.bar(
        table["split"],
        table["benign_percentage"],
        label="Benign"
    )

    ax.bar(
        table["split"],
        table["pathogenic_percentage"],
        bottom=table["benign_percentage"],
        label="Pathogenic"
    )

    ax.set_ylim(0, 100)

    ax.set_ylabel("Percentage")

    ax.set_title(
        "Class Distribution by Dataset"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "class_distribution.png",
        dpi=180
    )

    plt.close(fig)

    print(
        "\n" + table.to_string(index=False)
    )

    print("\nTRAINING CLASS WEIGHTS")

    print(
        f"Benign: {weights[0]:.6f}"
    )

    print(
        f"Pathogenic: {weights[1]:.6f}"
    )

    print("\nResampling applied: NO")

    print("Test dataset accessed: NO")

    print("\nFINAL STATUS: PASS")


if __name__ == "__main__":

    main()

