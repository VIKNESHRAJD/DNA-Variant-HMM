
import argparse
import time
import warnings

import numpy as np
import joblib

from threadpoolctl import threadpool_limits

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)

from sklearn.exceptions import (
    ConvergenceWarning
)

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix
)

from baseline_utils import (
    FEATURE_NAMES,
    BASELINE_DIR,
    MODEL_DIR,
    REPORT_DIR,
    SEED,
    prepare_directories,
    load_split,
    save_json,
    sha256_file,
    dataset_fingerprint,
    environment_information
)


CPU_THREADS = 4

THRESHOLD = 0.5

MODEL_NAMES = [
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting"
]


# ============================================================
# MODEL CONFIGURATION
# ============================================================

def build_model(name, n_train):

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
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=SEED
                )
            )
        ])

    if name == "random_forest":

        return RandomForestClassifier(
            n_estimators=100,
            criterion="gini",
            max_depth=12,
            min_samples_leaf=20,
            max_features="sqrt",
            bootstrap=True,
            max_samples=min(
                n_train, 200000
            ),
            class_weight="balanced",
            n_jobs=CPU_THREADS,
            random_state=SEED,
            verbose=1
        )

    if name == "hist_gradient_boosting":

        return HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.05,
            max_iter=150,
            max_leaf_nodes=31,
            max_depth=6,
            min_samples_leaf=30,
            l2_regularization=1.0,
            max_bins=255,
            class_weight="balanced",
            early_stopping=False,
            random_state=SEED,
            verbose=1
        )

    raise ValueError(
        f"Unknown model: {name}"
    )


# ============================================================
#
