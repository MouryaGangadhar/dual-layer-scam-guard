"""Baseline supervised models (Logistic Regression & Random Forest) for scientific comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scam_guard.training.evaluate import (
    compute_binary_metrics,
    compute_standalone_cost,
    select_threshold_for_fpr,
)


def train_and_evaluate_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_cfg: dict[str, Any],
    cost_cfg: dict[str, float],
    seed: int = 42,
) -> dict[str, Any]:
    """Train Logistic Regression & Random Forest baselines and evaluate on val & test."""
    target_fpr = float(model_cfg["supervised"]["target_fpr"])
    lr_cfg = model_cfg["supervised"]["logistic_regression"]
    rf_cfg = model_cfg["supervised"]["random_forest"]

    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=int(lr_cfg["max_iter"]),
                    class_weight=lr_cfg["class_weight"],
                    C=float(lr_cfg["C"]),
                    random_state=seed,
                ),
            ),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    lr_val_prob = lr_pipe.predict_proba(X_val)[:, 1]
    lr_thr = select_threshold_for_fpr(y_val, lr_val_prob, target_fpr=target_fpr)
    lr_test_prob = lr_pipe.predict_proba(X_test)[:, 1]

    rf_clf = RandomForestClassifier(
        n_estimators=int(rf_cfg["n_estimators"]),
        max_depth=int(rf_cfg["max_depth"]),
        min_samples_leaf=int(rf_cfg["min_samples_leaf"]),
        class_weight=rf_cfg["class_weight"],
        n_jobs=int(rf_cfg["n_jobs"]),
        random_state=seed,
    )
    rf_clf.fit(X_train, y_train)
    rf_val_prob = rf_clf.predict_proba(X_val)[:, 1]
    rf_thr = select_threshold_for_fpr(y_val, rf_val_prob, target_fpr=target_fpr)
    rf_test_prob = rf_clf.predict_proba(X_test)[:, 1]

    return {
        "logistic_regression": {
            "val": compute_binary_metrics(y_val, lr_val_prob, lr_thr),
            "test": compute_binary_metrics(y_test, lr_test_prob, lr_thr),
            "test_business_cost": compute_standalone_cost(y_test, lr_test_prob, lr_thr, cost_cfg),
            "test_scores": lr_test_prob,
        },
        "random_forest": {
            "val": compute_binary_metrics(y_val, rf_val_prob, rf_thr),
            "test": compute_binary_metrics(y_test, rf_test_prob, rf_thr),
            "test_business_cost": compute_standalone_cost(y_test, rf_test_prob, rf_thr, cost_cfg),
            "test_scores": rf_test_prob,
        },
    }
