"""Layer 2 Unsupervised Anomaly Detection: Isolation Forest with PCA vs. non-PCA experiment."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scam_guard.training.evaluate import compute_binary_metrics, compute_standalone_cost


@dataclass
class AnomalyTrainingResult:
    selected_variant: str
    selected_pipeline: Pipeline
    score_low: float
    score_high: float
    threshold: float
    val_scores: np.ndarray
    test_scores: np.ndarray
    comparison: dict[str, Any]


def normalize_anomaly_scores(
    raw_scores: np.ndarray,
    score_low: float,
    score_high: float,
) -> np.ndarray:
    """Normalize -decision_function(X) into [0.0, 1.0] where higher = more anomalous."""
    denom = max(score_high - score_low, 1e-6)
    scaled = (raw_scores - score_low) / denom
    return np.clip(scaled, 0.0, 1.0)


def _fit_and_eval_variant(
    name: str,
    pipeline: Pipeline,
    X_train_legit: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    q_low: float,
    q_high: float,
    thr_quantile: float,
    cost_cfg: dict[str, float],
) -> tuple[Pipeline, float, float, float, np.ndarray, np.ndarray, dict[str, Any]]:
    pipeline.fit(X_train_legit)

    val_raw = -pipeline.decision_function(X_val)
    val_legit_raw = val_raw[y_val == 0]
    score_low = float(np.quantile(val_legit_raw, q_low))
    score_high = float(np.quantile(val_legit_raw, q_high))

    val_norm = normalize_anomaly_scores(val_raw, score_low, score_high)
    val_legit_norm = val_norm[y_val == 0]
    threshold = float(np.quantile(val_legit_norm, thr_quantile))

    t0 = time.perf_counter()
    test_raw = -pipeline.decision_function(X_test)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    test_norm = normalize_anomaly_scores(test_raw, score_low, score_high)

    pca_info: dict[str, Any] = {}
    if "pca" in pipeline.named_steps:
        pca_step = pipeline.named_steps["pca"]
        pca_info = {
            "pca_n_components": int(pca_step.n_components_),
            "pca_explained_variance": round(float(pca_step.explained_variance_ratio_.sum()), 5),
        }

    metrics = {
        "variant": name,
        **pca_info,
        "score_low": round(score_low, 6),
        "score_high": round(score_high, 6),
        "threshold": round(threshold, 5),
        "test_latency_ms_per_1k": round(elapsed_ms / max(len(X_test) / 1000.0, 1e-6), 3),
        "val": compute_binary_metrics(y_val, val_norm, threshold),
        "test": compute_binary_metrics(y_test, test_norm, threshold),
        "test_business_cost": compute_standalone_cost(y_test, test_norm, threshold, cost_cfg),
    }
    return pipeline, score_low, score_high, threshold, val_norm, test_norm, metrics


def train_anomaly_layer(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_cfg: dict[str, Any],
    cost_cfg: dict[str, float],
    seed: int = 42,
) -> AnomalyTrainingResult:
    """Train Isolation Forest strictly on legitimate training rows and compare PCA vs. non-PCA."""
    X_train_legit = X_train[y_train == 0]
    if len(X_train_legit) == 0:
        raise ValueError("Training split contains no legitimate transactions (is_fraud == 0).")

    anom_cfg = model_cfg["unsupervised"]
    n_est = int(anom_cfg["n_estimators"])
    contam = float(anom_cfg["contamination"])
    pca_var = float(anom_cfg["pca_variance"])
    q_low = float(anom_cfg["score_quantile_low"])
    q_high = float(anom_cfg["score_quantile_high"])
    thr_q = float(anom_cfg["threshold_quantile"])

    pipe_no_pca = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "isoforest",
                IsolationForest(
                    n_estimators=n_est,
                    contamination=contam,
                    max_samples=anom_cfg["max_samples"],
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipe_pca = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_var, random_state=seed)),
            (
                "isoforest",
                IsolationForest(
                    n_estimators=n_est,
                    contamination=contam,
                    max_samples=anom_cfg["max_samples"],
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    no_pca_out = _fit_and_eval_variant(
        "isolation_forest_no_pca",
        pipe_no_pca,
        X_train_legit,
        X_val,
        y_val,
        X_test,
        y_test,
        q_low,
        q_high,
        thr_q,
        cost_cfg,
    )
    pca_out = _fit_and_eval_variant(
        "isolation_forest_with_pca",
        pipe_pca,
        X_train_legit,
        X_val,
        y_val,
        X_test,
        y_test,
        q_low,
        q_high,
        thr_q,
        cost_cfg,
    )

    no_pca_val_prauc = no_pca_out[6]["val"]["pr_auc"]
    pca_val_prauc = pca_out[6]["val"]["pr_auc"]

    # Choose empirically on validation PR-AUC (with slight preference for PCA if within 0.005 due to denoising)
    if pca_val_prauc >= no_pca_val_prauc - 0.005:
        chosen = pca_out
        selected_name = "isolation_forest_with_pca"
    else:
        chosen = no_pca_out
        selected_name = "isolation_forest_no_pca"

    comparison = {
        "selected_variant": selected_name,
        "selection_criterion": "Validation PR-AUC (PCA preferred when within 0.005 due to dimensionality compression)",
        "without_pca": no_pca_out[6],
        "with_pca": pca_out[6],
    }

    return AnomalyTrainingResult(
        selected_variant=selected_name,
        selected_pipeline=chosen[0],
        score_low=chosen[1],
        score_high=chosen[2],
        threshold=chosen[3],
        val_scores=chosen[4],
        test_scores=chosen[5],
        comparison=comparison,
    )
