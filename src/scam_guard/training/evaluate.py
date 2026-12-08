"""Model, anomaly, hybrid fusion, and business-cost evaluation utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from scam_guard.config import get_project_root


def _get_pyplot() -> Any:
    """Configure non-interactive Matplotlib backend before importing pyplot."""
    mpl_cache = get_project_root() / ".cache" / "matplotlib"
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.02) -> float:
    """Compute highest achievable recall while keeping FPR <= max_fpr."""
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = tpr[fpr <= max_fpr]
    return float(valid.max()) if len(valid) > 0 else 0.0


def select_threshold_for_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_fpr: float = 0.015,
) -> float:
    """Select threshold on validation scores keeping FPR <= target_fpr while maximizing F1."""
    if len(np.unique(y_true)) < 2:
        return 0.5

    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    valid_idx = np.where((fpr <= target_fpr) & np.isfinite(thresholds))[0]
    if len(valid_idx) == 0:
        legit_scores = y_score[y_true == 0]
        return float(np.clip(np.quantile(legit_scores, 1.0 - target_fpr), 0.05, 0.95))

    best_thr = float(thresholds[valid_idx[-1]])
    best_f1 = -1.0
    for idx in valid_idx:
        thr = float(thresholds[idx])
        if thr <= 0.0 or thr >= 1.0:
            continue
        f1 = float(f1_score(y_true, (y_score >= thr).astype(int), zero_division=0))
        if f1 > best_f1 or (abs(f1 - best_f1) < 1e-9 and thr > best_thr):
            best_f1 = f1
            best_thr = thr

    return float(np.clip(best_thr, 0.05, 0.95))


def compute_binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute imbalanced classification metrics including PR-AUC, ROC-AUC, and Recall@2%FPR."""
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr_val = float(fp / max(fp + tn, 1))
    fnr_val = float(fn / max(fn + tp, 1))
    pr_auc = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0

    return {
        "threshold": round(float(threshold), 5),
        "pr_auc": round(pr_auc, 5),
        "roc_auc": round(roc_auc, 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "fpr": round(fpr_val, 5),
        "fnr": round(fnr_val, 5),
        "recall_at_2pct_fpr": round(recall_at_fpr(y_true, y_score, max_fpr=0.02), 5),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def compute_hybrid_business_evaluation(
    y_true: np.ndarray,
    decisions: np.ndarray,
    quadrants: np.ndarray,
    disagreements: np.ndarray,
    cost_cfg: dict[str, float],
) -> dict[str, Any]:
    """Evaluate 4-quadrant hybrid decisions using operational metrics and business cost matrix."""
    is_fraud = y_true == 1
    is_legit = y_true == 0

    blocked = decisions == "HARD_BLOCK"
    review = decisions == "MANUAL_REVIEW"
    step_up = decisions == "STEP_UP_AUTH"
    approved = decisions == "APPROVE"
    intervened = blocked | review | step_up

    fraud_total = int(is_fraud.sum())
    legit_total = int(is_legit.sum())

    fraud_blocked = int((is_fraud & blocked).sum())
    fraud_intervened = int((is_fraud & intervened).sum())
    fraud_missed = int((is_fraud & approved).sum())

    legit_blocked = int((is_legit & blocked).sum())
    legit_review = int((is_legit & review).sum())
    legit_step_up = int((is_legit & step_up).sum())

    total_cost = (
        fraud_missed * float(cost_cfg.get("missed_fraud_cost", 500.0))
        + legit_blocked * float(cost_cfg.get("false_block_cost", 120.0))
        + legit_review * float(cost_cfg.get("manual_review_cost", 25.0))
        + legit_step_up * float(cost_cfg.get("step_up_auth_cost", 5.0))
    )

    # Also compute standalone XGBoost-only cost for apples-to-apples comparison
    quadrant_counts = {
        q: int((quadrants == q).sum())
        for q in ["HIGH_XGB_HIGH_ISO", "HIGH_XGB_LOW_ISO", "LOW_XGB_HIGH_ISO", "LOW_XGB_LOW_ISO"]
    }
    decision_counts = {
        d: int((decisions == d).sum())
        for d in ["APPROVE", "STEP_UP_AUTH", "MANUAL_REVIEW", "HARD_BLOCK"]
    }

    return {
        "total_transactions": int(len(y_true)),
        "fraud_total": fraud_total,
        "fraud_recall_strict_block": round(fraud_blocked / max(fraud_total, 1), 5),
        "fraud_recall_with_step_up_or_review": round(fraud_intervened / max(fraud_total, 1), 5),
        "fraud_precision_hard_block": round(fraud_blocked / max(int(blocked.sum()), 1), 5),
        "fraud_incorrectly_approved": fraud_missed,
        "legit_incorrectly_blocked": legit_blocked,
        "false_block_rate": round(legit_blocked / max(legit_total, 1), 5),
        "manual_review_volume": int(review.sum()),
        "step_up_auth_volume": int(step_up.sum()),
        "layer_disagreement_count": int(disagreements.sum()),
        "layer_disagreement_rate": round(float(disagreements.mean()), 5),
        "estimated_business_cost": round(float(total_cost), 2),
        "quadrant_counts": quadrant_counts,
        "decision_counts": decision_counts,
    }


def compute_standalone_cost(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    cost_cfg: dict[str, float],
) -> float:
    """Compute business cost when a single model directly blocks above threshold."""
    flagged = y_score >= threshold
    fraud_missed = int(((y_true == 1) & (~flagged)).sum())
    legit_blocked = int(((y_true == 0) & flagged).sum())
    return round(
        fraud_missed * float(cost_cfg.get("missed_fraud_cost", 500.0))
        + legit_blocked * float(cost_cfg.get("false_block_cost", 120.0)),
        2,
    )


def generate_evaluation_plots(
    y_test: np.ndarray,
    model_scores: dict[str, np.ndarray],
    iso_scores_test: np.ndarray,
    shap_mean_abs: dict[str, float],
    artifacts_dir: Path,
) -> dict[str, str]:
    """Save clean PR-curve, anomaly score distribution, and global SHAP plots."""
    plt = _get_pyplot()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # 1. Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    for name, scores in model_scores.items():
        prec, rec, _ = precision_recall_curve(y_test, scores)
        ap = average_precision_score(y_test, scores)
        ax.plot(rec, prec, linewidth=2.0, label=f"{name} (PR-AUC={ap:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Comparison (Holdout Test Set)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", frameon=True)
    pr_path = artifacts_dir / "pr_curve.png"
    fig.tight_layout()
    fig.savefig(pr_path, dpi=150)
    plt.close(fig)
    paths["pr_curve"] = str(pr_path)

    # 2. Isolation Forest Score Distribution (Legit vs Fraud)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(iso_scores_test[y_test == 0], bins=40, density=True, alpha=0.65, label="Legitimate", color="#3b82f6")
    ax.hist(iso_scores_test[y_test == 1], bins=40, density=True, alpha=0.65, label="Fraud", color="#ef4444")
    ax.set_xlabel("Normalized Anomaly Score [0, 1]")
    ax.set_ylabel("Density")
    ax.set_title("Layer 2 Normalized Anomaly Score Distribution (Test)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    anom_path = artifacts_dir / "anomaly_scores.png"
    fig.tight_layout()
    fig.savefig(anom_path, dpi=150)
    plt.close(fig)
    paths["anomaly_scores"] = str(anom_path)

    # 3. Global Mean |SHAP| Top-12 Features
    top_items = sorted(shap_mean_abs.items(), key=lambda x: x[1], reverse=True)[:12][::-1]
    if top_items:
        fig, ax = plt.subplots(figsize=(7.5, 5.0))
        labels = [k for k, _ in top_items]
        vals = [v for _, v in top_items]
        ax.barh(labels, vals, color="#0f172a")
        ax.set_xlabel("Mean |SHAP Value| (Impact on Log-Odds)")
        ax.set_title("Global Layer 1 Feature Importance (TreeSHAP)")
        ax.grid(axis="x", alpha=0.25)
        shap_path = artifacts_dir / "shap_summary.png"
        fig.tight_layout()
        fig.savefig(shap_path, dpi=150)
        plt.close(fig)
        paths["shap_summary"] = str(shap_path)

    return paths
