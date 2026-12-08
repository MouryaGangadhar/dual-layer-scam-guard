"""Layer 1 Supervised Fraud Model: XGBoost + probability calibration + FPR-targeted thresholding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

from scam_guard.training.evaluate import select_threshold_for_fpr


@dataclass
class XGBTrainingResult:
    raw_model: XGBClassifier
    calibrated_model: Any
    threshold: float
    scale_pos_weight: float
    val_probs: np.ndarray
    test_probs: np.ndarray


def _calibrate_prefit(raw_model: XGBClassifier, X_val: np.ndarray, y_val: np.ndarray, method: str) -> Any:
    """Calibrate an already-fitted classifier cleanly across scikit-learn 1.4-1.6+."""
    try:
        from sklearn.frozen import FrozenEstimator  # scikit-learn >= 1.6

        calibrator = CalibratedClassifierCV(FrozenEstimator(raw_model), method=method)
        calibrator.fit(X_val, y_val)
        return calibrator
    except ImportError:
        calibrator = CalibratedClassifierCV(raw_model, method=method, cv="prefit")
        calibrator.fit(X_val, y_val)
        return calibrator


def train_xgboost_layer(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    model_cfg: dict[str, Any],
    seed: int = 42,
) -> XGBTrainingResult:
    """Train imbalanced XGBoost classifier, calibrate on Month 5 val, and tune threshold."""
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = float(neg_count / max(pos_count, 1))

    xgb_cfg = model_cfg["supervised"]["xgboost"]
    raw_model = XGBClassifier(
        n_estimators=int(xgb_cfg["n_estimators"]),
        max_depth=int(xgb_cfg["max_depth"]),
        learning_rate=float(xgb_cfg["learning_rate"]),
        subsample=float(xgb_cfg["subsample"]),
        colsample_bytree=float(xgb_cfg["colsample_bytree"]),
        min_child_weight=int(xgb_cfg["min_child_weight"]),
        reg_lambda=float(xgb_cfg["reg_lambda"]),
        scale_pos_weight=scale_pos_weight,
        eval_metric=str(xgb_cfg["eval_metric"]),
        n_jobs=int(xgb_cfg["n_jobs"]),
        random_state=seed,
        tree_method="hist",
    )
    raw_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    cal_method = str(model_cfg["supervised"].get("calibration_method", "sigmoid"))
    calibrated_model = _calibrate_prefit(raw_model, X_val, y_val, method=cal_method)

    val_probs = calibrated_model.predict_proba(X_val)[:, 1]
    test_probs = calibrated_model.predict_proba(X_test)[:, 1]

    target_fpr = float(model_cfg["supervised"]["target_fpr"])
    threshold = select_threshold_for_fpr(y_val, val_probs, target_fpr=target_fpr)

    return XGBTrainingResult(
        raw_model=raw_model,
        calibrated_model=calibrated_model,
        threshold=threshold,
        scale_pos_weight=scale_pos_weight,
        val_probs=val_probs,
        test_probs=test_probs,
    )
