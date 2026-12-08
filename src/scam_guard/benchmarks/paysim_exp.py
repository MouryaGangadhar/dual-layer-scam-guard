"""Independent PaySim benchmark experiment (strictly chronological, transaction-time audited)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from scam_guard.config import get_project_root, load_thresholds_config
from scam_guard.inference.fusion import fuse_batch
from scam_guard.training.evaluate import (
    compute_binary_metrics,
    compute_hybrid_business_evaluation,
    compute_standalone_cost,
    select_threshold_for_fpr,
)
from scam_guard.training.train_anomaly import normalize_anomaly_scores
from scam_guard.training.train_xgb import _calibrate_prefit

PAYSIM_TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")


def build_causal_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly pre-transaction rolling origin/destination features in chronological order.

    Every feature for row i uses ONLY rows j < i with step[j] <= step[i] (specifically prior
    transactions in file/step order), preventing any future leakage.
    """
    n = len(df)
    orig_prev_cnt = np.zeros(n, dtype=np.float32)
    orig_prev_mean_amt = np.zeros(n, dtype=np.float32)
    steps_since_last = np.full(n, 744.0, dtype=np.float32)
    dest_prev_cnt = np.zeros(n, dtype=np.float32)

    orig_stats: dict[str, list[float]] = {}  # [count, sum_amt, last_step]
    dest_counts: dict[str, int] = {}

    steps = df["step"].to_numpy(dtype=np.int32)
    amounts = df["amount"].to_numpy(dtype=np.float64)
    origs = df["nameOrig"].astype(str).to_numpy()
    dests = df["nameDest"].astype(str).to_numpy()

    for i in range(n):
        o = origs[i]
        d = dests[i]
        s = float(steps[i])
        amt = float(amounts[i])

        if o in orig_stats:
            cnt, sum_a, last_s = orig_stats[o]
            orig_prev_cnt[i] = cnt
            orig_prev_mean_amt[i] = sum_a / cnt
            steps_since_last[i] = max(0.0, s - last_s)
            orig_stats[o][0] = cnt + 1.0
            orig_stats[o][1] = sum_a + amt
            orig_stats[o][2] = s
        else:
            orig_stats[o] = [1.0, amt, s]

        d_cnt = dest_counts.get(d, 0)
        dest_prev_cnt[i] = float(d_cnt)
        dest_counts[d] = d_cnt + 1

    amt_arr = amounts.astype(np.float32)
    amt_to_prev = np.where(
        orig_prev_cnt > 0,
        amt_arr / (orig_prev_mean_amt + 1.0),
        1.0,
    ).astype(np.float32)

    return pd.DataFrame(
        {
            "orig_prev_cnt": orig_prev_cnt,
            "orig_prev_mean_amt": np.log1p(np.maximum(orig_prev_mean_amt, 0.0)).astype(np.float32),
            "amt_to_orig_prev_ratio": np.log1p(np.maximum(amt_to_prev, 0.0)).astype(np.float32),
            "steps_since_last_tx": np.log1p(steps_since_last).astype(np.float32),
            "dest_prev_cnt": np.log1p(dest_prev_cnt).astype(np.float32),
        }
    )


def build_paysim_feature_matrices(df: pd.DataFrame) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    """Build two strictly pre-transaction PaySim feature sets:

    - P1 (Pre-tx with Balances): includes pre-tx oldbalanceOrg/oldbalanceDest, excludes post-tx
      newbalanceOrig/newbalanceDest and heuristic isFlaggedFraud.
    - P2 (Balance-Quirk-Free Behavioral): excludes all simulator balance columns to prevent
      exploiting PaySim's deterministic oldbalanceOrg == amount quirk; uses causal rolling stats.
    """
    n = len(df)
    amt = np.maximum(df["amount"].to_numpy(dtype=np.float32), 0.0)
    log_amt = np.log1p(amt)
    hour = (df["step"].to_numpy(dtype=np.float32) % 24.0)
    angle = 2.0 * np.pi * (hour / 24.0)
    hour_sin = np.sin(angle).astype(np.float32)
    hour_cos = np.cos(angle).astype(np.float32)
    dest_is_merchant = df["nameDest"].astype(str).str.startswith("M").to_numpy(dtype=np.float32)

    type_cols = []
    type_names = []
    t_series = df["type"].astype(str)
    for t in PAYSIM_TYPES:
        type_cols.append((t_series == t).to_numpy(dtype=np.float32))
        type_names.append(f"type_{t}")

    causal = build_causal_history_features(df)

    # P2: Balance-quirk-free behavioral features
    p2_cols = [
        log_amt,
        hour_sin,
        hour_cos,
        dest_is_merchant,
        causal["orig_prev_cnt"].to_numpy(dtype=np.float32),
        causal["orig_prev_mean_amt"].to_numpy(dtype=np.float32),
        causal["amt_to_orig_prev_ratio"].to_numpy(dtype=np.float32),
        causal["steps_since_last_tx"].to_numpy(dtype=np.float32),
        causal["dest_prev_cnt"].to_numpy(dtype=np.float32),
        *type_cols,
    ]
    p2_names = [
        "log_amount",
        "hour_sin",
        "hour_cos",
        "dest_is_merchant",
        "orig_prev_cnt",
        "log_orig_prev_mean_amt",
        "log_amt_to_orig_prev_ratio",
        "log_steps_since_last_tx",
        "log_dest_prev_cnt",
        *type_names,
    ]
    X_p2 = np.column_stack(p2_cols).astype(np.float32)

    # P1: Pre-tx balances added (explicitly excluding newbalanceOrig, newbalanceDest, isFlaggedFraud)
    old_org = np.maximum(df["oldbalanceOrg"].to_numpy(dtype=np.float32), 0.0)
    old_dest = np.maximum(df["oldbalanceDest"].to_numpy(dtype=np.float32), 0.0)
    amt_to_old_org = np.log1p(np.maximum(amt / (old_org + 1.0), 0.0)).astype(np.float32)
    org_has_funds = (old_org > 0).astype(np.float32)
    exact_cover_ratio = np.clip(amt / np.maximum(old_org, 1.0), 0.0, 10.0).astype(np.float32)

    p1_cols = [
        *p2_cols,
        np.log1p(old_org).astype(np.float32),
        np.log1p(old_dest).astype(np.float32),
        amt_to_old_org,
        org_has_funds,
        exact_cover_ratio,
    ]
    p1_names = [
        *p2_names,
        "log_oldbalanceOrg",
        "log_oldbalanceDest",
        "log_amt_to_oldbalanceOrg",
        "org_has_funds",
        "amt_to_oldbalanceOrg_clipped",
    ]
    X_p1 = np.column_stack(p1_cols).astype(np.float32)

    assert len(p1_names) == X_p1.shape[1] and len(p2_names) == X_p2.shape[1]
    assert n == X_p1.shape[0]
    return X_p1, p1_names, X_p2, p2_names


def _evaluate_suite(
    label: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_thr: np.ndarray,
    y_thr: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cost_cfg: dict[str, float],
    decision_map: dict[str, str],
    save_dir: Path | None = None,
    feature_names: list[str] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run LogReg, RandomForest, XGBoost (calibrated), IsolationForest (PCA vs No-PCA), and Hybrid."""
    target_fpr = 0.015

    # 1. Logistic Regression (sample at most 1.5M train rows chronologically if huge for fast convergence)
    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=400, class_weight="balanced", C=1.0, random_state=seed)),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    lr_thr_prob = lr_pipe.predict_proba(X_thr)[:, 1]
    lr_thr = select_threshold_for_fpr(y_thr, lr_thr_prob, target_fpr=target_fpr)
    lr_test_prob = lr_pipe.predict_proba(X_test)[:, 1]

    # 2. Random Forest (subsample per tree for 16GB RAM efficiency on 4.9M rows)
    rf_max_samples = min(200_000, len(X_train))
    rf_clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=10,
        max_samples=rf_max_samples,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    rf_clf.fit(X_train, y_train)
    rf_thr_prob = rf_clf.predict_proba(X_thr)[:, 1]
    rf_thr = select_threshold_for_fpr(y_thr, rf_thr_prob, target_fpr=target_fpr)
    rf_test_prob = rf_clf.predict_proba(X_test)[:, 1]

    # 3. XGBoost (calibrated on separate X_cal, threshold tuned on X_thr)
    spw = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    xgb_raw = XGBClassifier(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=10,
        reg_lambda=2.0,
        scale_pos_weight=spw,
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=-1,
        random_state=seed,
    )
    xgb_raw.fit(X_train, y_train, eval_set=[(X_cal, y_cal)], verbose=False)
    xgb_cal = _calibrate_prefit(xgb_raw, X_cal, y_cal, method="sigmoid")
    xgb_thr_prob = xgb_cal.predict_proba(X_thr)[:, 1]
    xgb_thr = select_threshold_for_fpr(y_thr, xgb_thr_prob, target_fpr=target_fpr)
    xgb_test_prob = xgb_cal.predict_proba(X_test)[:, 1]

    # 4. Isolation Forest (trained strictly on legit training rows; PCA vs non-PCA)
    X_train_legit = X_train[y_train == 0]
    if len(X_train_legit) > 600_000:
        # Take chronological tail of legit train rows (most recent normal behavior before val)
        X_train_legit_fit = X_train_legit[-600_000:]
    else:
        X_train_legit_fit = X_train_legit

    def _run_iso(use_pca: bool) -> tuple[Pipeline, float, float, float, np.ndarray, np.ndarray, dict[str, Any]]:
        steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]
        if use_pca:
            steps.append(("pca", PCA(n_components=0.95, random_state=seed)))
        steps.append(
            (
                "isoforest",
                IsolationForest(
                    n_estimators=150,
                    contamination=0.015,
                    max_samples=1024,
                    n_jobs=-1,
                    random_state=seed,
                ),
            )
        )
        pipe = Pipeline(steps)
        pipe.fit(X_train_legit_fit)
        cal_raw = -pipe.decision_function(X_cal)
        cal_legit = cal_raw[y_cal == 0]
        s_low = float(np.quantile(cal_legit, 0.05))
        s_high = float(np.quantile(cal_legit, 0.995))

        thr_norm = normalize_anomaly_scores(-pipe.decision_function(X_thr), s_low, s_high)
        iso_thr = float(np.quantile(thr_norm[y_thr == 0], 0.98))

        t0 = time.perf_counter()
        test_norm = normalize_anomaly_scores(-pipe.decision_function(X_test), s_low, s_high)
        lat_1k = ((time.perf_counter() - t0) * 1000.0) / max(len(X_test) / 1000.0, 1e-6)

        info: dict[str, Any] = {
            "threshold": round(iso_thr, 5),
            "test_latency_ms_per_1k": round(lat_1k, 3),
            "val_thr": compute_binary_metrics(y_thr, thr_norm, iso_thr),
            "test": compute_binary_metrics(y_test, test_norm, iso_thr),
            "test_business_cost": compute_standalone_cost(y_test, test_norm, iso_thr, cost_cfg),
        }
        if use_pca:
            info["pca_n_components"] = int(pipe.named_steps["pca"].n_components_)
            info["pca_explained_variance"] = round(float(pipe.named_steps["pca"].explained_variance_ratio_.sum()), 5)
        return pipe, s_low, s_high, iso_thr, thr_norm, test_norm, info

    iso_no_pca = _run_iso(use_pca=False)
    iso_pca = _run_iso(use_pca=True)
    chosen_iso = iso_pca if iso_pca[6]["val_thr"]["pr_auc"] >= iso_no_pca[6]["val_thr"]["pr_auc"] - 0.005 else iso_no_pca
    chosen_name = "with_pca" if chosen_iso is iso_pca else "without_pca"

    # 5. Hybrid 4-Quadrant Fusion
    fused_test = fuse_batch(
        xgb_probs=xgb_test_prob,
        iso_scores=chosen_iso[5],
        xgb_threshold=xgb_thr,
        iso_threshold=chosen_iso[3],
        manual_review_ratio=0.70,
        decision_map=decision_map,
    )
    hybrid_test = compute_hybrid_business_evaluation(
        y_true=y_test,
        decisions=fused_test["decisions"],
        quadrants=fused_test["quadrants"],
        disagreements=fused_test["disagreements"],
        cost_cfg=cost_cfg,
    )
    # Also compute per-action confirmed fraud & legit breakdown
    action_breakdown = {}
    for act in ["APPROVE", "STEP_UP_AUTH", "MANUAL_REVIEW", "HARD_BLOCK"]:
        m = fused_test["decisions"] == act
        action_breakdown[act] = {
            "total": int(m.sum()),
            "confirmed_fraud": int(((y_test == 1) & m).sum()),
            "confirmed_legit": int(((y_test == 0) & m).sum()),
        }

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(xgb_raw, save_dir / f"xgb_raw_{label}.joblib")
        joblib.dump(xgb_cal, save_dir / f"xgb_cal_{label}.joblib")
        joblib.dump(chosen_iso[0], save_dir / f"anomaly_{label}.joblib")
        with (save_dir / f"metadata_{label}.json").open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "benchmark": "paysim",
                    "config": label,
                    "trained_at": datetime.now(timezone.utc).isoformat(),
                    "feature_names": feature_names or [],
                    "xgb_threshold": xgb_thr,
                    "iso_threshold": chosen_iso[3],
                    "selected_anomaly_variant": chosen_name,
                },
                fh,
                indent=2,
            )

    return {
        "config": label,
        "n_features": int(X_train.shape[1]),
        "feature_names": feature_names or [],
        "supervised": {
            "logistic_regression": {
                "val_thr": compute_binary_metrics(y_thr, lr_thr_prob, lr_thr),
                "test": compute_binary_metrics(y_test, lr_test_prob, lr_thr),
                "test_business_cost": compute_standalone_cost(y_test, lr_test_prob, lr_thr, cost_cfg),
            },
            "random_forest": {
                "val_thr": compute_binary_metrics(y_thr, rf_thr_prob, rf_thr),
                "test": compute_binary_metrics(y_test, rf_test_prob, rf_thr),
                "test_business_cost": compute_standalone_cost(y_test, rf_test_prob, rf_thr, cost_cfg),
            },
            "xgboost_calibrated": {
                "scale_pos_weight": round(spw, 3),
                "val_thr": compute_binary_metrics(y_thr, xgb_thr_prob, xgb_thr),
                "test": compute_binary_metrics(y_test, xgb_test_prob, xgb_thr),
                "test_business_cost": compute_standalone_cost(y_test, xgb_test_prob, xgb_thr, cost_cfg),
            },
        },
        "anomaly": {
            "selected_variant": chosen_name,
            "without_pca": iso_no_pca[6],
            "with_pca": iso_pca[6],
        },
        "hybrid_test": hybrid_test,
        "hybrid_test_action_breakdown": action_breakdown,
    }


def run_paysim_experiment() -> dict[str, Any]:
    root = get_project_root()
    paysim_path = root / "data" / "raw" / "paysim" / "PS_20174392719_1491204439457_log.csv"
    if not paysim_path.exists():
        raise FileNotFoundError(f"PaySim CSV not found at {paysim_path}")

    thr_cfg = load_thresholds_config()
    cost_cfg = thr_cfg["business_costs"]
    decision_map = thr_cfg["decisions"]

    dtypes = {
        "step": "int32",
        "type": "category",
        "amount": "float32",
        "nameOrig": "string",
        "oldbalanceOrg": "float32",
        "newbalanceOrig": "float32",
        "nameDest": "string",
        "oldbalanceDest": "float32",
        "newbalanceDest": "float32",
        "isFraud": "int8",
        "isFlaggedFraud": "int8",
    }
    print("Loading PaySim CSV...")
    df = pd.read_csv(paysim_path, dtype=dtypes)
    # Ensure chronological stability by step while preserving file arrival order within step
    df = df.sort_values("step", kind="mergesort").reset_index(drop=True)

    print("Engineering strictly pre-transaction P1 & P2 features (with causal history)...")
    X_p1, p1_names, X_p2, p2_names = build_paysim_feature_matrices(df)
    y = df["isFraud"].to_numpy(dtype=int)
    steps = df["step"].to_numpy(dtype=np.int32)

    # Strict chronological splits:
    # Train: step <= 350 (~4.94M rows, 3,901 fraud)
    # Val Calibration: 351 <= step <= 400
    # Val Threshold: 401 <= step <= 450
    # Holdout Test: step > 450 (~347.9k rows, 3,156 fraud)
    m_train = steps <= 350
    m_cal = (steps > 350) & (steps <= 400)
    m_thr = (steps > 400) & (steps <= 450)
    m_test = steps > 450

    split_summary = {
        "train_step_le_350": {"rows": int(m_train.sum()), "fraud": int(y[m_train].sum())},
        "val_cal_351_400": {"rows": int(m_cal.sum()), "fraud": int(y[m_cal].sum())},
        "val_thr_401_450": {"rows": int(m_thr.sum()), "fraud": int(y[m_thr].sum())},
        "test_step_gt_450": {"rows": int(m_test.sum()), "fraud": int(y[m_test].sum())},
    }
    print("Split summary:", split_summary)

    art_dir = root / "artifacts" / "benchmarks" / "paysim"
    print("Running PaySim Config P1 (Pre-tx features + oldbalanceOrg/Dest, no newbalance/isFlaggedFraud)...")
    res_p1 = _evaluate_suite(
        "p1_pre_tx_with_balances",
        X_p1[m_train], y[m_train],
        X_p1[m_cal], y[m_cal],
        X_p1[m_thr], y[m_thr],
        X_p1[m_test], y[m_test],
        cost_cfg=cost_cfg,
        decision_map=decision_map,
        save_dir=art_dir,
        feature_names=p1_names,
    )

    print("Running PaySim Config P2 (Balance-quirk-free behavioral features only)...")
    res_p2 = _evaluate_suite(
        "p2_balance_quirk_free",
        X_p2[m_train], y[m_train],
        X_p2[m_cal], y[m_cal],
        X_p2[m_thr], y[m_thr],
        X_p2[m_test], y[m_test],
        cost_cfg=cost_cfg,
        decision_map=decision_map,
        save_dir=art_dir,
        feature_names=p2_names,
    )

    report = {
        "dataset": "PaySim (ealaxi/paysim1)",
        "total_rows": int(len(df)),
        "total_fraud": int(y.sum()),
        "split_summary": split_summary,
        "audit_notes": [
            "Excluded post-transaction settled balances (newbalanceOrig, newbalanceDest) and rule flag (isFlaggedFraud) to avoid target leakage.",
            "P1 retains pre-tx oldbalanceOrg/oldbalanceDest, which still reflects PaySim's simulator artifact where 97.82% of fraud has oldbalanceOrg == amount vs 0.0% legit.",
            "P2 removes all balance columns and evaluates causal pre-transaction customer/destination rolling counts & amount ratios.",
        ],
        "p1_pre_tx_with_balances": res_p1,
        "p2_balance_quirk_free": res_p2,
    }

    out_path = root / "reports" / "phase7b" / "paysim_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"Saved PaySim results to {out_path}")
    return report


if __name__ == "__main__":
    rep = run_paysim_experiment()
    for cfg_key in ["p1_pre_tx_with_balances", "p2_balance_quirk_free"]:
        print(f"\n=== PaySim {cfg_key} (Test Holdout step > 450) ===")
        for m, vals in rep[cfg_key]["supervised"].items():
            t = vals["test"]
            print(f"  {m:20s}: PR-AUC={t['pr_auc']:.4f} | ROC-AUC={t['roc_auc']:.4f} | Prec={t['precision']:.4f} | Rec={t['recall']:.4f} | FPR={t['fpr']:.4f} | Cost={vals['test_business_cost']:.1f}")
        for ak in ["without_pca", "with_pca"]:
            t = rep[cfg_key]["anomaly"][ak]["test"]
            print(f"  iso_{ak:16s}: PR-AUC={t['pr_auc']:.4f} | ROC-AUC={t['roc_auc']:.4f} | Rec={t['recall']:.4f} | FPR={t['fpr']:.4f} | Cost={rep[cfg_key]['anomaly'][ak]['test_business_cost']:.1f}")
        h = rep[cfg_key]["hybrid_test"]
        print(f"  Hybrid ({rep[cfg_key]['anomaly']['selected_variant']}): StrictRec={h['fraud_recall_strict_block']:.4f} | IntervRec={h['fraud_recall_with_step_up_or_review']:.4f} | FalseBlockRate={h['false_block_rate']:.4f} | Cost={h['estimated_business_cost']:.1f}")
        print(f"  Actions: {rep[cfg_key]['hybrid_test_action_breakdown']}")
