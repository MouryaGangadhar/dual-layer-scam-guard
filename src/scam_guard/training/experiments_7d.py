"""Phase 7D: Intelligent Hybrid Fusion, Cost-Sensitive Optimization, Calibration & Cross-Dataset Evaluation."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".cache" / "matplotlib"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from scam_guard.benchmarks.baf_exp import prepare_baf_features
from scam_guard.benchmarks.paysim_exp import build_paysim_feature_matrices
from scam_guard.config import get_project_root, load_model_config
from scam_guard.data.challenge_legit import CHALLENGE_SCENARIOS, generate_legitimate_challenge_dataset
from scam_guard.data.generate_v2 import FRAUD_ARCHETYPES, generate_causal_v2_dataset
from scam_guard.decision.context import extract_context_indicators
from scam_guard.decision.cost_model import BusinessCostModel
from scam_guard.decision.policies import ALL_STRATEGIES, LearnedFusionStacker, apply_strategy
from scam_guard.features.transformer import FeatureTransformer
from scam_guard.training.evaluate import select_threshold_for_fpr
from scam_guard.training.train_anomaly import normalize_anomaly_scores
from scam_guard.training.train_xgb import _calibrate_prefit

DEV_SEEDS = [101, 202, 303]
FINAL_SEEDS = [404, 505, 606]


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform [0, 1] bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return round(float(ece), 6)


def calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    return {
        "brier_score": round(float(brier_score_loss(y_true, p)), 6),
        "log_loss": round(float(log_loss(y_true, p, labels=[0, 1])), 6),
        "ece_10bin": compute_ece(y_true, p, n_bins=10),
    }


def _fit_xgb_and_iso(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_thr: np.ndarray,
    y_thr: np.ndarray,
    model_cfg: dict[str, Any],
    seed: int,
    iso_train_cap: int | None = None,
) -> dict[str, Any]:
    """Fit Layer 1 XGBoost (calibrated on cal) and Layer 2 Isolation Forest (PCA vs no-PCA on thr)."""
    xgb_cfg = model_cfg["supervised"]["xgboost"]
    spw = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    xgb_raw = XGBClassifier(
        n_estimators=int(xgb_cfg["n_estimators"]),
        max_depth=int(xgb_cfg["max_depth"]),
        learning_rate=float(xgb_cfg["learning_rate"]),
        subsample=float(xgb_cfg["subsample"]),
        colsample_bytree=float(xgb_cfg["colsample_bytree"]),
        min_child_weight=int(xgb_cfg["min_child_weight"]),
        reg_lambda=float(xgb_cfg["reg_lambda"]),
        scale_pos_weight=spw,
        eval_metric=str(xgb_cfg["eval_metric"]),
        n_jobs=-1,
        random_state=seed,
        tree_method="hist",
    )
    xgb_raw.fit(X_train, y_train, verbose=False)
    xgb_cal = _calibrate_prefit(xgb_raw, X_cal, y_cal, method="sigmoid")

    X_train_legit = X_train[y_train == 0]
    if iso_train_cap is not None and len(X_train_legit) > iso_train_cap:
        X_train_legit_fit = X_train_legit[-iso_train_cap:]
    else:
        X_train_legit_fit = X_train_legit

    anom_cfg = model_cfg["unsupervised"]

    def _fit_iso(use_pca: bool) -> dict[str, Any]:
        steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]
        if use_pca:
            steps.append(("pca", PCA(n_components=float(anom_cfg["pca_variance"]), random_state=seed)))
        steps.append(
            (
                "isoforest",
                IsolationForest(
                    n_estimators=int(anom_cfg["n_estimators"]),
                    contamination=float(anom_cfg["contamination"]),
                    max_samples=1024 if len(X_train_legit_fit) > 100_000 else anom_cfg["max_samples"],
                    n_jobs=-1,
                    random_state=seed,
                ),
            )
        )
        pipe = Pipeline(steps)
        pipe.fit(X_train_legit_fit)
        cal_raw = -pipe.decision_function(X_cal)
        cal_legit = cal_raw[y_cal == 0]
        s_low = float(np.quantile(cal_legit, float(anom_cfg["score_quantile_low"])))
        s_high = float(np.quantile(cal_legit, float(anom_cfg["score_quantile_high"])))
        thr_scores = normalize_anomaly_scores(-pipe.decision_function(X_thr), s_low, s_high)
        iso_thr = float(np.quantile(thr_scores[y_thr == 0], float(anom_cfg["threshold_quantile"])))
        val_pr = float(average_precision_score(y_thr, thr_scores)) if len(np.unique(y_thr)) > 1 else 0.0
        return {
            "variant": "with_pca" if use_pca else "without_pca",
            "pipe": pipe,
            "score_low": s_low,
            "score_high": s_high,
            "threshold": iso_thr,
            "val_pr_auc": val_pr,
        }

    iso_no = _fit_iso(False)
    iso_pca = _fit_iso(True)
    chosen_iso = iso_pca if iso_pca["val_pr_auc"] > iso_no["val_pr_auc"] else iso_no

    return {
        "xgb_raw": xgb_raw,
        "xgb_cal": xgb_cal,
        "iso_no_pca": iso_no,
        "iso_with_pca": iso_pca,
        "chosen_iso": chosen_iso,
    }


def _generate_temporal_oof_predictions(
    X_folds: list[np.ndarray],
    y_folds: list[np.ndarray],
    ctx_folds: list[pd.DataFrame],
    model_cfg: dict[str, Any],
    seed: int,
    iso_train_cap: int | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray]:
    """Generate strictly causal expanding-window OOF predictions across chronological folds.

    Fold k is predicted ONLY by base models trained on folds 0..k-1.
    """
    oof_xgb: list[np.ndarray] = []
    oof_iso: list[np.ndarray] = []
    oof_ctx: list[pd.DataFrame] = []
    oof_y: list[np.ndarray] = []

    xgb_cfg = model_cfg["supervised"]["xgboost"]
    anom_cfg = model_cfg["unsupervised"]

    for k in range(1, len(X_folds)):
        X_tr = np.vstack(X_folds[:k])
        y_tr = np.concatenate(y_folds[:k])
        X_val_k = X_folds[k]
        y_val_k = y_folds[k]
        if len(np.unique(y_tr)) < 2:
            continue

        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
        clf = XGBClassifier(
            n_estimators=min(180, int(xgb_cfg["n_estimators"])),
            max_depth=int(xgb_cfg["max_depth"]),
            learning_rate=float(xgb_cfg["learning_rate"]),
            subsample=float(xgb_cfg["subsample"]),
            colsample_bytree=float(xgb_cfg["colsample_bytree"]),
            min_child_weight=int(xgb_cfg["min_child_weight"]),
            reg_lambda=float(xgb_cfg["reg_lambda"]),
            scale_pos_weight=spw,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=seed + k,
            tree_method="hist",
        )
        clf.fit(X_tr, y_tr, verbose=False)
        # Mild Platt scaling via earlier half or raw calibrated inside later cal step; here raw probabilities feed logit
        p_k = clf.predict_proba(X_val_k)[:, 1]

        X_tr_legit = X_tr[y_tr == 0]
        if iso_train_cap is not None and len(X_tr_legit) > iso_train_cap:
            X_tr_legit = X_tr_legit[-iso_train_cap:]
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "isoforest",
                    IsolationForest(
                        n_estimators=120,
                        contamination=float(anom_cfg["contamination"]),
                        max_samples=1024 if len(X_tr_legit) > 100_000 else "auto",
                        n_jobs=-1,
                        random_state=seed + k,
                    ),
                ),
            ]
        )
        pipe.fit(X_tr_legit)
        tr_raw = -pipe.decision_function(X_tr_legit)
        s_low = float(np.quantile(tr_raw, 0.05))
        s_high = float(np.quantile(tr_raw, 0.995))
        iso_k = normalize_anomaly_scores(-pipe.decision_function(X_val_k), s_low, s_high)

        oof_xgb.append(p_k)
        oof_iso.append(iso_k)
        oof_ctx.append(ctx_folds[k])
        oof_y.append(y_val_k)

    return (
        np.concatenate(oof_xgb),
        np.concatenate(oof_iso),
        pd.concat(oof_ctx, ignore_index=True),
        np.concatenate(oof_y),
    )


def _evaluate_discrete_policy(
    y: np.ndarray,
    decisions: np.ndarray,
    cost_model: BusinessCostModel,
    amounts: np.ndarray | None = None,
    continuous_score: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact action confusion, recall, friction, workload, and business cost."""
    is_f = y == 1
    is_l = y == 0
    n_f = int(is_f.sum())
    n_l = int(is_l.sum())

    m_blk = decisions == "HARD_BLOCK"
    m_rev = decisions == "MANUAL_REVIEW"
    m_stp = decisions == "STEP_UP_AUTH"
    m_app = decisions == "APPROVE"
    m_int = m_blk | m_rev | m_stp

    actions = {}
    for act in ["APPROVE", "STEP_UP_AUTH", "MANUAL_REVIEW", "HARD_BLOCK"]:
        m = decisions == act
        actions[act] = {
            "total": int(m.sum()),
            "confirmed_fraud": int((is_f & m).sum()),
            "confirmed_legit": int((is_l & m).sum()),
        }

    tp_blk = int((is_f & m_blk).sum())
    tp_int = int((is_f & m_int).sum())
    fp_blk = int((is_l & m_blk).sum())
    fp_int = int((is_l & m_int).sum())

    out: dict[str, Any] = {
        "rows": int(len(y)),
        "fraud_count": n_f,
        "legit_count": n_l,
        "hard_block_recall": round(tp_blk / max(n_f, 1), 5),
        "intervened_recall": round(tp_int / max(n_f, 1), 5),
        "hard_block_precision": round(tp_blk / max(int(m_blk.sum()), 1), 5),
        "intervened_precision": round(tp_int / max(int(m_int.sum()), 1), 5),
        "false_block_rate": round(fp_blk / max(n_l, 1), 5),
        "total_intervention_rate": round(fp_int / max(n_l, 1), 5),
        "manual_review_rate": round(float(m_rev.mean()), 5),
        "step_up_rate": round(float(m_stp.mean()), 5),
        "fraud_approval_rate": round(float((is_f & m_app).sum() / max(n_f, 1)), 5),
        "action_breakdown": actions,
        "realized_cost": cost_model.realized_cost(y, decisions, amounts=amounts),
    }
    if continuous_score is not None and len(np.unique(y)) > 1:
        out["pr_auc"] = round(float(average_precision_score(y, continuous_score)), 5)
        out["roc_auc"] = round(float(roc_auc_score(y, continuous_score)), 5)
    return out


def _paired_cluster_bootstrap(
    account_ids: np.ndarray,
    y: np.ndarray,
    dec_policy: np.ndarray,
    dec_baseline: np.ndarray,
    cost_model: BusinessCostModel,
    amounts: np.ndarray | None = None,
    n_boot: int = 350,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired customer-clustered bootstrap 95% CIs for (Policy - XGB_Baseline) diffs."""
    rng = np.random.default_rng(seed)
    n = len(y)
    unique_accts, inv = np.unique(account_ids, return_inverse=True)
    n_clusters = len(unique_accts)

    cost_diffs = np.empty(n_boot, dtype=float)
    rec_diffs = np.empty(n_boot, dtype=float)
    fbr_diffs = np.empty(n_boot, dtype=float)

    # Precompute integer codes for fast vectorized evaluation
    # 0=APPROVE, 1=STEP_UP_AUTH, 2=MANUAL_REVIEW, 3=HARD_BLOCK
    if n_clusters >= 0.85 * n:
        # Independent observations (e.g. PaySim / BAF): fast vectorized index resampling
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yb = y[idx]
            amtb = amounts[idx] if amounts is not None else None
            dp = dec_policy[idx]
            db = dec_baseline[idx]

            cost_diffs[b] = cost_model.realized_cost(yb, dp, amounts=amtb) - cost_model.realized_cost(yb, db, amounts=amtb)
            f_cnt = max(int((yb == 1).sum()), 1)
            l_cnt = max(int((yb == 0).sum()), 1)
            rec_diffs[b] = float(((yb == 1) & (dp != "APPROVE")).sum() - ((yb == 1) & (db != "APPROVE")).sum()) / f_cnt
            fbr_diffs[b] = float(((yb == 0) & (dp == "HARD_BLOCK")).sum() - ((yb == 0) & (db == "HARD_BLOCK")).sum()) / l_cnt
    else:
        # Clustered accounts (e.g. UPI v2): fast sorted-slice grouping without groupby.apply
        order = np.argsort(inv, kind="mergesort")
        sorted_inv = inv[order]
        boundaries = np.flatnonzero(np.diff(sorted_inv)) + 1
        slices = np.split(order, boundaries)
        for b in range(n_boot):
            sampled = rng.integers(0, n_clusters, size=n_clusters)
            idx = np.concatenate([slices[c] for c in sampled])
            yb = y[idx]
            amtb = amounts[idx] if amounts is not None else None
            dp = dec_policy[idx]
            db = dec_baseline[idx]

            cost_diffs[b] = cost_model.realized_cost(yb, dp, amounts=amtb) - cost_model.realized_cost(yb, db, amounts=amtb)
            f_cnt = max(int((yb == 1).sum()), 1)
            l_cnt = max(int((yb == 0).sum()), 1)
            rec_diffs[b] = float(((yb == 1) & (dp != "APPROVE")).sum() - ((yb == 1) & (db != "APPROVE")).sum()) / f_cnt
            fbr_diffs[b] = float(((yb == 0) & (dp == "HARD_BLOCK")).sum() - ((yb == 0) & (db == "HARD_BLOCK")).sum()) / l_cnt

    return {
        "cost_diff_mean": round(float(np.mean(cost_diffs)), 2),
        "cost_diff_ci95": [round(float(np.quantile(cost_diffs, 0.025)), 2), round(float(np.quantile(cost_diffs, 0.975)), 2)],
        "intervened_recall_diff_mean": round(float(np.mean(rec_diffs)), 5),
        "intervened_recall_diff_ci95": [round(float(np.quantile(rec_diffs, 0.025)), 5), round(float(np.quantile(rec_diffs, 0.975)), 5)],
        "false_block_rate_diff_mean": round(float(np.mean(fbr_diffs)), 5),
        "false_block_rate_diff_ci95": [round(float(np.quantile(fbr_diffs, 0.025)), 5), round(float(np.quantile(fbr_diffs, 0.975)), 5)],
    }


def _tune_dev_policy_params(
    dev_thr_data: list[dict[str, Any]],
    cost_model: BusinessCostModel,
) -> dict[str, Any]:
    """Select optimal hyperparameters for Strategies A, D, E, F strictly on Dev M5 validation slices."""
    # Strategy A: pick best FPR target / cost-optimal threshold on Dev M5
    xgb_thrs = []
    iso_thrs = []
    for item in dev_thr_data:
        xgb_thrs.append(select_threshold_for_fpr(item["y_thr"], item["xgb_thr"], target_fpr=0.015))
        iso_thrs.append(float(np.quantile(item["iso_thr"][item["y_thr"] == 0], 0.98)))

    avg_xgb_thr = round(float(np.mean(xgb_thrs)), 5)
    avg_iso_thr = round(float(np.mean(iso_thrs)), 5)

    # Strategy D grid search on Dev M5 minimizing cost subject to <= 1.2% extra legit intervention
    best_d_params = {
        "xgb_threshold": avg_xgb_thr,
        "iso_threshold": avg_iso_thr,
        "iso_support_threshold": 0.68,
        "iso_extreme_threshold": 0.85,
        "mild_xgb_floor": 0.08,
        "manual_review_ratio": 0.70,
    }
    best_d_score = float("inf")
    for iso_sup in [0.62, 0.68, 0.75]:
        for iso_ext in [0.80, 0.86, 0.92]:
            for mild in [0.05, 0.10, 0.18]:
                cand = {
                    "xgb_threshold": avg_xgb_thr,
                    "iso_threshold": avg_iso_thr,
                    "iso_support_threshold": iso_sup,
                    "iso_extreme_threshold": iso_ext,
                    "mild_xgb_floor": mild,
                    "manual_review_ratio": 0.70,
                }
                tot_cost = 0.0
                for item in dev_thr_data:
                    out = apply_strategy("D_conservative_additive", item["xgb_thr"], item["iso_thr"], item["ctx_thr"], cand, cost_model)
                    tot_cost += cost_model.realized_cost(item["y_thr"], out["decisions"])
                if tot_cost < best_d_score:
                    best_d_score = tot_cost
                    best_d_params = cand

    # Strategy E grid search on Dev M5
    best_e_params = {
        "anomaly_uplift_scale": 0.10,
        "iso_support_threshold": 0.70,
        "min_block_prob_floor": 0.35,
        "max_manual_review_rate": 0.015,
        "max_false_block_budget": 0.02,
    }
    best_e_score = float("inf")
    for uplift in [0.0, 0.06, 0.12, 0.18]:
        for blk_floor in [0.30, 0.40, 0.50]:
            cand = {
                "anomaly_uplift_scale": uplift,
                "iso_support_threshold": 0.70,
                "min_block_prob_floor": blk_floor,
                "max_manual_review_rate": 0.015,
                "max_false_block_budget": 0.02,
            }
            tot_cost = 0.0
            for item in dev_thr_data:
                out = apply_strategy("E_cost_sensitive", item["xgb_thr"], item["iso_thr"], item["ctx_thr"], cand, cost_model)
                tot_cost += cost_model.realized_cost(item["y_thr"], out["decisions"])
            if tot_cost < best_e_score:
                best_e_score = tot_cost
                best_e_params = cand

    # Strategy F: compare Logistic Regression vs GBDT stacking on Dev M5
    lr_costs = []
    gbdt_costs = []
    for item in dev_thr_data:
        out_lr = apply_strategy("F_learned_fusion", item["xgb_thr"], item["iso_thr"], item["ctx_thr"], best_e_params, cost_model, fusion_probs=item["f_lr_thr"])
        out_gb = apply_strategy("F_learned_fusion", item["xgb_thr"], item["iso_thr"], item["ctx_thr"], best_e_params, cost_model, fusion_probs=item["f_gbdt_thr"])
        lr_costs.append(cost_model.realized_cost(item["y_thr"], out_lr["decisions"]))
        gbdt_costs.append(cost_model.realized_cost(item["y_thr"], out_gb["decisions"]))

    chosen_meta = "logistic_regression" if sum(lr_costs) <= sum(gbdt_costs) else "gbdt"
    return {
        "policy_version": "p7d-frozen-v1",
        "dev_xgb_threshold_mean": avg_xgb_thr,
        "dev_iso_threshold_mean": avg_iso_thr,
        "D_conservative_additive": best_d_params,
        "E_cost_sensitive": best_e_params,
        "F_learned_fusion": {
            "selected_meta_type": chosen_meta,
            "dev_lr_total_cost": round(sum(lr_costs), 2),
            "dev_gbdt_total_cost": round(sum(gbdt_costs), 2),
            "f_decision_mode": "cost_sensitive",
            **best_e_params,
        },
        "cost_model": cost_model.to_dict(),
    }


def _run_seed_bundle(
    df: pd.DataFrame,
    seed: int,
    model_cfg: dict[str, Any],
    transformer: FeatureTransformer,
    domain: str = "upi",
) -> dict[str, Any]:
    """Train base Layer 1, Layer 2, and OOF Strategy F meta-learners on one dataset."""
    train_df = df[df["month"].isin([0, 1, 2, 3])].reset_index(drop=True)
    cal_df = df[df["month"] == 4].reset_index(drop=True)
    thr_df = df[df["month"] == 5].reset_index(drop=True)
    test_df = df[df["month"].isin([6, 7])].reset_index(drop=True)

    X_tr = transformer.transform_dataframe(train_df)
    y_tr = train_df["is_fraud"].to_numpy(dtype=int)
    X_ca = transformer.transform_dataframe(cal_df)
    y_ca = cal_df["is_fraud"].to_numpy(dtype=int)
    X_th = transformer.transform_dataframe(thr_df)
    y_th = thr_df["is_fraud"].to_numpy(dtype=int)
    X_te = transformer.transform_dataframe(test_df)
    y_te = test_df["is_fraud"].to_numpy(dtype=int)

    ctx_tr = extract_context_indicators(train_df, domain=domain)
    ctx_ca = extract_context_indicators(cal_df, domain=domain)
    ctx_th = extract_context_indicators(thr_df, domain=domain)
    ctx_te = extract_context_indicators(test_df, domain=domain)

    # Expanding temporal OOF folds on M0 -> M1 -> M2 -> M3
    m_vals = train_df["month"].to_numpy()
    X_folds = [X_tr[m_vals == m] for m in [0, 1, 2, 3]]
    y_folds = [y_tr[m_vals == m] for m in [0, 1, 2, 3]]
    ctx_folds = [ctx_tr.loc[m_vals == m].reset_index(drop=True) for m in [0, 1, 2, 3]]

    oof_x, oof_i, oof_c, oof_y = _generate_temporal_oof_predictions(X_folds, y_folds, ctx_folds, model_cfg, seed)
    models = _fit_xgb_and_iso(X_tr, y_tr, X_ca, y_ca, X_th, y_th, model_cfg, seed)

    xgb_raw = models["xgb_raw"]
    xgb_cal = models["xgb_cal"]
    iso_info = models["chosen_iso"]

    def _scores(X_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raw_p = xgb_raw.predict_proba(X_mat)[:, 1]
        cal_p = xgb_cal.predict_proba(X_mat)[:, 1]
        iso_s = normalize_anomaly_scores(-iso_info["pipe"].decision_function(X_mat), iso_info["score_low"], iso_info["score_high"])
        return raw_p, cal_p, iso_s

    raw_ca, xgb_ca, iso_ca = _scores(X_ca)
    raw_th, xgb_th, iso_th = _scores(X_th)
    raw_te, xgb_te, iso_te = _scores(X_te)

    stacker_lr = LearnedFusionStacker("logistic_regression", random_state=seed)
    stacker_lr.fit_oof_and_calibrate(oof_x, oof_i, oof_c, oof_y, xgb_ca, iso_ca, ctx_ca, y_ca)

    stacker_gb = LearnedFusionStacker("gbdt", random_state=seed)
    stacker_gb.fit_oof_and_calibrate(oof_x, oof_i, oof_c, oof_y, xgb_ca, iso_ca, ctx_ca, y_ca)

    f_lr_th = stacker_lr.predict_proba(xgb_th, iso_th, ctx_th)
    f_gb_th = stacker_gb.predict_proba(xgb_th, iso_th, ctx_th)
    f_lr_te = stacker_lr.predict_proba(xgb_te, iso_te, ctx_te)
    f_gb_te = stacker_gb.predict_proba(xgb_te, iso_te, ctx_te)

    # Seed-specific validation thresholds (derived strictly on M5 Thr)
    xgb_thr_seed = select_threshold_for_fpr(y_th, xgb_th, target_fpr=0.015)
    iso_thr_seed = float(iso_info["threshold"])

    return {
        "seed": seed,
        "models": models,
        "stacker_lr": stacker_lr,
        "stacker_gb": stacker_gb,
        "xgb_thr_seed": xgb_thr_seed,
        "iso_thr_seed": iso_thr_seed,
        "cal_df": cal_df,
        "thr_df": thr_df,
        "test_df": test_df,
        "y_ca": y_ca,
        "y_thr": y_th,
        "y_te": y_te,
        "raw_ca": raw_ca,
        "xgb_ca": xgb_ca,
        "iso_ca": iso_ca,
        "raw_th": raw_th,
        "xgb_thr": xgb_th,
        "iso_thr": iso_th,
        "ctx_thr": ctx_th,
        "raw_te": raw_te,
        "xgb_te": xgb_te,
        "iso_te": iso_te,
        "ctx_te": ctx_te,
        "f_lr_thr": f_lr_th,
        "f_gbdt_thr": f_gb_th,
        "f_lr_te": f_lr_te,
        "f_gbdt_te": f_gb_te,
    }


def _evaluate_all_strategies_on_bundle(
    bundle: dict[str, Any],
    frozen_cfg: dict[str, Any],
    cost_model: BusinessCostModel,
    amounts_te: np.ndarray | None = None,
    use_seed_val_thresholds: bool = True,
) -> dict[str, Any]:
    """Score Strategies A-F on a bundle's holdout test slice using frozen policy config."""
    y_te = bundle["y_te"]
    xgb_te = bundle["xgb_te"]
    iso_te = bundle["iso_te"]
    ctx_te = bundle["ctx_te"]
    accts_te = bundle["test_df"]["account_id"].astype(str).to_numpy() if "account_id" in bundle["test_df"].columns else np.arange(len(y_te)).astype(str)

    xgb_thr = bundle["xgb_thr_seed"] if use_seed_val_thresholds else frozen_cfg["dev_xgb_threshold_mean"]
    iso_thr = bundle["iso_thr_seed"] if use_seed_val_thresholds else frozen_cfg["dev_iso_threshold_mean"]

    meta_choice = frozen_cfg["F_learned_fusion"]["selected_meta_type"]
    f_te = bundle["f_lr_te"] if meta_choice == "logistic_regression" else bundle["f_gbdt_te"]

    strat_params = {
        "A_xgb_only": {"xgb_threshold": xgb_thr},
        "B_iso_only": {"iso_threshold": iso_thr},
        "C_original_four_quadrant": {"xgb_threshold": xgb_thr, "iso_threshold": iso_thr, "manual_review_ratio": 0.70},
        "D_conservative_additive": {**frozen_cfg["D_conservative_additive"], "xgb_threshold": xgb_thr, "iso_threshold": iso_thr},
        "E_cost_sensitive": frozen_cfg["E_cost_sensitive"],
        "F_learned_fusion": frozen_cfg["F_learned_fusion"],
    }

    results: dict[str, Any] = {}
    dec_a = None
    for strat in ALL_STRATEGIES:
        out = apply_strategy(
            strategy=strat,
            xgb_probs=xgb_te,
            iso_scores=iso_te,
            context_df=ctx_te,
            params=strat_params[strat],
            cost_model=cost_model,
            amounts=amounts_te,
            fusion_probs=f_te if strat == "F_learned_fusion" else None,
        )
        decs = out["decisions"]
        if strat == "A_xgb_only":
            dec_a = decs
        metrics = _evaluate_discrete_policy(y_te, decs, cost_model, amounts=amounts_te, continuous_score=out["continuous_score"])
        if strat != "A_xgb_only" and dec_a is not None:
            metrics["paired_vs_xgb_ci95"] = _paired_cluster_bootstrap(
                accts_te, y_te, decs, dec_a, cost_model, amounts=amounts_te, seed=bundle["seed"]
            )
        metrics["_decisions"] = decs
        metrics["_scores"] = out["continuous_score"]
        results[strat] = metrics
    return results


def _evaluate_fresh_loao_and_challenge(
    final_seeds: list[int],
    fresh_dfs: dict[int, pd.DataFrame],
    fresh_bundles: dict[int, dict[str, Any]],
    frozen_cfg: dict[str, Any],
    cost_model: BusinessCostModel,
    model_cfg: dict[str, Any],
    transformer: FeatureTransformer,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run fresh Leave-One-Archetype-Out (15 runs) and fresh Legitimate Anomaly Challenge (3 seeds)."""
    # 1. Fresh Legitimate Challenge across Seeds 404, 505, 606
    chg_per_seed: list[dict[str, Any]] = []
    for seed in final_seeds:
        chg_df = generate_legitimate_challenge_dataset(events_per_scenario=350, control_events=1500, seed=seed)
        chg_df.to_parquet(get_project_root() / "data" / "synthetic_v2" / f"final_seed_{seed}" / "legit_challenge.parquet", index=False)
        X_c = transformer.transform_dataframe(chg_df)
        ctx_c = extract_context_indicators(chg_df, domain="upi")
        b = fresh_bundles[seed]
        xgb_c = b["models"]["xgb_cal"].predict_proba(X_c)[:, 1]
        iso_i = b["models"]["chosen_iso"]
        iso_c = normalize_anomaly_scores(-iso_i["pipe"].decision_function(X_c), iso_i["score_low"], iso_i["score_high"])
        meta_choice = frozen_cfg["F_learned_fusion"]["selected_meta_type"]
        f_c = (b["stacker_lr"] if meta_choice == "logistic_regression" else b["stacker_gb"]).predict_proba(xgb_c, iso_c, ctx_c)

        strat_params = {
            "A_xgb_only": {"xgb_threshold": b["xgb_thr_seed"]},
            "B_iso_only": {"iso_threshold": b["iso_thr_seed"]},
            "C_original_four_quadrant": {"xgb_threshold": b["xgb_thr_seed"], "iso_threshold": b["iso_thr_seed"], "manual_review_ratio": 0.70},
            "D_conservative_additive": {**frozen_cfg["D_conservative_additive"], "xgb_threshold": b["xgb_thr_seed"], "iso_threshold": b["iso_thr_seed"]},
            "E_cost_sensitive": frozen_cfg["E_cost_sensitive"],
            "F_learned_fusion": frozen_cfg["F_learned_fusion"],
        }

        seed_res: dict[str, Any] = {}
        for strat in ALL_STRATEGIES:
            decs = apply_strategy(strat, xgb_c, iso_c, ctx_c, strat_params[strat], cost_model, fusion_probs=f_c)["decisions"]
            scen_map = {}
            for scen in CHALLENGE_SCENARIOS:
                m = (chg_df["scenario"] == scen).to_numpy()
                if int(m.sum()) == 0:
                    continue
                sd = decs[m]
                scen_map[scen] = {
                    "false_block_rate": round(float((sd == "HARD_BLOCK").mean()), 5),
                    "intervention_rate": round(float((sd != "APPROVE").mean()), 5),
                }
            seed_res[strat] = scen_map
        chg_per_seed.append({"seed": seed, "strategies": seed_res})

    chg_summary: dict[str, Any] = {}
    for scen in CHALLENGE_SCENARIOS:
        chg_summary[scen] = {}
        for strat in ALL_STRATEGIES:
            fbrs = [r["strategies"][strat][scen]["false_block_rate"] for r in chg_per_seed]
            ints = [r["strategies"][strat][scen]["intervention_rate"] for r in chg_per_seed]
            chg_summary[scen][strat] = {
                "false_block_rate_mean": round(float(np.mean(fbrs)), 5),
                "intervention_rate_mean": round(float(np.mean(ints)), 5),
            }

    # 2. Fresh LOAO across Seeds 404, 505, 606 x 5 Archetypes
    loao_records: list[dict[str, Any]] = []
    for seed in final_seeds:
        df = fresh_dfs[seed]
        train_df = df[df["month"].isin([0, 1, 2, 3])].reset_index(drop=True)
        cal_df = df[df["month"] == 4].reset_index(drop=True)
        thr_df = df[df["month"] == 5].reset_index(drop=True)
        test_df = df[df["month"].isin([6, 7])].reset_index(drop=True)

        X_tr_all = transformer.transform_dataframe(train_df)
        X_ca_all = transformer.transform_dataframe(cal_df)
        X_th_all = transformer.transform_dataframe(thr_df)
        X_te_all = transformer.transform_dataframe(test_df)

        ctx_tr_all = extract_context_indicators(train_df, domain="upi")
        ctx_ca_all = extract_context_indicators(cal_df, domain="upi")
        ctx_te_all = extract_context_indicators(test_df, domain="upi")

        for arch in FRAUD_ARCHETYPES:
            m_tr = (train_df["fraud_archetype"] != arch).to_numpy()
            m_ca = (cal_df["fraud_archetype"] != arch).to_numpy()
            m_th = (thr_df["fraud_archetype"] != arch).to_numpy()

            X_tr, y_tr = X_tr_all[m_tr], train_df.loc[m_tr, "is_fraud"].to_numpy(dtype=int)
            X_ca, y_ca = X_ca_all[m_ca], cal_df.loc[m_ca, "is_fraud"].to_numpy(dtype=int)
            X_th, y_th = X_th_all[m_th], thr_df.loc[m_th, "is_fraud"].to_numpy(dtype=int)

            ctx_tr = ctx_tr_all.loc[m_tr].reset_index(drop=True)
            ctx_ca = ctx_ca_all.loc[m_ca].reset_index(drop=True)

            m_vals = train_df.loc[m_tr, "month"].to_numpy()
            X_folds = [X_tr[m_vals == m] for m in [0, 1, 2, 3]]
            y_folds = [y_tr[m_vals == m] for m in [0, 1, 2, 3]]
            ctx_folds = [ctx_tr.loc[m_vals == m].reset_index(drop=True) for m in [0, 1, 2, 3]]
            oof_x, oof_i, oof_c, oof_y = _generate_temporal_oof_predictions(X_folds, y_folds, ctx_folds, model_cfg, seed)

            models = _fit_xgb_and_iso(X_tr, y_tr, X_ca, y_ca, X_th, y_th, model_cfg, seed)
            iso_i = models["chosen_iso"]
            xgb_ca = models["xgb_cal"].predict_proba(X_ca)[:, 1]
            iso_ca = normalize_anomaly_scores(-iso_i["pipe"].decision_function(X_ca), iso_i["score_low"], iso_i["score_high"])
            xgb_th = models["xgb_cal"].predict_proba(X_th)[:, 1]
            xgb_thr_s = select_threshold_for_fpr(y_th, xgb_th, target_fpr=0.015)

            meta_choice = frozen_cfg["F_learned_fusion"]["selected_meta_type"]
            stacker = LearnedFusionStacker(meta_choice, random_state=seed)
            stacker.fit_oof_and_calibrate(oof_x, oof_i, oof_c, oof_y, xgb_ca, iso_ca, ctx_ca, y_ca)

            # Evaluate on unseen slice = excluded archetype + legit holdout
            u_mask = ((test_df["fraud_archetype"] == arch) | (test_df["is_fraud"] == 0)).to_numpy()
            y_u = test_df.loc[u_mask, "is_fraud"].to_numpy(dtype=int)
            X_u = X_te_all[u_mask]
            ctx_u = ctx_te_all.loc[u_mask].reset_index(drop=True)
            xgb_u = models["xgb_cal"].predict_proba(X_u)[:, 1]
            iso_u = normalize_anomaly_scores(-iso_i["pipe"].decision_function(X_u), iso_i["score_low"], iso_i["score_high"])
            f_u = stacker.predict_proba(xgb_u, iso_u, ctx_u)

            strat_params = {
                "A_xgb_only": {"xgb_threshold": xgb_thr_s},
                "B_iso_only": {"iso_threshold": iso_i["threshold"]},
                "C_original_four_quadrant": {"xgb_threshold": xgb_thr_s, "iso_threshold": iso_i["threshold"], "manual_review_ratio": 0.70},
                "D_conservative_additive": {**frozen_cfg["D_conservative_additive"], "xgb_threshold": xgb_thr_s, "iso_threshold": iso_i["threshold"]},
                "E_cost_sensitive": frozen_cfg["E_cost_sensitive"],
                "F_learned_fusion": frozen_cfg["F_learned_fusion"],
            }

            row_rec: dict[str, Any] = {"seed": seed, "excluded_archetype": arch}
            for strat in ALL_STRATEGIES:
                out = apply_strategy(strat, xgb_u, iso_u, ctx_u, strat_params[strat], cost_model, fusion_probs=f_u)
                ev = _evaluate_discrete_policy(y_u, out["decisions"], cost_model, continuous_score=out["continuous_score"])
                row_rec[strat] = {
                    "unseen_intervened_recall": ev["intervened_recall"],
                    "unseen_hard_block_recall": ev["hard_block_recall"],
                    "false_block_rate": ev["false_block_rate"],
                    "total_intervention_rate": ev["total_intervention_rate"],
                    "realized_cost": ev["realized_cost"],
                }
            loao_records.append(row_rec)

    loao_summary: dict[str, Any] = {}
    for arch in FRAUD_ARCHETYPES:
        sub = [r for r in loao_records if r["excluded_archetype"] == arch]
        loao_summary[arch] = {}
        for strat in ALL_STRATEGIES:
            loao_summary[arch][strat] = {
                "unseen_recall_mean": round(float(np.mean([r[strat]["unseen_intervened_recall"] for r in sub])), 4),
                "false_block_rate_mean": round(float(np.mean([r[strat]["false_block_rate"] for r in sub])), 5),
                "intervention_rate_mean": round(float(np.mean([r[strat]["total_intervention_rate"] for r in sub])), 5),
                "realized_cost_mean": round(float(np.mean([r[strat]["realized_cost"] for r in sub])), 1),
            }

    return loao_summary, chg_summary


def _evaluate_external_reused_benchmarks(
    frozen_cfg: dict[str, Any],
    cost_model: BusinessCostModel,
    model_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate Strategies A-F on reused external benchmarks (PaySim P2 & Feedzai BAF Base)."""
    root = get_project_root()
    out: dict[str, Any] = {}

    # 1. PaySim Config P2 (reused benchmark)
    paysim_path = root / "data" / "raw" / "paysim" / "PS_20174392719_1491204439457_log.csv"
    if paysim_path.exists():
        dtypes = {
            "step": "int32", "type": "category", "amount": "float32", "nameOrig": "string",
            "oldbalanceOrg": "float32", "newbalanceOrig": "float32", "nameDest": "string",
            "oldbalanceDest": "float32", "newbalanceDest": "float32", "isFraud": "int8", "isFlaggedFraud": "int8",
        }
        ps_df = pd.read_csv(paysim_path, dtype=dtypes).sort_values("step", kind="mergesort").reset_index(drop=True)
        _, _, X_p2, p2_names = build_paysim_feature_matrices(ps_df)
        p2_df = pd.DataFrame(X_p2, columns=p2_names)
        y = ps_df["isFraud"].to_numpy(dtype=int)
        steps = ps_df["step"].to_numpy(dtype=np.int32)
        amts = ps_df["amount"].to_numpy(dtype=float)

        m_tr = steps <= 350
        m_ca = (steps > 350) & (steps <= 400)
        m_th = (steps > 400) & (steps <= 450)
        m_te = steps > 450

        ctx_all = extract_context_indicators(p2_df, domain="paysim")
        # Expanding OOF folds within step <= 350: <=150 -> 151..250 -> 251..350
        f_masks = [steps <= 150, (steps > 150) & (steps <= 250), (steps > 250) & (steps <= 350)]
        oof_x, oof_i, oof_c, oof_y = _generate_temporal_oof_predictions(
            [X_p2[m] for m in f_masks], [y[m] for m in f_masks], [ctx_all.loc[m].reset_index(drop=True) for m in f_masks],
            model_cfg, seed=42, iso_train_cap=500_000,
        )
        models = _fit_xgb_and_iso(X_p2[m_tr], y[m_tr], X_p2[m_ca], y[m_ca], X_p2[m_th], y[m_th], model_cfg, seed=42, iso_train_cap=500_000)
        iso_i = models["chosen_iso"]

        xgb_ca = models["xgb_cal"].predict_proba(X_p2[m_ca])[:, 1]
        iso_ca = normalize_anomaly_scores(-iso_i["pipe"].decision_function(X_p2[m_ca]), iso_i["score_low"], iso_i["score_high"])
        xgb_th = models["xgb_cal"].predict_proba(X_p2[m_th])[:, 1]
        xgb_te = models["xgb_cal"].predict_proba(X_p2[m_te])[:, 1]
        iso_te = normalize_anomaly_scores(-iso_i["pipe"].decision_function(X_p2[m_te]), iso_i["score_low"], iso_i["score_high"])

        meta_type = frozen_cfg["F_learned_fusion"]["selected_meta_type"]
        stacker = LearnedFusionStacker(meta_type, random_state=42)
        stacker.fit_oof_and_calibrate(oof_x, oof_i, oof_c, oof_y, xgb_ca, iso_ca, ctx_all.loc[m_ca].reset_index(drop=True), y[m_ca])
        f_te = stacker.predict_proba(xgb_te, iso_te, ctx_all.loc[m_te].reset_index(drop=True))

        xgb_thr_ps = select_threshold_for_fpr(y[m_th], xgb_th, target_fpr=0.015)
        iso_thr_ps = float(iso_i["threshold"])

        ps_bundle = {
            "seed": 42,
            "xgb_thr_seed": xgb_thr_ps,
            "iso_thr_seed": iso_thr_ps,
            "test_df": ps_df.loc[m_te, ["nameOrig"]].rename(columns={"nameOrig": "account_id"}).reset_index(drop=True),
            "y_te": y[m_te],
            "xgb_te": xgb_te,
            "iso_te": iso_te,
            "ctx_te": ctx_all.loc[m_te].reset_index(drop=True),
            "f_lr_te": f_te,
            "f_gbdt_te": f_te,
        }
        ps_fixed = _evaluate_all_strategies_on_bundle(ps_bundle, frozen_cfg, cost_model, use_seed_val_thresholds=True)
        # Also evaluate PaySim with amount-proportional exposure (in raw PaySim simulation units)
        ps_amt_cm = BusinessCostModel(
            fraud_loss_mode="amount_proportional", amount_loss_fraction=0.005, min_amount_loss=100.0, max_amount_loss=2500.0,
            step_up_effectiveness=cost_model.step_up_effectiveness, manual_review_effectiveness=cost_model.manual_review_effectiveness,
        )
        ps_amt = _evaluate_all_strategies_on_bundle(ps_bundle, frozen_cfg, ps_amt_cm, amounts_te=amts[m_te], use_seed_val_thresholds=True)
        out["paysim_p2_reused"] = {
            "benchmark_note": "Previously inspected external benchmark (not fresh validation); amounts in PaySim simulation units.",
            "calibration_test": calibration_metrics(y[m_te], xgb_te),
            "calibration_learned_fusion_test": calibration_metrics(y[m_te], f_te),
            "fixed_cost_strategies": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in ps_fixed.items()},
            "amount_scaled_cost_strategies": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in ps_amt.items()},
            "_raw_bundle": ps_bundle,
        }

    # 2. Feedzai BAF Base (reused benchmark; fixed cost only—no invented monetary exposure)
    baf_path = root / "data" / "raw" / "baf" / "Base.csv"
    if baf_path.exists():
        baf_df = pd.read_csv(baf_path).sort_values("month", kind="mergesort").reset_index(drop=True)
        tr_df = baf_df[baf_df["month"].isin([0, 1, 2, 3])].reset_index(drop=True)
        ca_df = baf_df[baf_df["month"] == 4].reset_index(drop=True)
        th_df = baf_df[baf_df["month"] == 5].reset_index(drop=True)
        te_df = baf_df[baf_df["month"].isin([6, 7])].reset_index(drop=True)

        X_tr, X_ca, X_th, X_te, feat_names, _ = prepare_baf_features(tr_df, ca_df, th_df, te_df)
        y_tr = tr_df["fraud_bool"].to_numpy(dtype=int)
        y_ca = ca_df["fraud_bool"].to_numpy(dtype=int)
        y_th = th_df["fraud_bool"].to_numpy(dtype=int)
        y_te = te_df["fraud_bool"].to_numpy(dtype=int)

        ctx_tr = extract_context_indicators(pd.DataFrame(X_tr, columns=feat_names), domain="baf")
        ctx_ca = extract_context_indicators(pd.DataFrame(X_ca, columns=feat_names), domain="baf")
        ctx_te = extract_context_indicators(pd.DataFrame(X_te, columns=feat_names), domain="baf")

        m_vals = tr_df["month"].to_numpy()
        oof_x, oof_i, oof_c, oof_y = _generate_temporal_oof_predictions(
            [X_tr[m_vals == m] for m in [0, 1, 2, 3]],
            [y_tr[m_vals == m] for m in [0, 1, 2, 3]],
            [ctx_tr.loc[m_vals == m].reset_index(drop=True) for m in [0, 1, 2, 3]],
            model_cfg, seed=42, iso_train_cap=300_000,
        )
        models = _fit_xgb_and_iso(X_tr, y_tr, X_ca, y_ca, X_th, y_th, model_cfg, seed=42, iso_train_cap=300_000)
        iso_i = models["chosen_iso"]
        xgb_ca = models["xgb_cal"].predict_proba(X_ca)[:, 1]
        iso_ca = normalize_anomaly_scores(-iso_i["pipe"].decision_function(X_ca), iso_i["score_low"], iso_i["score_high"])
        xgb_th = models["xgb_cal"].predict_proba(X_th)[:, 1]
        xgb_te = models["xgb_cal"].predict_proba(X_te)[:, 1]
        iso_te = normalize_anomaly_scores(-iso_i["pipe"].decision_function(X_te), iso_i["score_low"], iso_i["score_high"])

        meta_type = frozen_cfg["F_learned_fusion"]["selected_meta_type"]
        stacker = LearnedFusionStacker(meta_type, random_state=42)
        stacker.fit_oof_and_calibrate(oof_x, oof_i, oof_c, oof_y, xgb_ca, iso_ca, ctx_ca, y_ca)
        f_te = stacker.predict_proba(xgb_te, iso_te, ctx_te)

        xgb_thr_baf = select_threshold_for_fpr(y_th, xgb_th, target_fpr=0.015)
        baf_bundle = {
            "seed": 42,
            "xgb_thr_seed": xgb_thr_baf,
            "iso_thr_seed": float(iso_i["threshold"]),
            "test_df": pd.DataFrame({"account_id": np.arange(len(y_te)).astype(str)}),
            "y_te": y_te,
            "xgb_te": xgb_te,
            "iso_te": iso_te,
            "ctx_te": ctx_te,
            "f_lr_te": f_te,
            "f_gbdt_te": f_te,
        }
        baf_res = _evaluate_all_strategies_on_bundle(baf_bundle, frozen_cfg, cost_model, use_seed_val_thresholds=True)
        out["baf_base_reused"] = {
            "benchmark_note": "Previously inspected external benchmark (account-opening application domain; fixed cost units only).",
            "calibration_test": calibration_metrics(y_te, xgb_te),
            "calibration_learned_fusion_test": calibration_metrics(y_te, f_te),
            "strategies": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in baf_res.items()},
            "_raw_bundle": baf_bundle,
        }
    return out


def _run_sensitivity_and_pareto(
    bundle_404: dict[str, Any],
    frozen_cfg: dict[str, Any],
    base_cm: BusinessCostModel,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sweep effectiveness, cost parameters, false-block budgets, and Pareto operating points."""
    y = bundle_404["y_te"]
    xp = bundle_404["xgb_te"]
    isc = bundle_404["iso_te"]
    ctx = bundle_404["ctx_te"]
    meta_choice = frozen_cfg["F_learned_fusion"]["selected_meta_type"]
    fp = bundle_404["f_lr_te"] if meta_choice == "logistic_regression" else bundle_404["f_gbdt_te"]
    amts = bundle_404["test_df"]["amount"].to_numpy(dtype=float)

    # 1. Step-Up & Manual-Review Effectiveness Sweep
    step_effs = [0.25, 0.50, 0.75, 0.90, 1.00]
    rev_effs = [0.50, 0.75, 0.90, 1.00]
    eff_grid = []
    for se in step_effs:
        for re in rev_effs:
            cm = BusinessCostModel(step_up_effectiveness=se, manual_review_effectiveness=re)
            row = {"step_up_eff": se, "manual_review_eff": re}
            for strat in ["A_xgb_only", "C_original_four_quadrant", "D_conservative_additive", "E_cost_sensitive", "F_learned_fusion"]:
                params = {
                    "A_xgb_only": {"xgb_threshold": bundle_404["xgb_thr_seed"]},
                    "C_original_four_quadrant": {"xgb_threshold": bundle_404["xgb_thr_seed"], "iso_threshold": bundle_404["iso_thr_seed"], "manual_review_ratio": 0.70},
                    "D_conservative_additive": {**frozen_cfg["D_conservative_additive"], "xgb_threshold": bundle_404["xgb_thr_seed"], "iso_threshold": bundle_404["iso_thr_seed"]},
                    "E_cost_sensitive": frozen_cfg["E_cost_sensitive"],
                    "F_learned_fusion": frozen_cfg["F_learned_fusion"],
                }[strat]
                decs = apply_strategy(strat, xp, isc, ctx, params, cm, fusion_probs=fp)["decisions"]
                row[strat] = cm.realized_cost(y, decs)
            eff_grid.append(row)

    # 2. Cost Parameter & Amount-Proportional Sensitivity
    param_scenarios = [
        ("Baseline Fixed (Loss=500, Block=120, Step=5, Aband=3%)", BusinessCostModel()),
        ("High Fraud Loss (Loss=1000, Block=120)", BusinessCostModel(fixed_fraud_loss=1000.0)),
        ("Low Fraud Loss (Loss=250, Block=120)", BusinessCostModel(fixed_fraud_loss=250.0)),
        ("High False-Block Penalty (Loss=500, Block=240)", BusinessCostModel(false_block_cost=240.0)),
        ("High Friction / Abandonment (Step=12, Aband=8%)", BusinessCostModel(step_up_auth_cost=12.0, step_up_abandonment_rate=0.08)),
        ("Amount-Proportional Exposure (25% of amt, [100, 2500])", BusinessCostModel(fraud_loss_mode="amount_proportional", amount_loss_fraction=0.25)),
    ]
    param_sensitivity = []
    for label, cm in param_scenarios:
        r = {"scenario": label}
        for strat in ["A_xgb_only", "C_original_four_quadrant", "D_conservative_additive", "E_cost_sensitive", "F_learned_fusion"]:
            params = {
                "A_xgb_only": {"xgb_threshold": bundle_404["xgb_thr_seed"]},
                "C_original_four_quadrant": {"xgb_threshold": bundle_404["xgb_thr_seed"], "iso_threshold": bundle_404["iso_thr_seed"], "manual_review_ratio": 0.70},
                "D_conservative_additive": {**frozen_cfg["D_conservative_additive"], "xgb_threshold": bundle_404["xgb_thr_seed"], "iso_threshold": bundle_404["iso_thr_seed"]},
                "E_cost_sensitive": frozen_cfg["E_cost_sensitive"],
                "F_learned_fusion": frozen_cfg["F_learned_fusion"],
            }[strat]
            use_amts = amts if cm.fraud_loss_mode == "amount_proportional" else None
            decs = apply_strategy(strat, xp, isc, ctx, params, cm, amounts=use_amts, fusion_probs=fp)["decisions"]
            r[strat] = cm.realized_cost(y, decs, amounts=use_amts)
        param_sensitivity.append(r)

    # 3. Matched False-Block Budgets (0.1%, 0.5%, 1.0%, 2.0%) using thr split M5 calibration
    fbr_budgets = [0.001, 0.005, 0.010, 0.020]
    pareto_rows = []
    y_thr = bundle_404["y_thr"]
    xgb_th = bundle_404["xgb_thr"]
    f_th = bundle_404["f_lr_thr"] if meta_choice == "logistic_regression" else bundle_404["f_gbdt_thr"]
    iso_th = bundle_404["iso_thr"]

    for b in fbr_budgets:
        thr_a = select_threshold_for_fpr(y_thr, xgb_th, target_fpr=b)
        thr_b = float(np.quantile(iso_th[y_thr == 0], 1.0 - b))
        thr_f = select_threshold_for_fpr(y_thr, f_th, target_fpr=b)

        for label, probs_te, t_val in [
            ("A_xgb_only", xp, thr_a),
            ("B_iso_only", isc, thr_b),
            ("F_learned_block", fp, thr_f),
        ]:
            decs = np.where(probs_te >= t_val, "HARD_BLOCK", "APPROVE")
            ev = _evaluate_discrete_policy(y, decs, base_cm)
            pareto_rows.append(
                {
                    "budget_fbr": b,
                    "policy": label,
                    "observed_fbr": ev["false_block_rate"],
                    "intervention_rate": ev["total_intervention_rate"],
                    "recall": ev["intervened_recall"],
                    "precision": ev["hard_block_precision"],
                    "cost": ev["realized_cost"],
                }
            )
        # Also evaluate E_cost_sensitive with matched block cap & D_conservative with matched xgb block thr
        d_cap = {**frozen_cfg["D_conservative_additive"], "xgb_threshold": thr_a, "iso_threshold": bundle_404["iso_thr_seed"]}
        decs_d = apply_strategy("D_conservative_additive", xp, isc, ctx, d_cap, base_cm)["decisions"]
        ev_d = _evaluate_discrete_policy(y, decs_d, base_cm)
        pareto_rows.append(
            {
                "budget_fbr": b,
                "policy": "D_conservative_additive",
                "observed_fbr": ev_d["false_block_rate"],
                "intervention_rate": ev_d["total_intervention_rate"],
                "recall": ev_d["intervened_recall"],
                "precision": ev_d["intervened_precision"],
                "cost": ev_d["realized_cost"],
            }
        )

    # 4. Review Capacity Budget Sweep for E_cost_sensitive (0.2%, 0.5%, 1.0%, 2.0%)
    rev_cap_rows = []
    for cap in [0.002, 0.005, 0.010, 0.020]:
        e_cap = {**frozen_cfg["E_cost_sensitive"], "max_manual_review_rate": cap}
        decs_e = apply_strategy("E_cost_sensitive", xp, isc, ctx, e_cap, base_cm)["decisions"]
        ev_e = _evaluate_discrete_policy(y, decs_e, base_cm)
        rev_cap_rows.append(
            {
                "max_review_cap": cap,
                "observed_review_rate": ev_e["manual_review_rate"],
                "intervened_recall": ev_e["intervened_recall"],
                "false_block_rate": ev_e["false_block_rate"],
                "cost": ev_e["realized_cost"],
            }
        )

    return {"effectiveness_grid": eff_grid, "parameter_sensitivity": param_sensitivity}, {
        "fbr_budget_pareto": pareto_rows,
        "review_capacity_sweep": rev_cap_rows,
    }


def _generate_all_plots(
    bundle_404: dict[str, Any],
    final_eval_404: dict[str, Any],
    sensitivity: dict[str, Any],
    pareto: dict[str, Any],
    fresh_loao: dict[str, Any],
    fresh_chg: dict[str, Any],
    ext_res: dict[str, Any],
    frozen_cfg: dict[str, Any],
    base_cm: BusinessCostModel,
    out_dir: Path,
) -> dict[str, str]:
    paths: dict[str, str] = {}
    y = bundle_404["y_te"]
    meta_choice = frozen_cfg["F_learned_fusion"]["selected_meta_type"]
    f_te = bundle_404["f_lr_te"] if meta_choice == "logistic_regression" else bundle_404["f_gbdt_te"]

    # 1. Calibration Reliability Diagrams
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
    for lbl, probs, col in [
        ("XGBoost Raw (Uncalibrated)", bundle_404["raw_te"], "#94a3b8"),
        ("XGBoost Calibrated (Sigmoid)", bundle_404["xgb_te"], "#2563eb"),
        ("Strategy F (Learned Fusion)", f_te, "#16a34a"),
    ]:
        frac_pos, mean_pred = calibration_curve(y, np.clip(probs, 0, 1), n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, "o-", linewidth=2.0, label=lbl, color=col)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraud Fraction")
    ax.set_title("Reliability Diagram (Fresh Final Holdout Seed 404)")
    ax.grid(alpha=0.25)
    ax.legend()
    p_cal = out_dir / "calibration_curves.png"
    fig.tight_layout()
    fig.savefig(p_cal, dpi=150)
    plt.close(fig)
    paths["calibration_curves"] = str(p_cal)

    # 2. PR & ROC Curves (Fresh Seed 404, PaySim P2, BAF)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    for lbl, probs, col in [
        ("Layer 1: XGBoost (Fresh 404)", bundle_404["xgb_te"], "#2563eb"),
        ("Layer 2: Isolation Forest (Fresh 404)", bundle_404["iso_te"], "#f59e0b"),
        ("Strategy F: Learned Fusion (Fresh 404)", f_te, "#16a34a"),
    ]:
        pr, rec, _ = precision_recall_curve(y, probs)
        ap = average_precision_score(y, probs)
        axes[0].plot(rec, pr, linewidth=2.0, label=f"{lbl} (AP={ap:.3f})", color=col)
        fpr, tpr, _ = roc_curve(y, probs)
        ra = roc_auc_score(y, probs)
        axes[1].plot(fpr, tpr, linewidth=2.0, label=f"{lbl} (AUC={ra:.3f})", color=col)
    axes[0].set_title("Precision-Recall Curve (Fresh Seed 404)")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].set_title("ROC Curve (Fresh Seed 404)")
    axes[1].set_xlabel("FPR")
    axes[1].set_ylabel("TPR")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    p_pr = out_dir / "pr_roc_curves.png"
    fig.tight_layout()
    fig.savefig(p_pr, dpi=150)
    plt.close(fig)
    paths["pr_roc_curves"] = str(p_pr)

    # 3. Cost vs Threshold Plot
    thrs = np.linspace(0.05, 0.90, 35)
    costs_xgb = [base_cm.realized_cost(y, np.where(bundle_404["xgb_te"] >= t, "HARD_BLOCK", "APPROVE")) for t in thrs]
    costs_f = [base_cm.realized_cost(y, np.where(f_te >= t, "HARD_BLOCK", "APPROVE")) for t in thrs]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(thrs, costs_xgb, linewidth=2.0, label="Strategy A (XGBoost Hard-Block Threshold)", color="#2563eb")
    ax.plot(thrs, costs_f, linewidth=2.0, label="Strategy F (Learned Fusion Threshold)", color="#16a34a")
    ax.axvline(bundle_404["xgb_thr_seed"], color="#2563eb", linestyle="--", alpha=0.6, label=f"Val-tuned XGB thr ({bundle_404['xgb_thr_seed']:.2f})")
    ax.set_xlabel("Hard-Block Probability Threshold")
    ax.set_ylabel("Realized Business Cost")
    ax.set_title("Business Cost vs. Decision Threshold (Fresh Seed 404)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    p_ct = out_dir / "cost_vs_threshold.png"
    fig.tight_layout()
    fig.savefig(p_ct, dpi=150)
    plt.close(fig)
    paths["cost_vs_threshold"] = str(p_ct)

    # 4. Cost vs Step-Up Effectiveness (at Manual Review Eff = 0.90)
    sub_eff = [r for r in sensitivity["effectiveness_grid"] if abs(r["manual_review_eff"] - 0.90) < 1e-6]
    se_vals = [r["step_up_eff"] * 100 for r in sub_eff]
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for strat, col, lbl in [
        ("A_xgb_only", "#2563eb", "A: XGBoost Only"),
        ("C_original_four_quadrant", "#94a3b8", "C: Original 4-Quadrant"),
        ("D_conservative_additive", "#f59e0b", "D: Conservative Additive"),
        ("E_cost_sensitive", "#dc2626", "E: Cost-Sensitive"),
        ("F_learned_fusion", "#16a34a", "F: Learned Fusion"),
    ]:
        ax.plot(se_vals, [r[strat] for r in sub_eff], "o-", linewidth=2.0, label=lbl, color=col)
    ax.set_xlabel("STEP_UP_AUTH Effectiveness (%) (Manual Review Eff = 90%)")
    ax.set_ylabel("Realized Business Cost")
    ax.set_title("Cost Sensitivity vs. Authentication Effectiveness (Fresh Seed 404)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    p_ce = out_dir / "cost_vs_effectiveness.png"
    fig.tight_layout()
    fig.savefig(p_ce, dpi=150)
    plt.close(fig)
    paths["cost_vs_effectiveness"] = str(p_ce)

    # 5. Pareto Frontier: Recall vs Total Legitimate Intervention Rate
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    for strat, col, marker in [
        ("A_xgb_only", "#2563eb", "o"),
        ("B_iso_only", "#a855f7", "s"),
        ("C_original_four_quadrant", "#64748b", "X"),
        ("D_conservative_additive", "#f59e0b", "^"),
        ("E_cost_sensitive", "#dc2626", "D"),
        ("F_learned_fusion", "#16a34a", "*"),
    ]:
        ev = final_eval_404[strat]
        ax.scatter(ev["total_intervention_rate"] * 100, ev["intervened_recall"] * 100, s=130, color=col, marker=marker, label=strat)
    # Also overlay matched FBR curve for Strategy A
    a_pareto = [r for r in pareto["fbr_budget_pareto"] if r["policy"] == "A_xgb_only"]
    ax.plot([r["intervention_rate"] * 100 for r in a_pareto], [r["recall"] * 100 for r in a_pareto], "--", color="#2563eb", alpha=0.5, label="A FBR Sweep (0.1%-2.0%)")
    ax.set_xlabel("Total Legitimate Intervention Rate (%)")
    ax.set_ylabel("Fraud Intervention Recall (%)")
    ax.set_title("Operational Pareto Trade-off: Recall vs. Customer Friction (Fresh Seed 404)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    p_par = out_dir / "pareto_frontier.png"
    fig.tight_layout()
    fig.savefig(p_par, dpi=150)
    plt.close(fig)
    paths["pareto_frontier"] = str(p_par)

    # 6. Fresh LOAO Unseen Fraud Recall Comparison across A, C, D, E, F
    archs = list(FRAUD_ARCHETYPES)
    x = np.arange(len(archs))
    w = 0.16
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    for idx, (strat, col) in enumerate([
        ("A_xgb_only", "#2563eb"),
        ("C_original_four_quadrant", "#64748b"),
        ("D_conservative_additive", "#f59e0b"),
        ("E_cost_sensitive", "#dc2626"),
        ("F_learned_fusion", "#16a34a"),
    ]):
        vals = [fresh_loao[a][strat]["unseen_recall_mean"] for a in archs]
        ax.bar(x + (idx - 2) * w, vals, width=w, label=strat, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("_", "\n") for a in archs], fontsize=9)
    ax.set_ylabel("Unseen Fraud Recall (Mean across Fresh Seeds 404, 505, 606)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Fresh Leave-One-Archetype-Out Unseen Fraud Recall by Strategy")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    p_loao = out_dir / "fresh_loao_comparison.png"
    fig.tight_layout()
    fig.savefig(p_loao, dpi=150)
    plt.close(fig)
    paths["fresh_loao_comparison"] = str(p_loao)

    # 7. Fresh Legitimate Anomaly Challenge Intervention Rates
    key_scens = [
        "ordinary_control",
        "expensive_electronics",
        "wedding_spending",
        "festival_shopping",
        "international_or_interstate_travel",
        "new_mobile_device",
        "cold_start_new_customer",
        "large_legitimate_transfer",
        "short_period_burst",
    ]
    y_pos = np.arange(len(key_scens))
    h = 0.16
    fig, ax = plt.subplots(figsize=(11.0, 6.5))
    for idx, (strat, col) in enumerate([
        ("A_xgb_only", "#2563eb"),
        ("C_original_four_quadrant", "#64748b"),
        ("D_conservative_additive", "#f59e0b"),
        ("E_cost_sensitive", "#dc2626"),
        ("F_learned_fusion", "#16a34a"),
    ]):
        vals = [fresh_chg[s][strat]["intervention_rate_mean"] for s in key_scens]
        ax.barh(y_pos + (idx - 2) * h, vals, height=h, label=strat, color=col)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([s.replace("_", " ") for s in key_scens], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Legitimate Total Intervention Rate (Mean across Fresh Seeds 404, 505, 606)")
    ax.set_title("Fresh Legitimate Anomaly Stress Test: Intervention Friction by Strategy")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    p_chg = out_dir / "fresh_challenge_friction.png"
    fig.tight_layout()
    fig.savefig(p_chg, dpi=150)
    plt.close(fig)
    paths["fresh_challenge_friction"] = str(p_chg)

    return paths


def run_phase7d_experiments() -> dict[str, Any]:
    root = get_project_root()
    model_cfg = load_model_config()
    transformer = FeatureTransformer()
    base_cm = BusinessCostModel()

    data_v2_dir = root / "data" / "synthetic_v2"
    art_7d_dir = root / "artifacts" / "experiments" / "phase7d"
    rep_7d_dir = root / "reports" / "phase7d"
    art_7d_dir.mkdir(parents=True, exist_ok=True)
    rep_7d_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # STEP 1: Development Tuning on Dev Seeds [101, 202, 303]
    # ------------------------------------------------------------------
    print("=== Step 1: Development Fitting & Policy Tuning (Seeds 101, 202, 303) ===")
    dev_bundles: dict[int, dict[str, Any]] = {}
    for seed in DEV_SEEDS:
        df = pd.read_parquet(data_v2_dir / f"seed_{seed}" / "transactions_v2.parquet")
        dev_bundles[seed] = _run_seed_bundle(df, seed, model_cfg, transformer, domain="upi")

    frozen_cfg = _tune_dev_policy_params(list(dev_bundles.values()), base_cm)
    frozen_path = art_7d_dir / "frozen_policy_config.json"
    with frozen_path.open("w", encoding="utf-8") as fh:
        json.dump(frozen_cfg, fh, indent=2)
    print(f"Frozen Policy Config saved to {frozen_path}")
    print("Selected Strategy F meta-model:", frozen_cfg["F_learned_fusion"]["selected_meta_type"])

    dev_eval: dict[str, Any] = {}
    for seed, b in dev_bundles.items():
        ev = _evaluate_all_strategies_on_bundle(b, frozen_cfg, base_cm, use_seed_val_thresholds=True)
        dev_eval[str(seed)] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in ev.items()}

    # ------------------------------------------------------------------
    # STEP 2: Fresh Untouched Final Evaluation (Seeds 404, 505, 606)
    # ------------------------------------------------------------------
    print("\n=== Step 2: Generating Fresh Final Datasets (Seeds 404, 505, 606) ===")
    fresh_dfs: dict[int, pd.DataFrame] = {}
    fresh_bundles: dict[int, dict[str, Any]] = {}
    fresh_dataset_stats: dict[str, Any] = {}
    fresh_eval: dict[str, Any] = {}
    fresh_calibration: dict[str, Any] = {}

    for seed in FINAL_SEEDS:
        df = generate_causal_v2_dataset(
            n_months=8, base_events_per_month=9000, n_accounts=2400, fraud_incidents_per_month=125, seed=seed
        )
        f_dir = data_v2_dir / f"final_seed_{seed}"
        f_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(f_dir / "transactions_v2.parquet", index=False)
        fresh_dfs[seed] = df
        fresh_dataset_stats[str(seed)] = {
            "total_rows": len(df),
            "unique_accounts": int(df["account_id"].nunique()),
            "total_fraud": int((df["is_fraud"] == 1).sum()),
            "fraud_rate": round(float(df["is_fraud"].mean()), 5),
            "test_rows_m6_7": int(df["month"].isin([6, 7]).sum()),
            "test_fraud_m6_7": int(df.loc[df["month"].isin([6, 7]), "is_fraud"].sum()),
        }

        b = _run_seed_bundle(df, seed, model_cfg, transformer, domain="upi")
        fresh_bundles[seed] = b
        ev = _evaluate_all_strategies_on_bundle(b, frozen_cfg, base_cm, use_seed_val_thresholds=True)
        fresh_eval[str(seed)] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in ev.items()}

        # Calibration metrics across temporal partitions (M4, M5, M6, M7)
        te_months = b["test_df"]["month"].to_numpy()
        meta_choice = frozen_cfg["F_learned_fusion"]["selected_meta_type"]
        f_te = b["f_lr_te"] if meta_choice == "logistic_regression" else b["f_gbdt_te"]
        f_th = b["f_lr_thr"] if meta_choice == "logistic_regression" else b["f_gbdt_thr"]
        fresh_calibration[str(seed)] = {
            "xgb_raw_test": calibration_metrics(b["y_te"], b["raw_te"]),
            "xgb_cal_m5_thr": calibration_metrics(b["y_thr"], b["xgb_thr"]),
            "xgb_cal_m6": calibration_metrics(b["y_te"][te_months == 6], b["xgb_te"][te_months == 6]),
            "xgb_cal_m7": calibration_metrics(b["y_te"][te_months == 7], b["xgb_te"][te_months == 7]),
            "xgb_cal_test_all": calibration_metrics(b["y_te"], b["xgb_te"]),
            "learned_fusion_m5_thr": calibration_metrics(b["y_thr"], f_th),
            "learned_fusion_test_all": calibration_metrics(b["y_te"], f_te),
        }

        if seed == 404:
            # Save candidate versioned v2 model bundle separately in artifacts/experiments/phase7d/
            joblib.dump(b["models"]["xgb_raw"], art_7d_dir / "xgb_raw_v2_seed404.joblib")
            joblib.dump(b["models"]["xgb_cal"], art_7d_dir / "xgb_cal_v2_seed404.joblib")
            joblib.dump(b["models"]["chosen_iso"]["pipe"], art_7d_dir / "anomaly_v2_seed404.joblib")
            joblib.dump(b["stacker_lr"] if meta_choice == "logistic_regression" else b["stacker_gb"], art_7d_dir / "learned_fusion_v2_seed404.joblib")

    # Aggregate Fresh Full-Dataset Strategy Comparison
    fresh_summary: dict[str, Any] = {}
    for strat in ALL_STRATEGIES:
        fresh_summary[strat] = {
            "hard_block_recall_mean": round(float(np.mean([fresh_eval[str(s)][strat]["hard_block_recall"] for s in FINAL_SEEDS])), 4),
            "intervened_recall_mean": round(float(np.mean([fresh_eval[str(s)][strat]["intervened_recall"] for s in FINAL_SEEDS])), 4),
            "intervened_recall_std": round(float(np.std([fresh_eval[str(s)][strat]["intervened_recall"] for s in FINAL_SEEDS])), 4),
            "false_block_rate_mean": round(float(np.mean([fresh_eval[str(s)][strat]["false_block_rate"] for s in FINAL_SEEDS])), 5),
            "total_intervention_rate_mean": round(float(np.mean([fresh_eval[str(s)][strat]["total_intervention_rate"] for s in FINAL_SEEDS])), 5),
            "manual_review_rate_mean": round(float(np.mean([fresh_eval[str(s)][strat]["manual_review_rate"] for s in FINAL_SEEDS])), 5),
            "realized_cost_mean": round(float(np.mean([fresh_eval[str(s)][strat]["realized_cost"] for s in FINAL_SEEDS])), 1),
            "realized_cost_std": round(float(np.std([fresh_eval[str(s)][strat]["realized_cost"] for s in FINAL_SEEDS])), 1),
        }

    # ------------------------------------------------------------------
    # STEP 3: Fresh LOAO + Fresh Legitimate Anomaly Challenge
    # ------------------------------------------------------------------
    print("\n=== Step 3: Running Fresh LOAO (15 runs) & Legitimate Challenge (Seeds 404, 505, 606) ===")
    fresh_loao, fresh_chg = _evaluate_fresh_loao_and_challenge(
        FINAL_SEEDS, fresh_dfs, fresh_bundles, frozen_cfg, base_cm, model_cfg, transformer
    )

    # ------------------------------------------------------------------
    # STEP 4: Sensitivity & Operational Pareto Analysis (Fresh Seed 404)
    # ------------------------------------------------------------------
    print("\n=== Step 4: Sensitivity Analysis & Operational Pareto Frontiers ===")
    sensitivity, pareto = _run_sensitivity_and_pareto(fresh_bundles[404], frozen_cfg, base_cm)

    # ------------------------------------------------------------------
    # STEP 5: Reused External Benchmarks (PaySim P2 & Feedzai BAF Base)
    # ------------------------------------------------------------------
    print("\n=== Step 5: Evaluating Reused External Benchmarks (PaySim P2 & BAF Base) ===")
    ext_res = _evaluate_external_reused_benchmarks(frozen_cfg, base_cm, model_cfg)

    # ------------------------------------------------------------------
    # STEP 6: Plots & Final JSON Export
    # ------------------------------------------------------------------
    ev_404_raw = _evaluate_all_strategies_on_bundle(fresh_bundles[404], frozen_cfg, base_cm, use_seed_val_thresholds=True)
    plot_paths = _generate_all_plots(
        fresh_bundles[404], ev_404_raw, sensitivity, pareto, fresh_loao, fresh_chg, ext_res, frozen_cfg, base_cm, rep_7d_dir
    )

    clean_ext = {}
    for k, v in ext_res.items():
        clean_ext[k] = {kk: vv for kk, vv in v.items() if kk != "_raw_bundle"}

    final_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dev_seeds": DEV_SEEDS,
        "final_seeds": FINAL_SEEDS,
        "frozen_policy_config": frozen_cfg,
        "fresh_dataset_stats": fresh_dataset_stats,
        "dev_evaluation": dev_eval,
        "fresh_final_evaluation": fresh_eval,
        "fresh_final_summary": fresh_summary,
        "fresh_calibration": fresh_calibration,
        "fresh_loao_summary": fresh_loao,
        "fresh_challenge_summary": fresh_chg,
        "sensitivity_analysis": sensitivity,
        "pareto_and_capacity": pareto,
        "external_reused_benchmarks": clean_ext,
        "plot_paths": plot_paths,
    }
    out_json = rep_7d_dir / "phase7d_results.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(final_report, fh, indent=2)
    print(f"\nSaved Phase 7D full results to {out_json}")
    return final_report


if __name__ == "__main__":
    rep = run_phase7d_experiments()
    print("\n=== Fresh Final Summary (Seeds 404, 505, 606 Mean) ===")
    for strat, s in rep["fresh_final_summary"].items():
        print(
            f"  {strat:26s}: BlkRec={s['hard_block_recall_mean']:.4f} | IntRec={s['intervened_recall_mean']:.4f}±{s['intervened_recall_std']:.4f} | "
            f"FBR={s['false_block_rate_mean']:.5f} | TotInt={s['total_intervention_rate_mean']:.5f} | "
            f"RevRate={s['manual_review_rate_mean']:.5f} | Cost={s['realized_cost_mean']:.1f}±{s['realized_cost_std']:.1f}"
        )
    print("\n=== Reused PaySim P2 (Fixed Cost) ===")
    if "paysim_p2_reused" in rep["external_reused_benchmarks"]:
        for strat, v in rep["external_reused_benchmarks"]["paysim_p2_reused"]["fixed_cost_strategies"].items():
            print(f"  {strat:26s}: BlkRec={v['hard_block_recall']:.4f} | IntRec={v['intervened_recall']:.4f} | FBR={v['false_block_rate']:.5f} | TotInt={v['total_intervention_rate']:.5f} | Cost={v['realized_cost']:.1f}")
    print("\n=== Reused BAF Base ===")
    if "baf_base_reused" in rep["external_reused_benchmarks"]:
        for strat, v in rep["external_reused_benchmarks"]["baf_base_reused"]["strategies"].items():
            print(f"  {strat:26s}: BlkRec={v['hard_block_recall']:.4f} | IntRec={v['intervened_recall']:.4f} | FBR={v['false_block_rate']:.5f} | TotInt={v['total_intervention_rate']:.5f} | Cost={v['realized_cost']:.1f}")
