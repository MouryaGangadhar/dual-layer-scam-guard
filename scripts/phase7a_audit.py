"""Phase 7A read-only diagnostic script for Task 2 (Leakage Audit) & Task 3 (Metric Reconciliation).

Does NOT modify any existing datasets, trained models, artifacts, or database files.
Outputs verified JSON and PNG diagnostics into reports/phase7a/.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import matplotlib

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".cache" / "matplotlib"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from scam_guard.config import get_settings, load_model_config, load_thresholds_config
from scam_guard.features.transformer import FEATURE_NAMES, FeatureTransformer
from scam_guard.inference.fusion import fuse_batch
from scam_guard.training.evaluate import compute_binary_metrics, select_threshold_for_fpr
from scam_guard.training.train_anomaly import normalize_anomaly_scores

ROOT = Path(__file__).resolve().parents[1]


def reconcile_metrics(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    artifacts_dir: Path,
    thr_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Reconcile saved model predictions, confusion matrices, and per-action fraud/legit counts."""
    transformer = FeatureTransformer()
    X_val = transformer.transform_dataframe(val_df)
    y_val = val_df["is_fraud"].to_numpy(dtype=int)
    X_test = transformer.transform_dataframe(test_df)
    y_test = test_df["is_fraud"].to_numpy(dtype=int)

    with (artifacts_dir / "feature_metadata.json").open("r", encoding="utf-8") as fh:
        meta = json.load(fh)
    with (artifacts_dir / "evaluation_report.json").open("r", encoding="utf-8") as fh:
        saved_report = json.load(fh)

    xgb_cal = joblib.load(artifacts_dir / "xgb_calibrated.joblib")
    anom_pipe = joblib.load(artifacts_dir / "anomaly_pipeline.joblib")

    xgb_thr = float(meta["xgb_threshold"])
    iso_thr = float(meta["iso_threshold"])
    iso_low = float(meta["iso_score_low"])
    iso_high = float(meta["iso_score_high"])
    mr_ratio = float(thr_cfg["fusion"]["xgb_manual_review_ratio"])
    borderline_floor = xgb_thr * mr_ratio
    dmap = thr_cfg["decisions"]
    cost_cfg = thr_cfg["business_costs"]

    val_xgb = xgb_cal.predict_proba(X_val)[:, 1]
    test_xgb = xgb_cal.predict_proba(X_test)[:, 1]

    val_iso = normalize_anomaly_scores(-anom_pipe.decision_function(X_val), iso_low, iso_high)
    test_iso = normalize_anomaly_scores(-anom_pipe.decision_function(X_test), iso_low, iso_high)

    def _per_action_breakdown(y: np.ndarray, xp: np.ndarray, isc: np.ndarray) -> dict[str, Any]:
        fused = fuse_batch(xp, isc, xgb_thr, iso_thr, mr_ratio, dmap)
        decs = fused["decisions"]
        quads = fused["quadrants"]
        actions = {}
        for act in ["APPROVE", "STEP_UP_AUTH", "MANUAL_REVIEW", "HARD_BLOCK"]:
            mask = decs == act
            actions[act] = {
                "total": int(mask.sum()),
                "confirmed_fraud": int(((y == 1) & mask).sum()),
                "confirmed_legit": int(((y == 0) & mask).sum()),
            }
        quad_detail = {}
        for q in ["HIGH_XGB_HIGH_ISO", "HIGH_XGB_LOW_ISO", "LOW_XGB_HIGH_ISO", "LOW_XGB_LOW_ISO"]:
            mask = quads == q
            quad_detail[q] = {
                "total": int(mask.sum()),
                "confirmed_fraud": int(((y == 1) & mask).sum()),
                "confirmed_legit": int(((y == 0) & mask).sum()),
            }
        # Inspect borderline band [borderline_floor, xgb_thr)
        in_borderline = (xp >= borderline_floor) & (xp < xgb_thr)
        borderline_and_iso = in_borderline & (isc >= iso_thr)
        return {
            "actions": actions,
            "quadrants": quad_detail,
            "borderline_floor": round(borderline_floor, 6),
            "xgb_threshold": round(xgb_thr, 6),
            "in_borderline_band_count": int(in_borderline.sum()),
            "in_borderline_and_iso_flagged_count": int(borderline_and_iso.sum()),
            "xgb_prob_quantiles": {
                "p50": round(float(np.quantile(xp, 0.50)), 6),
                "p95": round(float(np.quantile(xp, 0.95)), 6),
                "p98": round(float(np.quantile(xp, 0.98)), 6),
                "p99": round(float(np.quantile(xp, 0.99)), 6),
            },
        }

    # Verify cost formula exact match
    recomputed_xgb_test = compute_binary_metrics(y_test, test_xgb, xgb_thr)
    saved_xgb_test = saved_report["supervised_models"]["xgboost_calibrated"]["test"]

    return {
        "split_counts": {
            "train": {"total": len(train_df), "fraud": int((train_df["is_fraud"] == 1).sum()), "legit": int((train_df["is_fraud"] == 0).sum())},
            "val": {"total": len(val_df), "fraud": int((val_df["is_fraud"] == 1).sum()), "legit": int((val_df["is_fraud"] == 0).sum())},
            "test": {"total": len(test_df), "fraud": int((test_df["is_fraud"] == 1).sum()), "legit": int((test_df["is_fraud"] == 0).sum())},
        },
        "xgb_recompute_matches_saved": recomputed_xgb_test == saved_xgb_test,
        "cost_formula": cost_cfg,
        "val_hybrid_breakdown": _per_action_breakdown(y_val, val_xgb, val_iso),
        "test_hybrid_breakdown": _per_action_breakdown(y_test, test_xgb, test_iso),
        "saved_supervised_test": {
            k: {
                "confusion_matrix": v["test"]["confusion_matrix"],
                "pr_auc": v["test"]["pr_auc"],
                "roc_auc": v["test"]["roc_auc"],
                "precision": v["test"]["precision"],
                "recall": v["test"]["recall"],
                "fpr": v["test"]["fpr"],
                "val_fpr": v["val"]["fpr"],
                "threshold": v["test"]["threshold"],
                "business_cost": v["test_business_cost"],
            }
            for k, v in saved_report["supervised_models"].items()
        },
        "saved_anomaly_test": {
            k: {
                "confusion_matrix": saved_report["anomaly_experiment"][k]["test"]["confusion_matrix"],
                "pr_auc": saved_report["anomaly_experiment"][k]["test"]["pr_auc"],
                "roc_auc": saved_report["anomaly_experiment"][k]["test"]["roc_auc"],
                "precision": saved_report["anomaly_experiment"][k]["test"]["precision"],
                "recall": saved_report["anomaly_experiment"][k]["test"]["recall"],
                "fpr": saved_report["anomaly_experiment"][k]["test"]["fpr"],
                "val_fpr": saved_report["anomaly_experiment"][k]["val"]["fpr"],
                "threshold": saved_report["anomaly_experiment"][k]["test"]["threshold"],
                "business_cost": saved_report["anomaly_experiment"][k]["test_business_cost"],
            }
            for k in ["without_pca", "with_pca"]
        },
    }


def leakage_and_ablation_audit(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_cfg: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Run leakage checks, feature-label correlation, distribution plots, and feature ablations."""
    transformer = FeatureTransformer()
    X_train = transformer.transform_dataframe(train_df)
    y_train = train_df["is_fraud"].to_numpy(dtype=int)
    X_val = transformer.transform_dataframe(val_df)
    y_val = val_df["is_fraud"].to_numpy(dtype=int)
    X_test = transformer.transform_dataframe(test_df)
    y_test = test_df["is_fraud"].to_numpy(dtype=int)

    # 1. Cross-split overlap checks
    train_accts = set(train_df["account_id"].unique())
    val_accts = set(val_df["account_id"].unique())
    test_accts = set(test_df["account_id"].unique())
    dup_tx_cross = len(
        set(train_df["transaction_id"]) & set(test_df["transaction_id"])
    ) + len(set(train_df["transaction_id"]) & set(val_df["transaction_id"]))

    # Exact feature vector duplicates across splits
    train_feat_df = pd.DataFrame(X_train, columns=FEATURE_NAMES)
    test_feat_df = pd.DataFrame(X_test, columns=FEATURE_NAMES)
    train_hashes = set(pd.util.hash_pandas_object(train_feat_df, index=False).tolist())
    test_hashes = pd.util.hash_pandas_object(test_feat_df, index=False).tolist()
    exact_feat_dup_across_splits = sum(1 for h in test_hashes if h in train_hashes)

    # 2. Feature-label correlations & univariate ROC-AUC on TRAIN ONLY
    corr_rows = []
    for idx, fname in enumerate(FEATURE_NAMES):
        col = X_train[:, idx]
        std = float(np.std(col))
        if std < 1e-12:
            pearson = 0.0
            spearman = 0.0
            uni_auc = 0.5
        else:
            pearson = float(np.corrcoef(col, y_train)[0, 1])
            spearman = float(spearmanr(col, y_train).statistic)
            raw_auc = float(roc_auc_score(y_train, col))
            uni_auc = max(raw_auc, 1.0 - raw_auc)
        fraud_mean = float(np.mean(col[y_train == 1]))
        legit_mean = float(np.mean(col[y_train == 0]))
        corr_rows.append(
            {
                "feature": fname,
                "pearson_r": round(pearson, 4),
                "spearman_rho": round(spearman, 4),
                "univariate_roc_auc": round(uni_auc, 4),
                "train_fraud_mean": round(fraud_mean, 4),
                "train_legit_mean": round(legit_mean, 4),
            }
        )
    corr_rows.sort(key=lambda r: r["univariate_roc_auc"], reverse=True)

    # 3. Feature Ablation Experiments (XGBoost trained on train, tuned on val, evaluated on test)
    xgb_cfg = model_cfg["supervised"]["xgboost"]
    spw = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    def _eval_subset(label: str, keep_indices: list[int]) -> dict[str, Any]:
        clf = XGBClassifier(
            n_estimators=int(xgb_cfg["n_estimators"]),
            max_depth=int(xgb_cfg["max_depth"]),
            learning_rate=float(xgb_cfg["learning_rate"]),
            subsample=float(xgb_cfg["subsample"]),
            colsample_bytree=float(xgb_cfg["colsample_bytree"]),
            min_child_weight=int(xgb_cfg["min_child_weight"]),
            reg_lambda=float(xgb_cfg["reg_lambda"]),
            scale_pos_weight=spw,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=42,
            tree_method="hist",
        )
        clf.fit(X_train[:, keep_indices], y_train, verbose=False)
        vp = clf.predict_proba(X_val[:, keep_indices])[:, 1]
        tp = clf.predict_proba(X_test[:, keep_indices])[:, 1]
        thr = select_threshold_for_fpr(y_val, vp, target_fpr=0.015)
        tm = compute_binary_metrics(y_test, tp, thr)
        return {
            "experiment": label,
            "n_features": len(keep_indices),
            "test_pr_auc": tm["pr_auc"],
            "test_roc_auc": tm["roc_auc"],
            "test_recall_at_2pct_fpr": tm["recall_at_2pct_fpr"],
            "test_f1": tm["f1"],
            "test_fpr": tm["fpr"],
        }

    idx_map = {name: i for i, name in enumerate(FEATURE_NAMES)}
    all_idx = list(range(len(FEATURE_NAMES)))
    velocity_feats = {"tx_count_10m", "tx_count_24h", "velocity_burst_ratio", "log_seconds_since_last"}
    ratio_feats = {"amount_to_avg_ratio", "log_amount_ratio"}
    device_geo_feats = {"is_new_device", "is_geo_jump", "is_foreign_ip", "risk_interaction"}
    age_feats = {"log_account_age"}

    ablations = [
        _eval_subset("All 27 features", all_idx),
        _eval_subset("Drop velocity & inter-tx timing (4 cols)", [i for f, i in idx_map.items() if f not in velocity_feats]),
        _eval_subset("Drop amount-to-avg ratios (2 cols)", [i for f, i in idx_map.items() if f not in ratio_feats]),
        _eval_subset("Drop device/geo flags (4 cols)", [i for f, i in idx_map.items() if f not in device_geo_feats]),
        _eval_subset("Drop account_age (1 col)", [i for f, i in idx_map.items() if f not in age_feats]),
        _eval_subset("Amount + categoricals only (no behavioral history)", [i for f, i in idx_map.items() if f == "log_amount" or f.startswith("channel_") or f.startswith("merchant_") or f in {"hour_sin", "hour_cos"}]),
    ]

    # 4. Fraud vs Legitimate Feature Distribution Plots (top 6 univariate features)
    top6 = [r["feature"] for r in corr_rows[:6]]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0))
    for ax, fname in zip(axes.ravel(), top6):
        cidx = idx_map[fname]
        legit_vals = X_train[y_train == 0, cidx]
        fraud_vals = X_train[y_train == 1, cidx]
        # Clip extreme 99.5% legit outliers solely for readable histogram binning
        hi = float(np.quantile(np.concatenate([legit_vals, fraud_vals]), 0.99))
        lo = float(np.min(np.concatenate([legit_vals, fraud_vals])))
        if hi <= lo:
            hi = lo + 1.0
        bins = np.linspace(lo, hi, 30)
        ax.hist(np.clip(legit_vals, lo, hi), bins=bins, density=True, alpha=0.55, label="Legitimate", color="#2563eb")
        ax.hist(np.clip(fraud_vals, lo, hi), bins=bins, density=True, alpha=0.60, label="Fraud", color="#dc2626")
        ax.set_title(f"{fname}\n(Univariate AUC={next(r['univariate_roc_auc'] for r in corr_rows if r['feature']==fname):.3f})")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Phase 7A: Fraud vs. Legitimate Feature Distributions (Train Split)", fontsize=13)
    fig.tight_layout()
    plot_path = out_dir / "feature_distributions.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    # 5. Rolling behavioral consistency check (do synthetic tx_count_10m / seconds_since_last_tx match actual timestamps?)
    sample_acct = train_df["account_id"].value_counts().index[0]
    acct_rows = train_df[train_df["account_id"] == sample_acct].sort_values("timestamp")
    if len(acct_rows) >= 2:
        actual_deltas = acct_rows["timestamp"].diff().dt.total_seconds().dropna().to_numpy()
        recorded_deltas = acct_rows["seconds_since_last_tx"].iloc[1:].to_numpy()
        delta_mismatch_rate = float(np.mean(np.abs(actual_deltas - recorded_deltas) > 60.0))
    else:
        delta_mismatch_rate = 0.0

    return {
        "cross_split_integrity": {
            "duplicate_transaction_ids_across_splits": dup_tx_cross,
            "exact_feature_duplicates_test_in_train": exact_feat_dup_across_splits,
            "train_accounts": len(train_accts),
            "val_accounts_seen_in_train": len(val_accts & train_accts),
            "test_accounts_seen_in_train": len(test_accts & train_accts),
            "sample_account_timestamp_vs_seconds_since_last_mismatch_rate": round(delta_mismatch_rate, 4),
        },
        "feature_correlations": corr_rows,
        "ablation_experiments": ablations,
        "distribution_plot_path": str(plot_path),
    }


def main() -> None:
    settings = get_settings()
    model_cfg = load_model_config()
    thr_cfg = load_thresholds_config()

    processed_dir = settings.resolve_path(model_cfg["data"]["processed_dir"])
    artifacts_dir = settings.resolve_path(model_cfg["artifacts"]["dir"])
    out_dir = ROOT / "reports" / "phase7a"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    reconcile = reconcile_metrics(train_df, val_df, test_df, artifacts_dir, thr_cfg)
    leakage = leakage_and_ablation_audit(train_df, val_df, test_df, model_cfg, out_dir)

    result = {"metric_reconciliation": reconcile, "leakage_audit": leakage}
    out_json = out_dir / "phase7a_diagnostics.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print("=== PHASE 7A DIAGNOSTICS SAVED ===", out_json)
    print("\n[Split Counts]", reconcile["split_counts"])
    print("[XGB Recompute == Saved]", reconcile["xgb_recompute_matches_saved"])
    print("\n[Test Hybrid Per-Action Breakdown]")
    for act, counts in reconcile["test_hybrid_breakdown"]["actions"].items():
        print(f"  {act:15s}: total={counts['total']:5d} | fraud={counts['confirmed_fraud']:3d} | legit={counts['confirmed_legit']:5d}")
    print(
        f"  Borderline band [{reconcile['test_hybrid_breakdown']['borderline_floor']}, "
        f"{reconcile['test_hybrid_breakdown']['xgb_threshold']}): "
        f"count={reconcile['test_hybrid_breakdown']['in_borderline_band_count']}, "
        f"iso_flagged={reconcile['test_hybrid_breakdown']['in_borderline_and_iso_flagged_count']}"
    )
    print("\n[Cross-Split Integrity]", leakage["cross_split_integrity"])
    print("\n[Top 10 Features by Univariate ROC-AUC]")
    for r in leakage["feature_correlations"][:10]:
        print(
            f"  {r['feature']:24s} | AUC={r['univariate_roc_auc']:.4f} | "
            f"pearson={r['pearson_r']:+.4f} | spearman={r['spearman_rho']:+.4f}"
        )
    print("\n[Ablation Experiments (Test Set)]")
    for ab in leakage["ablation_experiments"]:
        print(
            f"  {ab['experiment']:52s} | feats={ab['n_features']:2d} | "
            f"PR-AUC={ab['test_pr_auc']:.4f} | ROC-AUC={ab['test_roc_auc']:.4f} | "
            f"Rec@2%FPR={ab['test_recall_at_2pct_fpr']:.4f}"
        )


if __name__ == "__main__":
    main()
