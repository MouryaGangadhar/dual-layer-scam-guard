"""Independent Feedzai BAF (Base.csv) bank account application fraud experiment."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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

BAF_CATEGORICAL_COLS = [
    "payment_type",
    "employment_status",
    "housing_status",
    "source",
    "device_os",
]

# Columns where BAF explicitly uses -1 as missing sentinel
BAF_SENTINEL_COLS = [
    "prev_address_months_count",
    "current_address_months_count",
    "credit_risk_score",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]


def prepare_baf_features(
    train_df: pd.DataFrame,
    val_cal_df: pd.DataFrame,
    val_thr_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], ColumnTransformer]:
    """Fit BAF preprocessing strictly on train_df (Months 0-4) preserving -1 missingness indicators."""
    exclude = {"fraud_bool", "month", *BAF_CATEGORICAL_COLS}
    num_cols = [c for c in train_df.columns if c not in exclude]

    def _add_missing_flags_and_nan(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame[num_cols + BAF_CATEGORICAL_COLS].copy()
        for col in BAF_SENTINEL_COLS:
            if col in out.columns:
                is_miss = (out[col] == -1).astype(np.float32)
                out[f"{col}_is_missing"] = is_miss
                out[col] = out[col].replace(-1, np.nan).astype(np.float32)
        for col in num_cols:
            out[col] = out[col].astype(np.float32)
        for col in BAF_CATEGORICAL_COLS:
            out[col] = out[col].astype(str)
        return out

    tr_in = _add_missing_flags_and_nan(train_df)
    vc_in = _add_missing_flags_and_nan(val_cal_df)
    vt_in = _add_missing_flags_and_nan(val_thr_df)
    te_in = _add_missing_flags_and_nan(test_df)

    all_num_cols = [c for c in tr_in.columns if c not in BAF_CATEGORICAL_COLS]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), all_num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), BAF_CATEGORICAL_COLS),
        ],
        remainder="drop",
    )

    X_train = preprocessor.fit_transform(tr_in).astype(np.float32)
    X_cal = preprocessor.transform(vc_in).astype(np.float32)
    X_thr = preprocessor.transform(vt_in).astype(np.float32)
    X_test = preprocessor.transform(te_in).astype(np.float32)

    cat_names = list(preprocessor.named_transformers_["cat"].get_feature_names_out(BAF_CATEGORICAL_COLS))
    feature_names = [*all_num_cols, *cat_names]
    return X_train, X_cal, X_thr, X_test, feature_names, preprocessor


def run_baf_experiment() -> dict[str, Any]:
    root = get_project_root()
    baf_path = root / "data" / "raw" / "baf" / "Base.csv"
    if not baf_path.exists():
        raise FileNotFoundError(f"Feedzai BAF Base.csv not found at {baf_path}")

    thr_cfg = load_thresholds_config()
    cost_cfg = thr_cfg["business_costs"]
    decision_map = thr_cfg["decisions"]

    print("Loading Feedzai BAF Base.csv (1,000,000 rows)...")
    df = pd.read_csv(baf_path)
    # Keep chronological ordering by month
    df = df.sort_values("month", kind="mergesort").reset_index(drop=True)

    train_df = df[df["month"].isin([0, 1, 2, 3, 4])].reset_index(drop=True)
    month5_df = df[df["month"] == 5].reset_index(drop=True)
    mid5 = len(month5_df) // 2
    val_cal_df = month5_df.iloc[:mid5].reset_index(drop=True)
    val_thr_df = month5_df.iloc[mid5:].reset_index(drop=True)
    test_df = df[df["month"].isin([6, 7])].reset_index(drop=True)

    y_train = train_df["fraud_bool"].to_numpy(dtype=int)
    y_cal = val_cal_df["fraud_bool"].to_numpy(dtype=int)
    y_thr = val_thr_df["fraud_bool"].to_numpy(dtype=int)
    y_test = test_df["fraud_bool"].to_numpy(dtype=int)

    split_summary = {
        "train_months_0_4": {"rows": len(train_df), "fraud": int(y_train.sum())},
        "val_cal_month5_first_half": {"rows": len(val_cal_df), "fraud": int(y_cal.sum())},
        "val_thr_month5_second_half": {"rows": len(val_thr_df), "fraud": int(y_thr.sum())},
        "test_months_6_7": {"rows": len(test_df), "fraud": int(y_test.sum())},
    }
    print("BAF Split summary:", split_summary)

    X_train, X_cal, X_thr, X_test, feature_names, preprocessor = prepare_baf_features(
        train_df, val_cal_df, val_thr_df, test_df
    )
    print(f"BAF feature matrix shape: train={X_train.shape}, test={X_test.shape}")

    seed = 42
    target_fpr = 0.015

    # 1. Logistic Regression
    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", C=1.0, random_state=seed)),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    lr_thr_prob = lr_pipe.predict_proba(X_thr)[:, 1]
    lr_thr = select_threshold_for_fpr(y_thr, lr_thr_prob, target_fpr=target_fpr)
    lr_test_prob = lr_pipe.predict_proba(X_test)[:, 1]

    # 2. Random Forest (max_samples=150k per tree for 16GB RAM speed)
    rf_clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=12,
        min_samples_leaf=10,
        max_samples=min(150_000, len(X_train)),
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    rf_clf.fit(X_train, y_train)
    rf_thr_prob = rf_clf.predict_proba(X_thr)[:, 1]
    rf_thr = select_threshold_for_fpr(y_thr, rf_thr_prob, target_fpr=target_fpr)
    rf_test_prob = rf_clf.predict_proba(X_test)[:, 1]

    # 3. XGBoost + calibration on val_cal + threshold tuning on val_thr
    spw = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    xgb_raw = XGBClassifier(
        n_estimators=250,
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

    # 4. Isolation Forest (Legit-only Train, PCA vs non-PCA)
    X_train_legit = X_train[y_train == 0]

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
        pipe.fit(X_train_legit)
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
    action_breakdown = {}
    for act in ["APPROVE", "STEP_UP_AUTH", "MANUAL_REVIEW", "HARD_BLOCK"]:
        m = fused_test["decisions"] == act
        action_breakdown[act] = {
            "total": int(m.sum()),
            "confirmed_fraud": int(((y_test == 1) & m).sum()),
            "confirmed_legit": int(((y_test == 0) & m).sum()),
        }

    art_dir = root / "artifacts" / "benchmarks" / "baf"
    art_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, art_dir / "baf_preprocessor.joblib")
    joblib.dump(xgb_raw, art_dir / "xgb_raw_baf.joblib")
    joblib.dump(xgb_cal, art_dir / "xgb_cal_baf.joblib")
    joblib.dump(chosen_iso[0], art_dir / "anomaly_baf.joblib")
    with (art_dir / "metadata_baf.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "benchmark": "feedzai_baf_base",
                "trained_at": datetime.now(timezone.utc).isoformat(),
                "n_features": len(feature_names),
                "feature_names": feature_names,
                "xgb_threshold": xgb_thr,
                "iso_threshold": chosen_iso[3],
                "selected_anomaly_variant": chosen_name,
            },
            fh,
            indent=2,
        )

    report = {
        "dataset": "Feedzai Bank Account Fraud (Base.csv only)",
        "total_rows": int(len(df)),
        "total_fraud": int(df["fraud_bool"].sum()),
        "n_features": len(feature_names),
        "split_summary": split_summary,
        "audit_notes": [
            "Only Base.csv used; Variants I-V excluded.",
            "BAF represents bank-account opening applications rather than recurring card/UPI transactions.",
            "Missing sentinel -1 values preserved via explicit *_is_missing flags and train-only median imputation.",
        ],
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

    out_path = root / "reports" / "phase7b" / "baf_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"Saved BAF Base results to {out_path}")
    return report


if __name__ == "__main__":
    rep = run_baf_experiment()
    print("\n=== Feedzai BAF Base (Test Holdout Months 6-7) ===")
    for m, vals in rep["supervised"].items():
        t = vals["test"]
        print(f"  {m:20s}: PR-AUC={t['pr_auc']:.4f} | ROC-AUC={t['roc_auc']:.4f} | Prec={t['precision']:.4f} | Rec={t['recall']:.4f} | FPR={t['fpr']:.4f} | Cost={vals['test_business_cost']:.1f}")
    for ak in ["without_pca", "with_pca"]:
        t = rep["anomaly"][ak]["test"]
        print(f"  iso_{ak:16s}: PR-AUC={t['pr_auc']:.4f} | ROC-AUC={t['roc_auc']:.4f} | Rec={t['recall']:.4f} | FPR={t['fpr']:.4f} | Cost={rep['anomaly'][ak]['test_business_cost']:.1f}")
    h = rep["hybrid_test"]
    print(f"  Hybrid ({rep['anomaly']['selected_variant']}): StrictRec={h['fraud_recall_strict_block']:.4f} | IntervRec={h['fraud_recall_with_step_up_or_review']:.4f} | FalseBlockRate={h['false_block_rate']:.4f} | Cost={h['estimated_business_cost']:.1f}")
    print(f"  Actions: {rep['hybrid_test_action_breakdown']}")
