"""Single CLI entrypoint for end-to-end data loading, training, evaluation, and artifact export."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import shap

from scam_guard.config import (
    get_settings,
    load_model_config,
    load_thresholds_config,
)
from scam_guard.data.adapters import load_dataset
from scam_guard.data.generate_data import generate_chronological_transactions
from scam_guard.data.validate import validate_transactions
from scam_guard.features.transformer import (
    FEATURE_NAMES,
    FeatureTransformer,
    save_feature_metadata,
)
from scam_guard.inference.fusion import fuse_batch
from scam_guard.training.evaluate import (
    compute_binary_metrics,
    compute_hybrid_business_evaluation,
    compute_standalone_cost,
    generate_evaluation_plots,
)
from scam_guard.training.split import chronological_split
from scam_guard.training.train_anomaly import train_anomaly_layer
from scam_guard.training.train_baselines import train_and_evaluate_baselines
from scam_guard.training.train_xgb import train_xgboost_layer


def _try_mlflow_log(
    tracking_uri: str,
    experiment_name: str,
    model_version: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    artifacts_dir: Path,
) -> bool:
    """Log training run to MLflow if tracking server is reachable; never fail offline."""
    try:
        import urllib.request

        if tracking_uri.startswith("http"):
            urllib.request.urlopen(tracking_uri, timeout=1.5)

        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=f"train-{model_version}"):
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.log_artifacts(str(artifacts_dir))
        return True
    except Exception:
        return False


def run_full_pipeline(
    regenerate_data: bool = False,
    n_rows: int | None = None,
) -> dict[str, Any]:
    """Execute complete training pipeline and export artifacts + evaluation report."""
    settings = get_settings()
    model_cfg = load_model_config()
    thr_cfg = load_thresholds_config()

    seed = int(model_cfg["project"]["random_state"])
    model_version = str(model_cfg["project"]["model_version"])
    dataset_type = str(model_cfg["data"]["dataset_type"])
    raw_path = settings.resolve_path(model_cfg["data"]["raw_path"])
    ref_path = settings.resolve_path(model_cfg["data"]["reference_path"])
    processed_dir = settings.resolve_path(model_cfg["data"]["processed_dir"])
    artifacts_dir = settings.resolve_path(model_cfg["artifacts"]["dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data Generation / Loading
    if regenerate_data or not raw_path.exists():
        if dataset_type != "synthetic_upi":
            raise FileNotFoundError(
                f"Configured dataset_type='{dataset_type}' expects an existing file at {raw_path}."
            )
        rows = n_rows or int(model_cfg["data"]["n_rows"])
        fraud_rate = float(model_cfg["data"]["target_fraud_rate"])
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        gen_df = generate_chronological_transactions(
            n_rows=rows,
            target_fraud_rate=fraud_rate,
            random_state=seed,
        )
        gen_df.to_parquet(raw_path, index=False)

    df, dataset_limitations = load_dataset(dataset_type=dataset_type, path=raw_path)
    val_report = validate_transactions(df)
    if not val_report.passed:
        raise RuntimeError(f"Dataset validation failed: {val_report.errors}")

    # 2. Strict Chronological Split (Months 0-4 train, Month 5 val/ref, Months 6-7 test)
    split = chronological_split(
        df=df,
        train_months=[int(m) for m in model_cfg["split"]["train_months"]],
        val_months=[int(m) for m in model_cfg["split"]["val_months"]],
        test_months=[int(m) for m in model_cfg["split"]["test_months"]],
        reference_path=ref_path,
        processed_dir=processed_dir,
    )

    # 3. Feature Engineering
    transformer = FeatureTransformer()
    X_train = transformer.transform_dataframe(split.train_df)
    y_train = split.train_df["is_fraud"].to_numpy(dtype=int)

    X_val = transformer.transform_dataframe(split.val_df)
    y_val = split.val_df["is_fraud"].to_numpy(dtype=int)

    X_test = transformer.transform_dataframe(split.test_df)
    y_test = split.test_df["is_fraud"].to_numpy(dtype=int)

    cost_cfg = thr_cfg.get("business_costs", {})
    decision_map = thr_cfg.get("decisions", {})
    manual_review_ratio = float(thr_cfg.get("fusion", {}).get("xgb_manual_review_ratio", 0.70))

    # 4. Baseline Models (Logistic Regression & Random Forest)
    baselines = train_and_evaluate_baselines(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        model_cfg=model_cfg,
        cost_cfg=cost_cfg,
        seed=seed,
    )

    # 5. Layer 1: XGBoost + Probability Calibration
    xgb_res = train_xgboost_layer(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        model_cfg=model_cfg,
        seed=seed,
    )
    xgb_val_metrics = compute_binary_metrics(y_val, xgb_res.val_probs, xgb_res.threshold)
    xgb_test_metrics = compute_binary_metrics(y_test, xgb_res.test_probs, xgb_res.threshold)
    xgb_test_cost = compute_standalone_cost(y_test, xgb_res.test_probs, xgb_res.threshold, cost_cfg)

    # 6. Layer 2: Isolation Forest (PCA vs. non-PCA experiment, legit-only training)
    anom_res = train_anomaly_layer(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        model_cfg=model_cfg,
        cost_cfg=cost_cfg,
        seed=seed,
    )

    # 7. Hybrid 4-Quadrant Evaluation
    val_fused = fuse_batch(
        xgb_probs=xgb_res.val_probs,
        iso_scores=anom_res.val_scores,
        xgb_threshold=xgb_res.threshold,
        iso_threshold=anom_res.threshold,
        manual_review_ratio=manual_review_ratio,
        decision_map=decision_map,
    )
    test_fused = fuse_batch(
        xgb_probs=xgb_res.test_probs,
        iso_scores=anom_res.test_scores,
        xgb_threshold=xgb_res.threshold,
        iso_threshold=anom_res.threshold,
        manual_review_ratio=manual_review_ratio,
        decision_map=decision_map,
    )
    hybrid_val_eval = compute_hybrid_business_evaluation(
        y_true=y_val,
        decisions=val_fused["decisions"],
        quadrants=val_fused["quadrants"],
        disagreements=val_fused["disagreements"],
        cost_cfg=cost_cfg,
    )
    hybrid_test_eval = compute_hybrid_business_evaluation(
        y_true=y_test,
        decisions=test_fused["decisions"],
        quadrants=test_fused["quadrants"],
        disagreements=test_fused["disagreements"],
        cost_cfg=cost_cfg,
    )

    # 8. Global SHAP Explanations on Deterministic Test Sample
    explainer = shap.TreeExplainer(xgb_res.raw_model)
    sample_size = min(1500, len(X_test))
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(len(X_test), size=sample_size, replace=False)
    shap_vals = explainer.shap_values(X_test[sample_idx])
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    mean_abs_shap = {
        name: round(float(val), 5)
        for name, val in zip(FEATURE_NAMES, np.abs(shap_vals).mean(axis=0))
    }

    with (artifacts_dir / "shap_global.json").open("w", encoding="utf-8") as fh:
        json.dump(
            dict(sorted(mean_abs_shap.items(), key=lambda kv: kv[1], reverse=True)),
            fh,
            indent=2,
        )

    plot_paths = generate_evaluation_plots(
        y_test=y_test,
        model_scores={
            "Logistic Regression": baselines["logistic_regression"]["test_scores"],
            "Random Forest": baselines["random_forest"]["test_scores"],
            "XGBoost (Calibrated)": xgb_res.test_probs,
            f"Isolation Forest ({anom_res.selected_variant})": anom_res.test_scores,
        },
        iso_scores_test=anom_res.test_scores,
        shap_mean_abs=mean_abs_shap,
        artifacts_dir=artifacts_dir,
    )

    # 9. Save Models & Metadata
    joblib.dump(xgb_res.raw_model, artifacts_dir / "xgb_raw.joblib")
    joblib.dump(xgb_res.calibrated_model, artifacts_dir / "xgb_calibrated.joblib")
    joblib.dump(anom_res.selected_pipeline, artifacts_dir / "anomaly_pipeline.joblib")

    trained_at = datetime.now(timezone.utc).isoformat()
    metadata = {
        "model_version": model_version,
        "trained_at": trained_at,
        "dataset_type": dataset_type,
        "dataset_limitations": dataset_limitations,
        "feature_names": FEATURE_NAMES,
        "n_features": len(FEATURE_NAMES),
        "xgb_threshold": round(float(xgb_res.threshold), 6),
        "xgb_scale_pos_weight": round(float(xgb_res.scale_pos_weight), 4),
        "iso_threshold": round(float(anom_res.threshold), 6),
        "iso_score_low": round(float(anom_res.score_low), 6),
        "iso_score_high": round(float(anom_res.score_high), 6),
        "selected_anomaly_variant": anom_res.selected_variant,
        "split_counts": {
            "train": int(len(split.train_df)),
            "val": int(len(split.val_df)),
            "test": int(len(split.test_df)),
        },
    }
    save_feature_metadata(metadata, artifacts_dir / "feature_metadata.json")

    eval_report = {
        "model_version": model_version,
        "trained_at": trained_at,
        "dataset_validation": val_report.to_dict(),
        "split_counts": metadata["split_counts"],
        "supervised_models": {
            "logistic_regression": {
                "val": baselines["logistic_regression"]["val"],
                "test": baselines["logistic_regression"]["test"],
                "test_business_cost": baselines["logistic_regression"]["test_business_cost"],
            },
            "random_forest": {
                "val": baselines["random_forest"]["val"],
                "test": baselines["random_forest"]["test"],
                "test_business_cost": baselines["random_forest"]["test_business_cost"],
            },
            "xgboost_calibrated": {
                "scale_pos_weight": round(float(xgb_res.scale_pos_weight), 4),
                "val": xgb_val_metrics,
                "test": xgb_test_metrics,
                "test_business_cost": xgb_test_cost,
            },
        },
        "anomaly_experiment": anom_res.comparison,
        "hybrid_fusion": {
            "val": hybrid_val_eval,
            "test": hybrid_test_eval,
        },
        "global_shap_importance": dict(
            sorted(mean_abs_shap.items(), key=lambda kv: kv[1], reverse=True)
        ),
        "plot_paths": plot_paths,
    }

    with (artifacts_dir / "evaluation_report.json").open("w", encoding="utf-8") as fh:
        json.dump(eval_report, fh, indent=2)

    mlflow_logged = _try_mlflow_log(
        tracking_uri=settings.mlflow_tracking_uri,
        experiment_name=settings.mlflow_experiment_name,
        model_version=model_version,
        params={
            "dataset_type": dataset_type,
            "xgb_threshold": metadata["xgb_threshold"],
            "iso_threshold": metadata["iso_threshold"],
            "selected_anomaly_variant": anom_res.selected_variant,
            "scale_pos_weight": metadata["xgb_scale_pos_weight"],
        },
        metrics={
            "xgb_test_pr_auc": xgb_test_metrics["pr_auc"],
            "xgb_test_roc_auc": xgb_test_metrics["roc_auc"],
            "xgb_test_recall_2pct_fpr": xgb_test_metrics["recall_at_2pct_fpr"],
            "hybrid_test_recall_intervened": hybrid_test_eval["fraud_recall_with_step_up_or_review"],
            "hybrid_test_business_cost": hybrid_test_eval["estimated_business_cost"],
        },
        artifacts_dir=artifacts_dir,
    )
    eval_report["mlflow_logged"] = mlflow_logged

    with (artifacts_dir / "evaluation_report.json").open("w", encoding="utf-8") as fh:
        json.dump(eval_report, fh, indent=2)

    return eval_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Dual-Layer Scam & Drift Guard training pipeline.")
    parser.add_argument("--regenerate-data", action="store_true", help="Force regenerate synthetic dataset.")
    parser.add_argument("--rows", type=int, default=None, help="Row count if generating data.")
    args = parser.parse_args()

    report = run_full_pipeline(regenerate_data=args.regenerate_data, n_rows=args.rows)

    print("\n=== Dual-Layer Scam & Drift Guard — Training Summary ===")
    print(f"Model Version: {report['model_version']} | Splits: {report['split_counts']}")
    for name, info in report["supervised_models"].items():
        t = info["test"]
        print(
            f"  [Supervised: {name}] Test PR-AUC={t['pr_auc']:.4f} | "
            f"ROC-AUC={t['roc_auc']:.4f} | Recall@2%FPR={t['recall_at_2pct_fpr']:.4f} | "
            f"FPR={t['fpr']:.4f} | Cost={info['test_business_cost']:.1f}"
        )

    anom = report["anomaly_experiment"]
    for key in ["without_pca", "with_pca"]:
        a = anom[key]
        t = a["test"]
        print(
            f"  [Anomaly: {key}] Test PR-AUC={t['pr_auc']:.4f} | "
            f"ROC-AUC={t['roc_auc']:.4f} | Recall@2%FPR={t['recall_at_2pct_fpr']:.4f} | "
            f"FPR={t['fpr']:.4f} | Latency/1k={a['test_latency_ms_per_1k']:.2f}ms"
        )
    print(f"  -> Selected Anomaly Variant: {anom['selected_variant']}")

    hyb = report["hybrid_fusion"]["test"]
    print(
        f"  [Hybrid 4-Quadrant (Test)] Strict Block Recall={hyb['fraud_recall_strict_block']:.4f} | "
        f"Total Intervened Recall={hyb['fraud_recall_with_step_up_or_review']:.4f} | "
        f"False Block Rate={hyb['false_block_rate']:.4f} | "
        f"Cost={hyb['estimated_business_cost']:.1f}"
    )
    print(f"  Quadrant breakdown: {hyb['quadrant_counts']}")
    print(f"  Decision breakdown: {hyb['decision_counts']}")
    print(f"  MLflow logged: {report['mlflow_logged']}")


if __name__ == "__main__":
    main()
