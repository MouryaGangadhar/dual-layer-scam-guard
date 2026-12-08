"""Package v1.0.0 champion + Phase 7D v2.x candidate bundles and verify local D-drive MLflow tracking."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scam_guard.config import load_model_config
from scam_guard.data.generate_v2 import generate_causal_v2_dataset
from scam_guard.features.transformer import FEATURE_NAMES, FeatureTransformer
from scam_guard.lifecycle.bundle import create_immutable_bundle
from scam_guard.lifecycle.registry import ModelLifecycleManager
from scam_guard.training.mlflow_tracker import inspect_mlflow_run, log_bundle_to_mlflow
from scam_guard.training.split import chronological_split


def _compute_seed404_iso_bounds() -> tuple[float, float]:
    """Derive exact score_low and score_high for anomaly_v2_seed404.joblib on seed 404 val split."""
    model_cfg = load_model_config()
    iso_path = ROOT / "artifacts" / "experiments" / "phase7d" / "anomaly_v2_seed404.joblib"
    iso_pipe = joblib.load(iso_path)
    df = generate_causal_v2_dataset(seed=404)
    val_df = chronological_split(df, train_months=[0, 1, 2, 3, 4], val_months=[5], test_months=[6, 7]).val_df
    X_val = FeatureTransformer().transform_dataframe(val_df)
    y_val = val_df["is_fraud"].to_numpy(dtype=int)
    val_legit_raw = -iso_pipe.decision_function(X_val)[y_val == 0]
    q_low = float(model_cfg["unsupervised"]["score_quantile_low"])
    q_high = float(model_cfg["unsupervised"]["score_quantile_high"])
    return round(float(np.quantile(val_legit_raw, q_low)), 6), round(float(np.quantile(val_legit_raw, q_high)), 6)


def main() -> None:
    mgr = ModelLifecycleManager(root_dir=ROOT)
    mgr.ensure_initialized()

    p7d_dir = ROOT / "artifacts" / "experiments" / "phase7d"
    frozen_cfg = json.loads((p7d_dir / "frozen_policy_config.json").read_text(encoding="utf-8"))
    p7d_results = json.loads((ROOT / "reports" / "phase7d" / "phase7d_results.json").read_text(encoding="utf-8"))
    reconciled = json.loads((ROOT / "reports" / "phase7e" / "phase7d_reconciliation.json").read_text(encoding="utf-8"))
    p7d_summary = p7d_results["fresh_final_summary"]
    p7d_cal = p7d_results.get("fresh_calibration", {})

    iso_low, iso_high = _compute_seed404_iso_bounds()

    # Candidate 1: v2.0.0-conservative-d (Strategy D low-friction recommended candidate)
    cand_d_ver = "v2.0.0-conservative-d"
    cand_d_dir = mgr.bundles_dir / cand_d_ver
    if not (cand_d_dir / "manifest.json").exists():
        d_rec = reconciled["seed404_reconciled_metrics"]["D_conservative_additive"]
        d_sum = p7d_summary["D_conservative_additive"]
        create_immutable_bundle(
            bundles_root=mgr.bundles_dir,
            model_version=cand_d_ver,
            policy_name="D_conservative_additive",
            policy_version="D_conservative_additive:p7d-frozen-v1",
            policy_params=dict(frozen_cfg["D_conservative_additive"]),
            xgb_raw_path=p7d_dir / "xgb_raw_v2_seed404.joblib",
            xgb_calibrated_path=p7d_dir / "xgb_cal_v2_seed404.joblib",
            anomaly_pipeline_path=p7d_dir / "anomaly_v2_seed404.joblib",
            feature_names=list(FEATURE_NAMES),
            feature_schema_version="v1.0",
            xgb_threshold=float(frozen_cfg["D_conservative_additive"]["xgb_threshold"]),
            iso_threshold=float(frozen_cfg["D_conservative_additive"]["iso_threshold"]),
            iso_score_low=iso_low,
            iso_score_high=iso_high,
            dataset_fingerprint={
                "dataset_type": "synthetic_upi_causal_v2",
                "seed": 404,
                "raw_sha256": "deterministic-generator-v2-seed404",
                "row_count": p7d_results.get("fresh_dataset_stats", {}).get("rows_per_seed_mean", 50000),
            },
            split_metadata={"train_months": [0, 1, 2, 3, 4], "val_months": [5], "test_months": [6, 7]},
            evaluation_metrics={
                "source": "Phase 7D seed404 & 5-seed fresh cohort",
                "summary": {
                    "strict_block_recall": d_sum["hard_block_recall_mean"],
                    "total_intervened_recall": d_sum["intervened_recall_mean"],
                    "false_block_rate": d_sum["false_block_rate_mean"],
                    "legit_intervention_rate": d_sum["total_intervention_rate_mean"],
                    "overall_intervention_rate": d_rec["overall_intervention_rate_all_rows"],
                    "manual_review_rate": d_sum["manual_review_rate_mean"],
                    "step_up_auth_rate": d_rec["authentication_workload_rate"],
                    "simulated_business_cost": d_sum["realized_cost_mean"],
                },
                "calibration": p7d_cal,
                "seed404_reconciled": d_rec,
            },
            known_limitations=[
                "Trained on causal v2 synthetic UPI transactions (seed 404); not trained on live bank traffic.",
                "Moderate friction (legit intervention ~0.79% across 5 fresh seeds vs 2.25% in Strategy C), higher false-block sensitivity on unseen large legit transfers.",
            ],
            root_dir=ROOT,
            status_label="candidate",
        )
    mgr.register_candidate(cand_d_dir, actor="phase7f_setup")

    # Candidate 2: v2.1.0-cost-e (Strategy E higher-intervention cost-sensitive candidate)
    cand_e_ver = "v2.1.0-cost-e"
    cand_e_dir = mgr.bundles_dir / cand_e_ver
    if not (cand_e_dir / "manifest.json").exists():
        e_rec = reconciled["seed404_reconciled_metrics"]["E_cost_sensitive"]
        e_sum = p7d_summary["E_cost_sensitive"]
        create_immutable_bundle(
            bundles_root=mgr.bundles_dir,
            model_version=cand_e_ver,
            policy_name="E_cost_sensitive",
            policy_version="E_cost_sensitive:p7d-frozen-v1",
            policy_params=dict(frozen_cfg["E_cost_sensitive"]),
            xgb_raw_path=p7d_dir / "xgb_raw_v2_seed404.joblib",
            xgb_calibrated_path=p7d_dir / "xgb_cal_v2_seed404.joblib",
            anomaly_pipeline_path=p7d_dir / "anomaly_v2_seed404.joblib",
            feature_names=list(FEATURE_NAMES),
            feature_schema_version="v1.0",
            xgb_threshold=float(frozen_cfg["dev_xgb_threshold_mean"]),
            iso_threshold=float(frozen_cfg["dev_iso_threshold_mean"]),
            iso_score_low=iso_low,
            iso_score_high=iso_high,
            dataset_fingerprint={
                "dataset_type": "synthetic_upi_causal_v2",
                "seed": 404,
                "raw_sha256": "deterministic-generator-v2-seed404",
                "row_count": p7d_results.get("fresh_dataset_stats", {}).get("rows_per_seed_mean", 50000),
            },
            split_metadata={"train_months": [0, 1, 2, 3, 4], "val_months": [5], "test_months": [6, 7]},
            evaluation_metrics={
                "source": "Phase 7D seed404 & 5-seed fresh cohort",
                "summary": {
                    "strict_block_recall": e_sum["hard_block_recall_mean"],
                    "total_intervened_recall": e_sum["intervened_recall_mean"],
                    "false_block_rate": e_sum["false_block_rate_mean"],
                    "legit_intervention_rate": e_sum["total_intervention_rate_mean"],
                    "overall_intervention_rate": e_rec["overall_intervention_rate_all_rows"],
                    "manual_review_rate": e_sum["manual_review_rate_mean"],
                    "step_up_auth_rate": e_rec["authentication_workload_rate"],
                    "simulated_business_cost": e_sum["realized_cost_mean"],
                },
                "calibration": p7d_cal,
                "seed404_reconciled": e_rec,
            },
            known_limitations=[
                "Minimizes simulated cost under fixed/assumed friction weights, but drives ~4.34% legit intervention rate and ~1.06% manual review load.",
                "Not recommended for default deployment unless auth/review ops budget permits higher friction.",
            ],
            root_dir=ROOT,
            status_label="candidate",
        )
    mgr.register_candidate(cand_e_dir, actor="phase7f_setup")

    # Ensure v1.0.0 remains active champion (never auto-promote!)
    assert mgr.active_status()["active_champion_version"] == "v1.0.0"

    # Log champion + candidates into local D-drive MLflow and verify retrieval
    plots_v1 = [ROOT / "artifacts" / "pr_curve.png", ROOT / "artifacts" / "shap_summary.png"]
    plots_v2 = [ROOT / "reports" / "phase7d" / "calibration_curves.png", ROOT / "reports" / "phase7d" / "pareto_frontier.png"]

    mlflow_runs = {
        "v1.0.0": log_bundle_to_mlflow(mgr.bundles_dir / "v1.0.0", plots=plots_v1, root_dir=ROOT),
        cand_d_ver: log_bundle_to_mlflow(cand_d_dir, plots=plots_v2, root_dir=ROOT),
        cand_e_ver: log_bundle_to_mlflow(cand_e_dir, plots=plots_v2, root_dir=ROOT),
    }
    inspected_d = inspect_mlflow_run(mlflow_runs[cand_d_ver]["run_id"], tracking_uri=mlflow_runs[cand_d_ver]["tracking_uri"], root_dir=ROOT)

    mlflow_report: dict[str, Any] = {
        "tracking_uri": mlflow_runs["v1.0.0"]["tracking_uri"],
        "runs": mlflow_runs,
        "verified_inspection_run": inspected_d,
        "active_registry_status": mgr.active_status(),
        "registered_models": mgr.list_models()["models"],
    }
    out_path = ROOT / "reports" / "phase7f" / "mlflow_verification.json"
    out_path.write_text(json.dumps(mlflow_report, indent=2), encoding="utf-8")
    print(json.dumps({"active_champion": mgr.active_status()["active_champion_version"], "mlflow_runs": list(mlflow_runs.keys()), "inspected_status": inspected_d["status"]}, indent=2))


if __name__ == "__main__":
    main()
