"""Phase 7E Step 1: SHA-256 Integrity Manifest (Before) & Phase 7D Reconciliation Audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports" / "phase7e"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_integrity_manifest() -> dict[str, Any]:
    protected_globs = [
        "artifacts/*.joblib",
        "artifacts/*.json",
        "artifacts/*.png",
        "artifacts/benchmarks/**/*",
        "artifacts/experiments/**/*",
        "data/scam_guard.db",
        "data/raw/transactions.parquet",
    ]
    files: dict[str, dict[str, Any]] = {}
    for pattern in protected_globs:
        for p in sorted(ROOT.glob(pattern)):
            if p.is_file():
                rel = p.relative_to(ROOT).as_posix()
                files[rel] = {
                    "size_bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
    return {"file_count": len(files), "files": files}


def reconcile_phase7d() -> dict[str, Any]:
    p7d = json.load((ROOT / "reports" / "phase7d" / "phase7d_results.json").open("r", encoding="utf-8"))
    bench = json.load((ROOT / "reports" / "phase7d" / "performance_benchmarks.json").open("r", encoding="utf-8"))

    # Inspect Seed 404 exact action counts & denominators
    s404 = p7d["fresh_final_evaluation"]["404"]
    action_summary = {}
    for strat, vals in s404.items():
        acts = vals["action_breakdown"]
        n_total = vals["rows"]
        n_fraud = vals["fraud_count"]
        n_legit = vals["legit_count"]
        tot_interv_all = n_total - acts["APPROVE"]["total"]
        legit_interv = n_legit - acts["APPROVE"]["confirmed_legit"]
        action_summary[strat] = {
            "rows": n_total,
            "fraud_count": n_fraud,
            "legit_count": n_legit,
            "actions": acts,
            "reported_total_intervention_rate_is_legit_only": round(legit_interv / n_legit, 5),
            "matches_total_intervention_rate_field": round(legit_interv / n_legit, 5) == vals["total_intervention_rate"],
            "overall_intervention_rate_all_rows": round(tot_interv_all / n_total, 5),
            "fraud_intervention_recall": vals["intervened_recall"],
            "hard_block_recall": vals["hard_block_recall"],
            "false_block_rate": vals["false_block_rate"],
            "authentication_workload_rate": round(acts["STEP_UP_AUTH"]["total"] / n_total, 5),
            "manual_review_workload_rate": round(acts["MANUAL_REVIEW"]["total"] / n_total, 5),
        }

    # Inspect IsolationForest n_jobs & estimator difference between Phase 2 vs Phase 7D Seed 404
    anom_p2 = joblib.load(ROOT / "artifacts" / "anomaly_pipeline.joblib")
    anom_p7d = joblib.load(ROOT / "artifacts" / "experiments" / "phase7d" / "anomaly_v2_seed404.joblib")
    p2_iso = anom_p2.named_steps["isoforest"]
    p7d_iso = anom_p7d.named_steps["isoforest"]

    # Check Phase 7D candidate bundle files
    cand_dir = ROOT / "artifacts" / "experiments" / "phase7d"
    cand_files = sorted(p.name for p in cand_dir.iterdir() if p.is_file())

    return {
        "totint_definition": "In experiments_7d.py, total_intervention_rate = fp_int / legit_count (legitimate-only intervention rate), distinct from overall_intervention_rate = (total - approve) / total_rows.",
        "seed404_reconciled_metrics": action_summary,
        "latency_discrepancy_root_cause": {
            "inprocess_median_ms": bench["single_transaction_inprocess_ms"]["total_end_to_end_inprocess"]["median_ms"],
            "api_testclient_median_ms": bench["api_testclient_end_to_end_ms"]["median_ms"],
            "phase2_model_used_by_api": {
                "steps": list(anom_p2.named_steps.keys()),
                "n_estimators": int(p2_iso.n_estimators),
                "n_jobs": p2_iso.n_jobs,
                "uses_context_dataframe": False,
                "uses_cost_policy": False,
            },
            "phase7d_model_used_by_inprocess": {
                "steps": list(anom_p7d.named_steps.keys()),
                "n_estimators": int(p7d_iso.n_estimators),
                "n_jobs": p7d_iso.n_jobs,
                "isolation_forest_median_ms": bench["single_transaction_inprocess_ms"]["isolation_forest_norm"]["median_ms"],
                "context_and_fusion_median_ms": bench["single_transaction_inprocess_ms"]["fusion_and_cost_context"]["median_ms"],
            },
        },
        "candidate_bundle_files": cand_files,
        "candidate_bundle_note": "Candidate dir contains xgb_raw, xgb_cal, anomaly, learned_fusion, and frozen_policy_config.json; FeatureTransformer is stateless in code, while iso normalization bounds (score_low/score_high) were computed per run rather than persisted inside a standalone v2 feature_metadata.json (to be packaged in Phase 7F).",
    }


def main() -> None:
    manifest = build_integrity_manifest()
    with (OUT_DIR / "integrity_before.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    rec = reconcile_phase7d()
    with (OUT_DIR / "phase7d_reconciliation.json").open("w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2)

    print(f"Protected files hashed: {manifest['file_count']}")
    print("Phase 7D latency root cause:", json.dumps(rec["latency_discrepancy_root_cause"], indent=2))
    print("Seed 404 D_conservative_additive:", json.dumps(rec["seed404_reconciled_metrics"]["D_conservative_additive"], indent=2))


if __name__ == "__main__":
    main()
