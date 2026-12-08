"""Phase 7D Section 2: Read-only audit of Phase 7C methodology and failure causes."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from scam_guard.features.transformer import FEATURE_NAMES, FeatureTransformer
from scam_guard.inference.fusion import fuse_batch
from scam_guard.training.train_anomaly import normalize_anomaly_scores

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p7c = json.load((ROOT / "reports" / "phase7c" / "phase7c_results.json").open("r", encoding="utf-8"))
    df101 = pd.read_parquet(ROOT / "data" / "synthetic_v2" / "seed_101" / "transactions_v2.parquet")
    chg101 = pd.read_parquet(ROOT / "data" / "synthetic_v2" / "seed_101" / "legit_challenge.parquet")

    # 1. Check simultaneous timestamps for the same account_id in v2
    dup_acct_ts = int(df101.duplicated(subset=["account_id", "timestamp"]).sum())

    # 2. Check why expensive_electronics had high false blocks across seeds & inspect SHAP drivers on seed 101
    xgb_raw = joblib.load(ROOT / "artifacts" / "experiments" / "phase7c" / "xgb_raw_v2_seed101.joblib")
    xgb_cal = joblib.load(ROOT / "artifacts" / "experiments" / "phase7c" / "xgb_cal_v2_seed101.joblib")
    anom = joblib.load(ROOT / "artifacts" / "experiments" / "phase7c" / "anomaly_v2_seed101.joblib")

    transformer = FeatureTransformer()
    # Recompute seed 101 thresholds exactly as in experiments_7c
    cal_df = df101[df101["month"] == 4]
    thr_df = df101[df101["month"] == 5]
    X_cal = transformer.transform_dataframe(cal_df)
    y_cal = cal_df["is_fraud"].to_numpy()
    X_thr = transformer.transform_dataframe(thr_df)
    y_thr = thr_df["is_fraud"].to_numpy()

    from scam_guard.training.evaluate import select_threshold_for_fpr
    xgb_thr = select_threshold_for_fpr(y_thr, xgb_cal.predict_proba(X_thr)[:, 1], target_fpr=0.015)

    cal_raw = -anom.decision_function(X_cal)
    s_low = float(np.quantile(cal_raw[y_cal == 0], 0.05))
    s_high = float(np.quantile(cal_raw[y_cal == 0], 0.995))
    thr_iso = normalize_anomaly_scores(-anom.decision_function(X_thr), s_low, s_high)
    iso_thr = float(np.quantile(thr_iso[y_thr == 0], 0.98))

    # Inspect SHAP drivers on challenged scenarios in seed 101
    explainer = shap.TreeExplainer(xgb_raw)
    scenario_drivers = {}
    for scen in ["expensive_electronics", "new_mobile_device", "international_or_interstate_travel", "cold_start_new_customer"]:
        sub = chg101[chg101["scenario"] == scen].reset_index(drop=True)
        Xs = transformer.transform_dataframe(sub)
        xp = xgb_cal.predict_proba(Xs)[:, 1]
        isc = normalize_anomaly_scores(-anom.decision_function(Xs), s_low, s_high)
        fused = fuse_batch(xp, isc, xgb_thr, iso_thr)
        flagged_idx = np.where(fused["decisions"] != "APPROVE")[0]
        if len(flagged_idx) > 0:
            sv = explainer.shap_values(Xs[flagged_idx[:50]])
            if isinstance(sv, list):
                sv = sv[1]
            mean_sv = np.mean(sv, axis=0)
            top_pos = sorted(zip(FEATURE_NAMES, mean_sv), key=lambda z: z[1], reverse=True)[:5]
        else:
            top_pos = []
        scenario_drivers[scen] = {
            "total": len(sub),
            "xgb_flagged": int(fused["xgb_flagged"].sum()),
            "iso_flagged": int(fused["iso_flagged"].sum()),
            "mean_xgb_prob": round(float(xp.mean()), 4),
            "mean_iso_score": round(float(isc.mean()), 4),
            "top_positive_shap_pushers": [(f, round(float(v), 4)) for f, v in top_pos],
        }

    # Check per-seed variation of expensive_electronics across challenge_runs
    elec_per_seed = {
        r["seed"]: r["scenarios"]["expensive_electronics"]
        for r in p7c["challenge_runs"]
    }
    newdev_per_seed = {
        r["seed"]: r["scenarios"]["new_mobile_device"]
        for r in p7c["challenge_runs"]
    }

    audit = {
        "simultaneous_account_timestamps_in_seed101": dup_acct_ts,
        "seed101_xgb_threshold": round(xgb_thr, 5),
        "seed101_iso_threshold": round(iso_thr, 5),
        "expensive_electronics_per_seed": elec_per_seed,
        "new_mobile_device_per_seed": newdev_per_seed,
        "scenario_shap_and_layer_breakdown_seed101": scenario_drivers,
    }
    out_dir = ROOT / "reports" / "phase7d"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "phase7c_audit.json").open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
