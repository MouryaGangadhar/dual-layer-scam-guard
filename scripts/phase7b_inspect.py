"""Phase 7B integrity, schema, temporal distribution, and adapter compatibility audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scam_guard.data.adapters import BAFDatasetAdapter, PaySimAdapter
from scam_guard.data.validate import validate_transactions

ROOT = Path(__file__).resolve().parents[1]
PAYSIM_PATH = ROOT / "data" / "raw" / "paysim" / "PS_20174392719_1491204439457_log.csv"
BAF_PATH = ROOT / "data" / "raw" / "baf" / "Base.csv"
OUT_DIR = ROOT / "reports" / "phase7b"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def inspect_paysim() -> dict:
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
    df = pd.read_csv(PAYSIM_PATH, dtype=dtypes)
    n_rows = len(df)
    fraud_cnt = int((df["isFraud"] == 1).sum())
    flagged_cnt = int((df["isFlaggedFraud"] == 1).sum())
    nulls = {c: int(df[c].isna().sum()) for c in df.columns}

    type_breakdown = {}
    for t, grp in df.groupby("type", observed=True):
        f_c = int((grp["isFraud"] == 1).sum())
        type_breakdown[str(t)] = {
            "count": int(len(grp)),
            "fraud_count": f_c,
            "fraud_rate": round(f_c / max(len(grp), 1), 6),
        }

    # Audit PaySim balance quirks & post-tx leakage
    fraud_df = df[df["isFraud"] == 1]
    legit_df = df[df["isFraud"] == 0]

    # Pre-tx balance consistency: oldbalanceOrg - amount vs newbalanceOrig
    # In PaySim, fraudsters almost always empty oldbalanceOrg -> newbalanceOrig == 0.0
    fraud_zero_new_orig = float((fraud_df["newbalanceOrig"] == 0.0).mean())
    legit_zero_new_orig = float((legit_df["newbalanceOrig"] == 0.0).mean())

    # Also check how often oldbalanceOrg == amount in fraud vs legit!
    fraud_exact_drain = float((np.abs(fraud_df["oldbalanceOrg"] - fraud_df["amount"]) < 1e-2).mean())
    legit_exact_drain = float((np.abs(legit_df["oldbalanceOrg"] - legit_df["amount"]) < 1e-2).mean())

    # Check dest prefix M (merchant) vs C (customer)
    fraud_dest_m = float(fraud_df["nameDest"].str.startswith("M").mean())
    legit_dest_m = float(legit_df["nameDest"].str.startswith("M").mean())

    # Check step distribution (1..743 hours ~ 31 days)
    step_min, step_max = int(df["step"].min()), int(df["step"].max())
    # Split into chronological thirds or step buckets: Train <= 450, Val 451..580, Test > 580
    train_m = df["step"] <= 450
    val_m = (df["step"] > 450) & (df["step"] <= 580)
    test_m = df["step"] > 580

    # Test existing PaySimAdapter on a 50k chronological slice
    tmp_slice = OUT_DIR / "_tmp_paysim_50k.csv"
    df.head(50_000).to_csv(tmp_slice, index=False)
    try:
        adapted = PaySimAdapter().load(tmp_slice)
        val_rep = validate_transactions(adapted)
        adapter_ok = val_rep.passed
        adapter_errors = val_rep.errors
    finally:
        tmp_slice.unlink(missing_ok=True)

    return {
        "path": str(PAYSIM_PATH),
        "rows": n_rows,
        "columns": list(df.columns),
        "fraud_count": fraud_cnt,
        "fraud_rate": round(fraud_cnt / n_rows, 6),
        "isFlaggedFraud_count": flagged_cnt,
        "nulls": nulls,
        "step_range": [step_min, step_max],
        "chronological_split_preview": {
            "train_step_le_450": {"rows": int(train_m.sum()), "fraud": int(df.loc[train_m, "isFraud"].sum())},
            "val_step_451_580": {"rows": int(val_m.sum()), "fraud": int(df.loc[val_m, "isFraud"].sum())},
            "test_step_gt_580": {"rows": int(test_m.sum()), "fraud": int(df.loc[test_m, "isFraud"].sum())},
        },
        "type_breakdown": type_breakdown,
        "leakage_audit_signals": {
            "fraud_newbalanceOrig_eq_0_rate": round(fraud_zero_new_orig, 4),
            "legit_newbalanceOrig_eq_0_rate": round(legit_zero_new_orig, 4),
            "fraud_oldbalanceOrg_eq_amount_rate": round(fraud_exact_drain, 4),
            "legit_oldbalanceOrg_eq_amount_rate": round(legit_exact_drain, 4),
            "fraud_dest_merchant_M_rate": round(fraud_dest_m, 4),
            "legit_dest_merchant_M_rate": round(legit_dest_m, 4),
        },
        "existing_adapter_compatible": adapter_ok,
        "existing_adapter_errors": adapter_errors,
    }


def inspect_baf() -> dict:
    df = pd.read_csv(BAF_PATH)
    n_rows = len(df)
    fraud_cnt = int((df["fraud_bool"] == 1).sum())
    nulls = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().sum() > 0}

    # BAF encodes missing numeric values as -1
    neg1_counts = {
        c: round(float((df[c] == -1).mean()), 4)
        for c in df.select_dtypes(include=[np.number]).columns
        if (df[c] == -1).any()
    }

    monthly = []
    for m, grp in df.groupby("month", sort=True):
        fc = int((grp["fraud_bool"] == 1).sum())
        monthly.append({"month": int(m), "rows": int(len(grp)), "fraud": fc, "fraud_rate": round(fc / len(grp), 5)})

    # Test existing BAFDatasetAdapter on first 50k rows
    tmp_slice = OUT_DIR / "_tmp_baf_50k.csv"
    df.head(50_000).to_csv(tmp_slice, index=False)
    try:
        adapted = BAFDatasetAdapter().load(tmp_slice)
        val_rep = validate_transactions(adapted)
        adapter_ok = val_rep.passed
        adapter_errors = val_rep.errors
    finally:
        tmp_slice.unlink(missing_ok=True)

    return {
        "path": str(BAF_PATH),
        "rows": n_rows,
        "columns": list(df.columns),
        "fraud_count": fraud_cnt,
        "fraud_rate": round(fraud_cnt / n_rows, 6),
        "nan_nulls": nulls,
        "sentinel_minus_1_rates": neg1_counts,
        "monthly_breakdown": monthly,
        "existing_adapter_compatible": adapter_ok,
        "existing_adapter_errors": adapter_errors,
    }


def main() -> None:
    paysim_info = inspect_paysim()
    baf_info = inspect_baf()
    out = {"paysim": paysim_info, "baf_base": baf_info}
    with (OUT_DIR / "dataset_inspection.json").open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
