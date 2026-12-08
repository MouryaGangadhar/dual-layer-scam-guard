"""Dataset schema, integrity, and distribution validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from scam_guard.data.adapters import CANONICAL_COLUMNS


@dataclass
class ValidationReport:
    """Structured validation outcome for transaction datasets."""

    passed: bool
    row_count: int
    fraud_count: int
    fraud_rate: float
    duplicate_transaction_ids: int
    missing_values: dict[str, int]
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    monthly_summary: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_transactions(df: pd.DataFrame) -> ValidationReport:
    """Validate canonical transaction schema, ranges, nulls, and temporal integrity."""
    errors: list[str] = []
    warnings: list[str] = []

    missing_cols = [c for c in CANONICAL_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        return ValidationReport(
            passed=False,
            row_count=len(df),
            fraud_count=0,
            fraud_rate=0.0,
            duplicate_transaction_ids=0,
            missing_values={},
            errors=errors,
        )

    if len(df) == 0:
        errors.append("Dataset is empty.")
        return ValidationReport(
            passed=False,
            row_count=0,
            fraud_count=0,
            fraud_rate=0.0,
            duplicate_transaction_ids=0,
            missing_values={},
            errors=errors,
        )

    missing_values = {col: int(df[col].isna().sum()) for col in CANONICAL_COLUMNS}
    total_missing = sum(missing_values.values())
    if total_missing > 0:
        non_zero = {k: v for k, v in missing_values.items() if v > 0}
        errors.append(f"Dataset contains missing values: {non_zero}")

    dup_count = int(df["transaction_id"].duplicated().sum())
    if dup_count > 0:
        errors.append(f"Found {dup_count} duplicate transaction_id rows.")

    non_negative_cols = [
        "amount",
        "avg_amount_30d",
        "tx_count_10m",
        "tx_count_24h",
        "seconds_since_last_tx",
        "account_age_days",
    ]
    for col in non_negative_cols:
        if (df[col] < 0).any():
            neg_cnt = int((df[col] < 0).sum())
            errors.append(f"Column '{col}' has {neg_cnt} negative values.")

    unique_targets = set(df["is_fraud"].dropna().unique().tolist())
    if not unique_targets.issubset({0, 1}):
        errors.append(f"Target 'is_fraud' contains invalid values: {sorted(unique_targets)}")

    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        try:
            pd.to_datetime(df["timestamp"])
        except Exception as exc:
            errors.append(f"Invalid timestamp format: {exc}")

    fraud_count = int((df["is_fraud"] == 1).sum())
    fraud_rate = float(fraud_count / len(df))
    if fraud_rate < 0.001 or fraud_rate > 0.25:
        warnings.append(f"Unusual fraud rate observed: {fraud_rate:.4%}")

    if not df["month"].is_monotonic_increasing:
        warnings.append("Rows are not sorted chronologically by 'month'; sorting recommended before split.")

    monthly_summary: list[dict[str, Any]] = []
    for month_val, grp in df.groupby("month", sort=True):
        m_fraud = int((grp["is_fraud"] == 1).sum())
        monthly_summary.append(
            {
                "month": int(month_val),
                "count": int(len(grp)),
                "fraud_count": m_fraud,
                "fraud_rate": round(float(m_fraud / len(grp)), 5),
                "mean_amount": round(float(grp["amount"].mean()), 2),
            }
        )

    return ValidationReport(
        passed=len(errors) == 0,
        row_count=int(len(df)),
        fraud_count=fraud_count,
        fraud_rate=fraud_rate,
        duplicate_transaction_ids=dup_count,
        missing_values=missing_values,
        errors=errors,
        warnings=warnings,
        monthly_summary=monthly_summary,
    )
