"""Unit tests for dataset generation, adapters, and data validation."""

from __future__ import annotations

from scam_guard.data.generate_data import generate_chronological_transactions
from scam_guard.data.validate import validate_transactions


def test_generated_dataset_passes_validation() -> None:
    df = generate_chronological_transactions(n_rows=2000, target_fraud_rate=0.015, random_state=42)
    report = validate_transactions(df)

    assert report.passed is True
    assert report.row_count == 2000
    assert report.duplicate_transaction_ids == 0
    assert sum(report.missing_values.values()) == 0
    assert sorted(df["month"].unique().tolist()) == list(range(8))
    assert 0.005 <= report.fraud_rate <= 0.03


def test_validation_catches_negative_amounts_and_missing_values() -> None:
    df = generate_chronological_transactions(n_rows=400, target_fraud_rate=0.02, random_state=7)
    bad = df.copy()
    bad.loc[0, "amount"] = -50.0
    bad.loc[1, "channel"] = None

    report = validate_transactions(bad)
    assert report.passed is False
    assert any("negative values" in err for err in report.errors)
    assert any("missing values" in err for err in report.errors)


def test_validation_handles_empty_dataframe() -> None:
    df = generate_chronological_transactions(n_rows=100, random_state=7).iloc[0:0]
    report = validate_transactions(df)
    assert report.passed is False
    assert any("empty" in err.lower() for err in report.errors)
