"""Unit tests verifying Phase 7E evidence-based drift & layer-disagreement monitoring."""

from __future__ import annotations

import numpy as np

from scam_guard.data.generate_data import generate_chronological_transactions
from scam_guard.monitoring.drift_job import evaluate_drift_dataframes


def test_drift_detector_healthy_on_in_distribution_slice() -> None:
    df = generate_chronological_transactions(n_rows=1200, target_fraud_rate=0.012, random_state=42)
    ref = df.iloc[:600].copy()
    cur = df.iloc[600:900].copy()

    res = evaluate_drift_dataframes(
        reference_df=ref,
        current_df=cur,
        disagreement_flags=np.zeros(len(cur), dtype=bool),
        generate_html=False,
    )
    assert res["status"] == "HEALTHY"
    assert res["dataset_drift_detected"] is False
    assert res["layer_disagreement_rate"] == 0.0
    assert res["retraining_recommendation"]["recommended"] is False


def test_drift_detector_flags_data_drift_detected_on_shifted_distribution_without_auto_retrain() -> None:
    df = generate_chronological_transactions(n_rows=1000, target_fraud_rate=0.012, random_state=42)
    ref = df.iloc[:500].copy()
    cur = df.iloc[500:].copy()

    # Inject strong macro covariate shift across numeric and categorical columns
    cur["amount"] = cur["amount"] * 4.5
    cur["avg_amount_30d"] = cur["avg_amount_30d"] * 3.5
    cur["tx_count_24h"] = cur["tx_count_24h"] + 12
    cur["channel"] = "WALLET"
    cur["merchant_category"] = "jewelry"

    res = evaluate_drift_dataframes(
        reference_df=ref,
        current_df=cur,
        disagreement_flags=np.zeros(len(cur), dtype=bool),
        generate_html=False,
    )
    assert res["dataset_drift_detected"] is True
    assert res["status"] == "DATA_DRIFT_DETECTED"
    assert res["drifted_features_count"] >= 4
    assert "amount" in res["drifted_features"]
    assert "channel" in res["drifted_features"]
    assert res["retraining_recommendation"]["auto_retrain_enabled"] is False


def test_drift_detector_fires_disagreement_alert_on_layer_disagreement_spike() -> None:
    df = generate_chronological_transactions(n_rows=600, target_fraud_rate=0.012, random_state=42)
    ref = df.iloc[:300].copy()
    cur = df.iloc[300:].copy()

    disagreements = np.zeros(len(cur), dtype=bool)
    disagreements[:60] = True  # 20% layer disagreement -> exceeds 12% critical threshold

    res = evaluate_drift_dataframes(
        reference_df=ref,
        current_df=cur,
        disagreement_flags=disagreements,
        generate_html=False,
    )
    assert res["layer_disagreement_rate"] >= 0.12
    assert res["status"] == "DISAGREEMENT_ALERT"
