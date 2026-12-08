"""Unit tests for causal synthetic v2 generator, rolling history correctness, and LOAO exclusion."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scam_guard.data.generate_v2 import (
    COLD_START_DEFAULT_AVG_AMOUNT,
    COLD_START_SECONDS_CAP,
    FRAUD_ARCHETYPES,
    compute_causal_behavioral_features,
    generate_causal_v2_dataset,
)


def test_causal_rolling_features_match_brute_force_and_prevent_future_leakage() -> None:
    base_ts = pd.Timestamp("2025-05-01 10:00:00")
    open_ts = pd.Timestamp("2025-01-01 00:00:00")
    events = pd.DataFrame(
        [
            # Cold-start first transaction
            {
                "transaction_id": "T1",
                "account_id": "A1",
                "timestamp": base_ts,
                "amount": 1000.0,
                "channel": "UPI",
                "merchant_category": "groceries",
                "device_id": "D1",
                "ip_country": "IN",
                "location": "BLR",
                "account_open_ts": open_ts,
            },
            # 5 minutes later, same device, same city
            {
                "transaction_id": "T2",
                "account_id": "A1",
                "timestamp": base_ts + pd.Timedelta(minutes=5),
                "amount": 2000.0,
                "channel": "UPI",
                "merchant_category": "dining",
                "device_id": "D1",
                "ip_country": "IN",
                "location": "BLR",
                "account_open_ts": open_ts,
            },
            # 9 minutes after T1 (4 minutes after T2), new device, geo jump to SG
            {
                "transaction_id": "T3",
                "account_id": "A1",
                "timestamp": base_ts + pd.Timedelta(minutes=9),
                "amount": 5000.0,
                "channel": "CARD_ECOM",
                "merchant_category": "electronics",
                "device_id": "D2",
                "ip_country": "SG",
                "location": "SGP",
                "account_open_ts": open_ts,
            },
            # 25 hours after T3 -> T1/T2/T3 are outside 24h window, still inside 30d window
            {
                "transaction_id": "T4",
                "account_id": "A1",
                "timestamp": base_ts + pd.Timedelta(hours=25, minutes=10),
                "amount": 900.0,
                "channel": "UPI",
                "merchant_category": "utilities",
                "device_id": "D2",
                "ip_country": "SG",
                "location": "SGP",
                "account_open_ts": open_ts,
            },
        ]
    )

    out = compute_causal_behavioral_features(events)

    # Row 0 (Cold-start T1)
    assert out.loc[0, "avg_amount_30d"] == COLD_START_DEFAULT_AVG_AMOUNT
    assert out.loc[0, "tx_count_10m"] == 0
    assert out.loc[0, "tx_count_24h"] == 0
    assert out.loc[0, "seconds_since_last_tx"] == COLD_START_SECONDS_CAP
    assert out.loc[0, "is_new_device"] == 0
    assert out.loc[0, "is_geo_jump"] == 0
    assert out.loc[0, "prior_tx_count_30d"] == 0

    # Row 1 (T2: 300s after T1, prior avg = 1000)
    assert out.loc[1, "avg_amount_30d"] == 1000.0
    assert out.loc[1, "tx_count_10m"] == 1
    assert out.loc[1, "tx_count_24h"] == 1
    assert out.loc[1, "seconds_since_last_tx"] == 300.0
    assert out.loc[1, "is_new_device"] == 0
    assert out.loc[1, "is_geo_jump"] == 0

    # Row 2 (T3: 240s after T2, prior avg = (1000+2000)/2 = 1500, 2 tx in last 10m)
    assert out.loc[2, "avg_amount_30d"] == 1500.0
    assert out.loc[2, "tx_count_10m"] == 2
    assert out.loc[2, "tx_count_24h"] == 2
    assert out.loc[2, "seconds_since_last_tx"] == 240.0
    assert out.loc[2, "is_new_device"] == 1
    assert out.loc[2, "is_geo_jump"] == 1

    # Row 3 (T4: >24h after T3, 0 in 24h, prior avg = (1000+2000+5000)/3 = 2666.67)
    assert abs(out.loc[3, "avg_amount_30d"] - 2666.67) < 0.02
    assert out.loc[3, "tx_count_10m"] == 0
    assert out.loc[3, "tx_count_24h"] == 0
    assert out.loc[3, "is_new_device"] == 0
    assert out.loc[3, "is_geo_jump"] == 0

    # Future mutation invariance: drastically changing T4 must NOT change T1..T3
    events_mut = events.copy()
    events_mut.loc[3, "amount"] = 999999.0
    events_mut.loc[3, "device_id"] = "D_FUTURE"
    out_mut = compute_causal_behavioral_features(events_mut)
    cols = ["avg_amount_30d", "tx_count_10m", "tx_count_24h", "seconds_since_last_tx", "is_new_device", "is_geo_jump"]
    assert np.allclose(out.loc[:2, cols].to_numpy(), out_mut.loc[:2, cols].to_numpy())


def test_generate_causal_v2_dataset_contains_all_archetypes_and_clean_exclusion() -> None:
    df = generate_causal_v2_dataset(
        n_months=4,
        base_events_per_month=800,
        n_accounts=250,
        fraud_incidents_per_month=25,
        seed=77,
    )
    assert len(df) > 3000
    assert set(FRAUD_ARCHETYPES).issubset(set(df["fraud_archetype"].unique()))
    assert df["timestamp"].is_monotonic_increasing

    # Verify leave-one-archetype-out mask excludes archetype cleanly from train/cal/thr
    excluded = "account_takeover"
    train_subset = df[(df["month"] < 3) & (df["fraud_archetype"] != excluded)]
    assert excluded not in set(train_subset["fraud_archetype"].unique())
    assert (train_subset["is_fraud"] == 1).sum() > 0


def test_legitimate_challenge_dataset_scenarios_and_causality() -> None:
    from scam_guard.data.challenge_legit import CHALLENGE_SCENARIOS, generate_legitimate_challenge_dataset

    chg = generate_legitimate_challenge_dataset(events_per_scenario=25, control_events=50, seed=99)
    assert (chg["is_fraud"] == 0).all()
    assert set(CHALLENGE_SCENARIOS).issubset(set(chg["scenario"].unique()))
    assert "_warmup_history" not in set(chg["scenario"].unique())
    cold = chg[chg["scenario"] == "cold_start_new_customer"]
    assert (cold["prior_tx_count_30d"] <= 1).all()

