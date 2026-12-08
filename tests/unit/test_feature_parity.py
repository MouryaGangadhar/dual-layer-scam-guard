"""Unit tests ensuring exact batch-vs-single-row feature engineering parity."""

from __future__ import annotations

import numpy as np

from scam_guard.data.generate_data import generate_chronological_transactions
from scam_guard.features.transformer import FEATURE_NAMES, FeatureTransformer


def test_batch_and_single_row_feature_parity() -> None:
    df = generate_chronological_transactions(n_rows=120, target_fraud_rate=0.02, random_state=123)
    transformer = FeatureTransformer()

    batch_matrix = transformer.transform_dataframe(df)
    assert batch_matrix.shape == (len(df), len(FEATURE_NAMES))
    assert batch_matrix.dtype == np.float64

    for idx in range(min(30, len(df))):
        row_dict = df.iloc[idx].to_dict()
        single_vec = transformer.transform_single(row_dict)
        assert single_vec.shape == (1, len(FEATURE_NAMES))
        assert np.allclose(batch_matrix[idx], single_vec[0], atol=1e-9), (
            f"Mismatch at row {idx}: batch={batch_matrix[idx]} vs single={single_vec[0]}"
        )


def test_unknown_categories_produce_zero_ohe_columns() -> None:
    transformer = FeatureTransformer()
    payload = {
        "timestamp": "2025-06-15T14:30:00",
        "amount": 1500.0,
        "channel": "CRYPTO_UNKNOWN",
        "merchant_category": "unknown_category",
        "ip_country": "IN",
        "avg_amount_30d": 1200.0,
        "tx_count_10m": 1,
        "tx_count_24h": 3,
        "seconds_since_last_tx": 600.0,
        "account_age_days": 90.0,
        "is_new_device": 0,
        "is_geo_jump": 0,
    }
    vec = transformer.transform_single(payload)
    assert vec.shape == (1, len(FEATURE_NAMES))
    assert np.isfinite(vec).all()
    # Channel + merchant OHE columns start at index 14
    assert np.all(vec[0, 14:] == 0.0)
