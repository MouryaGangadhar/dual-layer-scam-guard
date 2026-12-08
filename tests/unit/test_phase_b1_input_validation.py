"""Targeted Phase B1 unit tests for transaction input validation, unseen categories, and direct engine parity."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from scam_guard.api.schemas import TransactionRequest
from scam_guard.features.transformer import FEATURE_NAMES, FeatureTransformer
from scam_guard.inference.engine import DualLayerInferenceEngine
from scam_guard.simulation import generate_simulation_batch


def _valid_tx(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "transaction_id": "TX_B1_001",
        "account_id": "ACCT_B1_001",
        "timestamp": "2025-07-01T14:22:00Z",
        "amount": 1850.0,
        "channel": "UPI",
        "merchant_category": "groceries",
        "device_id": "DEV_B1_001",
        "ip_country": "IN",
        "avg_amount_30d": 1500.0,
        "tx_count_10m": 0,
        "tx_count_24h": 2,
        "seconds_since_last_tx": 7200.0,
        "account_age_days": 450.0,
        "is_new_device": 0,
        "is_geo_jump": 0,
    }
    base.update(overrides)
    return base


def test_valid_normal_suspicious_and_zero_baseline_transactions_accepted() -> None:
    normal = TransactionRequest.model_validate(_valid_tx())
    assert normal.ip_country == "IN"
    assert normal.traffic_mode == "live"

    suspicious = TransactionRequest.model_validate(
        _valid_tx(
            transaction_id="TX_B1_SUSP",
            amount=85000.0,
            avg_amount_30d=0.0,
            tx_count_10m=0,
            tx_count_24h=0,
            seconds_since_last_tx=0.0,
            account_age_days=0.0,
            is_new_device=1,
            is_geo_jump=1,
            ip_country="sg",
            location="UNKNOWN",
        )
    )
    assert suspicious.ip_country == "SG"
    assert suspicious.avg_amount_30d == 0.0
    assert suspicious.account_age_days == 0.0

    # Legitimate text containing 'string' as substring is NOT blocked indiscriminately
    with_substring = TransactionRequest.model_validate(
        _valid_tx(
            transaction_id="TX_STRING_001",
            account_id="ACCT_STRING_1",
            device_id="DEV_STRING_9",
            merchant_category="string_instruments",
            location="StringTown",
        )
    )
    assert with_substring.transaction_id == "TX_STRING_001"
    assert with_substring.merchant_category == "string_instruments"

    # Existing dataset semantics where tx_count_10m > tx_count_24h remain supported
    legacy_counts = TransactionRequest.model_validate(_valid_tx(tx_count_10m=3, tx_count_24h=1))
    assert legacy_counts.tx_count_10m == 3


@pytest.mark.parametrize(
    "overrides",
    [
        {"transaction_id": ""},
        {"transaction_id": "   "},
        {"account_id": ""},
        {"account_id": "   "},
        {"device_id": ""},
        {"device_id": "   "},
        {"channel": "   "},
        {"merchant_category": "   "},
        {"location": "   "},
        {"traffic_mode": "   "},
        {"transaction_id": "string"},
        {"transaction_id": "STRING"},
        {"account_id": "string"},
        {"device_id": "string"},
        {"channel": "string"},
        {"merchant_category": "string"},
        {"location": "string"},
        {"traffic_mode": "string"},
        {"transaction_id": "TX\n001"},
        {"transaction_id": "---"},
        {"channel": "???"},
        {"amount": 0.0},
        {"amount": -10.0},
        {"amount": math.nan},
        {"amount": math.inf},
        {"avg_amount_30d": -1.0},
        {"avg_amount_30d": math.nan},
        {"seconds_since_last_tx": -0.5},
        {"seconds_since_last_tx": math.inf},
        {"account_age_days": -1.0},
        {"tx_count_10m": -1},
        {"tx_count_10m": 1.5},
        {"tx_count_24h": -1},
        {"is_new_device": 2},
        {"is_new_device": -1},
        {"is_new_device": True},
        {"is_geo_jump": False},
        {"amount": True},
        {"ip_country": "123"},
        {"ip_country": "INDIA"},
        {"ip_country": "U1"},
        {"ip_country": "string"},
        {"timestamp": "not-a-timestamp"},
        {"timestamp": 12345},
        {"timestamp": True},
        {"traffic_mode": "unknown_mode"},
        {"late_event_policy": "drop"},
    ],
)
def test_invalid_inputs_placeholders_and_malformed_fields_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        TransactionRequest.model_validate(_valid_tx(**overrides))


def test_genuine_unseen_categorical_values_accepted_and_preserve_frozen_schema() -> None:
    req = TransactionRequest.model_validate(
        _valid_tx(
            channel="BNPL",
            merchant_category="healthcare",
            device_id="DEV_PIXEL_9_PRO",
            location="Reykjavik",
        )
    )
    assert req.channel == "BNPL"
    assert req.merchant_category == "healthcare"
    assert req.device_id == "DEV_PIXEL_9_PRO"

    transformer = FeatureTransformer()
    vec = transformer.transform_single(req.model_dump())
    assert vec.shape == (1, len(FEATURE_NAMES))
    assert np.isfinite(vec).all()
    # Unseen channel & merchant produce all-zero OHE columns without expanding frozen schema
    assert np.all(vec[0, 14:] == 0.0)


def test_direct_python_engine_enforces_validation_and_preserves_unseen_categories() -> None:
    engine = DualLayerInferenceEngine.from_artifacts()

    unseen = _valid_tx(
        transaction_id="TX_UNSEEN_PY_1",
        channel="CRYPTO_RAIL",
        merchant_category="cloud_services",
        device_id="DEV_UNSEEN_99",
    )
    res = engine.score_transaction(unseen)
    assert res["model_version"] == "v1.0.0"
    assert res["decision"] in {"APPROVE", "STEP_UP_AUTH", "MANUAL_REVIEW", "HARD_BLOCK"}

    # Direct Python calls must reject placeholder, NaN, negative, or invalid country inputs before scoring
    for bad in (
        _valid_tx(transaction_id="string"),
        _valid_tx(amount=-50.0),
        _valid_tx(amount=math.nan),
        _valid_tx(ip_country="123"),
        _valid_tx(channel="string"),
    ):
        with pytest.raises(ValueError, match="Invalid transaction payload"):
            engine.score_transaction(bad)

    with pytest.raises(ValueError, match="Invalid transaction payload"):
        engine.score_batch_transactions([_valid_tx(transaction_id="TX_OK_B"), _valid_tx(device_id="   ")])


def test_simulation_generator_remains_schema_compatible() -> None:
    for mode in ("normal", "zero_day", "drift"):
        batch = generate_simulation_batch(mode=mode, count=15, seed=123)
        assert len(batch) == 15
        for item in batch:
            req = TransactionRequest.model_validate(item)
            assert req.traffic_mode == f"sim_{mode}" if mode != "normal" else "sim_normal"
