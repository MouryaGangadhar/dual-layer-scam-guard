"""Unit tests for Phase 7D decision policies, realistic cost modeling, and context risk."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scam_guard.decision.context import extract_context_indicators, extract_context_single
from scam_guard.decision.cost_model import BusinessCostModel
from scam_guard.decision.policies import (
    LearnedFusionStacker,
    apply_strategy,
    explain_single_decision,
)


def _sample_context_df(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "is_cold_start": [0.0] * n,
            "history_reliability": [1.0] * n,
            "multi_indicator_count": [0.0] * n,
        }
    )


def test_expected_cost_with_imperfect_effectiveness() -> None:
    cm = BusinessCostModel(
        fixed_fraud_loss=500.0,
        step_up_auth_cost=5.0,
        step_up_abandonment_rate=0.05,
        abandonment_penalty=100.0,  # legit step-up cost = 5 + 0.05*100 = 10.0
        step_up_effectiveness=0.50,
        manual_review_cost=25.0,
        manual_review_abandonment_rate=0.0,
        manual_review_effectiveness=0.80,
        false_block_cost=120.0,
    )
    costs = cm.expected_action_costs(np.array([0.20]))
    # APPROVE: 0.2 * 500 = 100.0
    assert np.isclose(costs["APPROVE"][0], 100.0)
    # STEP_UP: 0.8 * 10.0 + 0.2 * (5.0 + 0.5 * 500) = 8.0 + 51.0 = 59.0
    assert np.isclose(costs["STEP_UP_AUTH"][0], 59.0)
    # REVIEW: 0.8 * 25.0 + 0.2 * (25.0 + 0.2 * 500) = 20.0 + 25.0 = 45.0
    assert np.isclose(costs["MANUAL_REVIEW"][0], 45.0)
    # BLOCK: 0.8 * 120.0 = 96.0
    assert np.isclose(costs["HARD_BLOCK"][0], 96.0)

    # Amount-proportional mode
    cm_amt = BusinessCostModel(fraud_loss_mode="amount_proportional", amount_loss_fraction=0.5, min_amount_loss=100.0, max_amount_loss=1000.0)
    assert np.allclose(cm_amt.fraud_exposure(np.array([50.0, 600.0, 5000.0])), [100.0, 300.0, 1000.0])


def test_invalid_probabilities_and_anomaly_scores_raise() -> None:
    cm = BusinessCostModel()
    ctx = _sample_context_df(2)
    with pytest.raises(ValueError):
        apply_strategy("A_xgb_only", np.array([-0.1, 0.5]), np.array([0.2, 0.3]), ctx, {"xgb_threshold": 0.5}, cm)
    with pytest.raises(ValueError):
        apply_strategy("B_iso_only", np.array([0.2, 0.5]), np.array([0.2, 1.2]), ctx, {"iso_threshold": 0.7}, cm)
    with pytest.raises(ValueError):
        apply_strategy("A_xgb_only", np.array([np.nan, 0.5]), np.array([0.2, 0.3]), ctx, {"xgb_threshold": 0.5}, cm)


def test_conservative_additive_reduces_isolated_single_indicator_friction() -> None:
    cm = BusinessCostModel()
    params = {
        "xgb_threshold": 0.55,
        "iso_threshold": 0.65,
        "iso_support_threshold": 0.65,
        "iso_extreme_threshold": 0.85,
        "mild_xgb_floor": 0.08,
        "manual_review_ratio": 0.70,
    }
    # Row 0: isolated travel/device anomaly (multi_indicator=1, very low xgb=0.01, high iso=0.80) -> APPROVE
    # Row 1: corroborated anomaly (multi_indicator=2, low xgb=0.01, extreme iso=0.90) -> STEP_UP_AUTH
    # Row 2: cold start isolated anomaly -> APPROVE
    # Row 3: borderline xgb + iso -> MANUAL_REVIEW
    # Row 4: high xgb -> HARD_BLOCK
    ctx = pd.DataFrame(
        {
            "is_cold_start": [0.0, 0.0, 1.0, 0.0, 0.0],
            "history_reliability": [1.0, 1.0, 0.25, 1.0, 1.0],
            "multi_indicator_count": [1.0, 2.0, 1.0, 2.0, 3.0],
        }
    )
    out = apply_strategy(
        "D_conservative_additive",
        xgb_probs=np.array([0.01, 0.01, 0.01, 0.42, 0.78]),
        iso_scores=np.array([0.80, 0.90, 0.90, 0.72, 0.30]),
        context_df=ctx,
        params=params,
        cost_model=cm,
    )
    assert out["decisions"].tolist() == [
        "APPROVE",
        "STEP_UP_AUTH",
        "APPROVE",
        "MANUAL_REVIEW",
        "HARD_BLOCK",
    ]


def test_cost_sensitive_capacity_constraint_and_determinism() -> None:
    cm = BusinessCostModel()
    # 10 rows in manual review probability range; capacity=0.20 allows at most 2 MANUAL_REVIEW rows
    probs = np.linspace(0.15, 0.22, 10)
    isos = np.full(10, 0.5)
    ctx = _sample_context_df(10)
    params = {"max_manual_review_rate": 0.20, "min_block_prob_floor": 0.40, "max_false_block_budget": 0.20}

    r1 = apply_strategy("E_cost_sensitive", probs, isos, ctx, params, cm)
    r2 = apply_strategy("E_cost_sensitive", probs, isos, ctx, params, cm)
    assert np.array_equal(r1["decisions"], r2["decisions"])
    assert int((r1["decisions"] == "MANUAL_REVIEW").sum()) <= 2
    assert int((r1["decisions"] == "HARD_BLOCK").sum()) == 0  # disallowed below 0.40 floor


def test_cold_start_and_missing_context_handling() -> None:
    payload = {
        "transaction_id": "TX_COLD",
        "account_id": "ACCT_NEW",
        "timestamp": "2025-08-01T12:00:00",
        "amount": 1200.0,
        "channel": "UPI",
        "merchant_category": "groceries",
        "device_id": "DEV_1",
        "ip_country": "IN",
        "avg_amount_30d": 1500.0,
        "tx_count_10m": 0,
        "tx_count_24h": 0,
        "seconds_since_last_tx": 604800.0,
        "account_age_days": 1.0,
        "is_new_device": 0,
        "is_geo_jump": 0,
    }
    ctx = extract_context_single(payload, domain="upi")
    assert ctx["is_cold_start"] == 1.0
    assert ctx["history_reliability"] == 0.25

    # PaySim & BAF domain context extraction should not require UPI fields
    ps_ctx = extract_context_indicators(pd.DataFrame([{"orig_prev_cnt": 0, "log_amt_to_orig_prev_ratio": 0.5, "dest_is_merchant": 0, "log_amount": 9.0}]), domain="paysim")
    assert ps_ctx.loc[0, "is_cold_start"] == 1.0

    baf_ctx = extract_context_indicators(pd.DataFrame([{"prev_address_months_count_is_missing": 1.0, "bank_months_count_is_missing": 1.0, "foreign_request": 0, "device_distinct_emails_8w": 1, "velocity_6h": 2000.0}]), domain="baf")
    assert baf_ctx.loc[0, "is_cold_start"] == 1.0


def test_learned_fusion_stacker_and_decision_explanation() -> None:
    rng = np.random.default_rng(7)
    n = 300
    oof_y = (rng.random(n) < 0.05).astype(int)
    oof_xgb = np.clip(np.where(oof_y == 1, rng.uniform(0.3, 0.9, n), rng.uniform(0.001, 0.15, n)), 0.0, 1.0)
    oof_iso = np.clip(np.where(oof_y == 1, rng.uniform(0.5, 0.95, n), rng.uniform(0.05, 0.65, n)), 0.0, 1.0)
    oof_ctx = _sample_context_df(n)

    stacker = LearnedFusionStacker(meta_type="logistic_regression", random_state=7)
    stacker.fit_oof_and_calibrate(oof_xgb, oof_iso, oof_ctx, oof_y, oof_xgb, oof_iso, oof_ctx, oof_y)
    pred = stacker.predict_proba(oof_xgb[:5], oof_iso[:5], oof_ctx.iloc[:5])
    assert pred.shape == (5,)
    assert np.all((pred >= 0.0) & (pred <= 1.0))

    expl = explain_single_decision(
        strategy="E_cost_sensitive",
        xgb_prob=0.18,
        iso_score=0.78,
        context_indicators={"is_cold_start": 0.0, "history_reliability": 1.0, "multi_indicator_count": 2.0},
        top_shap_drivers=[{"feature": "amount_to_avg_ratio", "feature_value": 3.5, "shap_impact": 1.1, "direction": "INCREASES_RISK"}],
        params={"min_block_prob_floor": 0.35, "iso_support_threshold": 0.65, "anomaly_uplift_scale": 0.12},
        cost_model=BusinessCostModel(),
        model_version="v2.0-exp",
        policy_version="p7d-v1",
        fusion_prob=None,
    )
    d = expl.to_dict()
    assert d["policy_version"] == "p7d-v1"
    assert d["model_version"] == "v2.0-exp"
    assert set(d["action_expected_costs"].keys()) == {"APPROVE", "STEP_UP_AUTH", "MANUAL_REVIEW", "HARD_BLOCK"}
    assert "not causal proof" in d["reason_summary"].lower()
