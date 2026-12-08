"""Exhaustive unit tests for the 4-Quadrant Risk Fusion Engine."""

from __future__ import annotations

import numpy as np

from scam_guard.inference.fusion import evaluate_fusion, fuse_batch


def test_quadrant_high_xgb_high_iso_blocks() -> None:
    res = evaluate_fusion(
        xgb_prob=0.91,
        iso_score=0.88,
        xgb_threshold=0.75,
        iso_threshold=0.70,
    )
    assert res.quadrant == "HIGH_XGB_HIGH_ISO"
    assert res.decision == "HARD_BLOCK"
    assert res.xgb_risk_category == "HIGH"
    assert res.xgb_flagged is True
    assert res.iso_flagged is True
    assert res.layer_disagreement is False


def test_quadrant_high_xgb_low_iso_blocks() -> None:
    res = evaluate_fusion(
        xgb_prob=0.82,
        iso_score=0.35,
        xgb_threshold=0.75,
        iso_threshold=0.70,
    )
    assert res.quadrant == "HIGH_XGB_LOW_ISO"
    assert res.decision == "HARD_BLOCK"
    assert res.xgb_flagged is True
    assert res.iso_flagged is False
    assert res.layer_disagreement is False


def test_quadrant_low_xgb_high_iso_triggers_step_up_and_disagreement() -> None:
    res = evaluate_fusion(
        xgb_prob=0.18,
        iso_score=0.85,
        xgb_threshold=0.75,
        iso_threshold=0.70,
        manual_review_ratio=0.70,
    )
    assert res.quadrant == "LOW_XGB_HIGH_ISO"
    assert res.decision == "STEP_UP_AUTH"
    assert res.xgb_risk_category == "LOW"
    assert res.xgb_flagged is False
    assert res.iso_flagged is True
    assert res.layer_disagreement is True


def test_quadrant_borderline_xgb_high_iso_triggers_manual_review() -> None:
    # borderline floor = 0.75 * 0.70 = 0.525; 0.60 is in [0.525, 0.75)
    res = evaluate_fusion(
        xgb_prob=0.60,
        iso_score=0.82,
        xgb_threshold=0.75,
        iso_threshold=0.70,
        manual_review_ratio=0.70,
    )
    assert res.quadrant == "LOW_XGB_HIGH_ISO"
    assert res.decision == "MANUAL_REVIEW"
    assert res.xgb_risk_category == "MEDIUM"
    assert res.layer_disagreement is True


def test_quadrant_low_xgb_low_iso_approves() -> None:
    res = evaluate_fusion(
        xgb_prob=0.04,
        iso_score=0.22,
        xgb_threshold=0.75,
        iso_threshold=0.70,
    )
    assert res.quadrant == "LOW_XGB_LOW_ISO"
    assert res.decision == "APPROVE"
    assert res.xgb_risk_category == "LOW"
    assert res.layer_disagreement is False


def test_fuse_batch_matches_single_evaluations() -> None:
    xgb_probs = np.array([0.92, 0.80, 0.15, 0.62, 0.05])
    iso_scores = np.array([0.85, 0.25, 0.88, 0.80, 0.10])
    out = fuse_batch(xgb_probs, iso_scores, xgb_threshold=0.75, iso_threshold=0.70)
    assert out["decisions"].tolist() == [
        "HARD_BLOCK",
        "HARD_BLOCK",
        "STEP_UP_AUTH",
        "MANUAL_REVIEW",
        "APPROVE",
    ]
    assert out["disagreements"].tolist() == [False, False, True, True, False]
