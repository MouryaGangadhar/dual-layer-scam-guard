"""4-Quadrant Risk Fusion Engine combining Layer 1 (XGBoost) and Layer 2 (Isolation Forest)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FusionResult:
    """Explainable hybrid decision output."""

    decision: str
    quadrant: str
    xgb_risk_category: str
    xgb_flagged: bool
    iso_flagged: bool
    layer_disagreement: bool
    reason_summary: str


def evaluate_fusion(
    xgb_prob: float,
    iso_score: float,
    xgb_threshold: float,
    iso_threshold: float,
    manual_review_ratio: float = 0.70,
    decision_map: dict[str, str] | None = None,
) -> FusionResult:
    """Combine independent Layer 1 & Layer 2 signals into a reproducible hybrid decision."""
    dmap = decision_map or {
        "high_xgb_high_iso": "HARD_BLOCK",
        "high_xgb_low_iso": "HARD_BLOCK",
        "low_xgb_high_iso": "STEP_UP_AUTH",
        "low_xgb_low_iso": "APPROVE",
        "borderline_xgb_high_iso": "MANUAL_REVIEW",
    }

    xgb_flagged = bool(xgb_prob >= xgb_threshold)
    iso_flagged = bool(iso_score >= iso_threshold)
    borderline_floor = xgb_threshold * manual_review_ratio

    if xgb_flagged:
        risk_cat = "HIGH"
    elif xgb_prob >= borderline_floor:
        risk_cat = "MEDIUM"
    else:
        risk_cat = "LOW"

    if xgb_flagged and iso_flagged:
        quadrant = "HIGH_XGB_HIGH_ISO"
        decision = dmap.get("high_xgb_high_iso", "HARD_BLOCK")
        disagreement = False
        reason = (
            f"Dual-layer high risk: Layer 1 fraud score ({xgb_prob:.3f} >= {xgb_threshold:.3f}) "
            f"matches historical scam patterns and Layer 2 anomaly score ({iso_score:.3f} >= {iso_threshold:.3f}) "
            f"confirms severe behavioral deviation."
        )
    elif xgb_flagged and not iso_flagged:
        quadrant = "HIGH_XGB_LOW_ISO"
        decision = dmap.get("high_xgb_low_iso", "HARD_BLOCK")
        disagreement = False
        reason = (
            f"Known scam signature detected: Layer 1 fraud score ({xgb_prob:.3f} >= {xgb_threshold:.3f}) "
            f"exceeds threshold while Layer 2 anomaly score ({iso_score:.3f}) remains within baseline bounds."
        )
    elif not xgb_flagged and iso_flagged:
        quadrant = "LOW_XGB_HIGH_ISO"
        disagreement = True
        if xgb_prob >= borderline_floor:
            decision = dmap.get("borderline_xgb_high_iso", "MANUAL_REVIEW")
            reason = (
                f"Layer disagreement + borderline supervised signal: Layer 1 ({xgb_prob:.3f}) is below "
                f"hard threshold ({xgb_threshold:.3f}) but above review floor ({borderline_floor:.3f}), "
                f"and Layer 2 flagged an anomaly ({iso_score:.3f} >= {iso_threshold:.3f}). Routed to {decision}."
            )
        else:
            decision = dmap.get("low_xgb_high_iso", "STEP_UP_AUTH")
            reason = (
                f"Novel behavioral anomaly (Layer disagreement): Layer 1 ({xgb_prob:.3f} < {xgb_threshold:.3f}) "
                f"saw no known scam pattern, but Layer 2 ({iso_score:.3f} >= {iso_threshold:.3f}) detected "
                f"unusual behavior. Triggering {decision} instead of blind block."
            )
    else:
        quadrant = "LOW_XGB_LOW_ISO"
        decision = dmap.get("low_xgb_low_iso", "APPROVE")
        disagreement = False
        reason = (
            f"Cleared by both layers: Layer 1 ({xgb_prob:.3f} < {xgb_threshold:.3f}) and "
            f"Layer 2 ({iso_score:.3f} < {iso_threshold:.3f}) are within normal risk limits."
        )

    return FusionResult(
        decision=decision,
        quadrant=quadrant,
        xgb_risk_category=risk_cat,
        xgb_flagged=xgb_flagged,
        iso_flagged=iso_flagged,
        layer_disagreement=disagreement,
        reason_summary=reason,
    )


def fuse_batch(
    xgb_probs: np.ndarray,
    iso_scores: np.ndarray,
    xgb_threshold: float,
    iso_threshold: float,
    manual_review_ratio: float = 0.70,
    decision_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Vectorized batch fusion over numpy arrays for offline evaluation."""
    results = [
        evaluate_fusion(
            xgb_prob=float(xp),
            iso_score=float(isc),
            xgb_threshold=xgb_threshold,
            iso_threshold=iso_threshold,
            manual_review_ratio=manual_review_ratio,
            decision_map=decision_map,
        )
        for xp, isc in zip(xgb_probs, iso_scores)
    ]
    return {
        "decisions": np.array([r.decision for r in results]),
        "quadrants": np.array([r.quadrant for r in results]),
        "xgb_flagged": np.array([r.xgb_flagged for r in results], dtype=bool),
        "iso_flagged": np.array([r.iso_flagged for r in results], dtype=bool),
        "disagreements": np.array([r.layer_disagreement for r in results], dtype=bool),
    }
