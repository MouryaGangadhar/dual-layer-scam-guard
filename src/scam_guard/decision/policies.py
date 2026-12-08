"""Six comparative decision policies (Strategies A-F) + structured explainable outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scam_guard.decision.cost_model import ACTIONS, BusinessCostModel
from scam_guard.inference.fusion import fuse_batch

ALL_STRATEGIES: tuple[str, ...] = (
    "A_xgb_only",
    "B_iso_only",
    "C_original_four_quadrant",
    "D_conservative_additive",
    "E_cost_sensitive",
    "F_learned_fusion",
)


@dataclass
class DecisionExplanation:
    """Structured explanation for an individual transaction decision."""

    selected_action: str
    policy_name: str
    policy_version: str
    model_version: str
    xgb_probability: float
    iso_anomaly_score: float
    fusion_probability: float | None
    thresholds: dict[str, float]
    top_shap_drivers: list[dict[str, Any]]
    context_indicators: dict[str, float]
    action_expected_costs: dict[str, float]
    reason_summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _logit(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


class LearnedFusionStacker:
    """Temporally valid out-of-fold meta-learner combining Layer 1, Layer 2, and context.

    Trained ONLY on out-of-fold predictions where underlying Layer 1 and Layer 2 models
    were fitted on strictly earlier chronological folds. Calibrated on an independent
    validation partition.
    """

    def __init__(self, meta_type: str = "logistic_regression", random_state: int = 42) -> None:
        self.meta_type = meta_type
        self.random_state = random_state
        self.scaler = StandardScaler()
        if meta_type == "gbdt":
            self.meta_model: Any = HistGradientBoostingClassifier(
                max_depth=3,
                max_iter=80,
                learning_rate=0.05,
                min_samples_leaf=30,
                random_state=random_state,
            )
        else:
            self.meta_model = LogisticRegression(
                max_iter=500,
                C=0.5,
                class_weight=None,
                random_state=random_state,
            )
        self.calibrator: LogisticRegression | None = None
        self.feature_names: list[str] = [
            "xgb_logit",
            "iso_score",
            "xgb_x_iso",
            "is_cold_start",
            "history_reliability",
            "multi_indicator_count",
        ]

    @staticmethod
    def build_meta_features(
        xgb_probs: np.ndarray,
        iso_scores: np.ndarray,
        context_df: pd.DataFrame,
    ) -> np.ndarray:
        xp = np.clip(np.asarray(xgb_probs, dtype=float), 1e-5, 1.0 - 1e-5)
        isc = np.clip(np.asarray(iso_scores, dtype=float), 0.0, 1.0)
        return np.column_stack(
            [
                _logit(xp),
                isc,
                xp * isc,
                context_df["is_cold_start"].to_numpy(dtype=float),
                context_df["history_reliability"].to_numpy(dtype=float),
                context_df["multi_indicator_count"].to_numpy(dtype=float),
            ]
        )

    def fit_oof_and_calibrate(
        self,
        oof_xgb_probs: np.ndarray,
        oof_iso_scores: np.ndarray,
        oof_context_df: pd.DataFrame,
        oof_y: np.ndarray,
        cal_xgb_probs: np.ndarray,
        cal_iso_scores: np.ndarray,
        cal_context_df: pd.DataFrame,
        cal_y: np.ndarray,
    ) -> None:
        X_oof = self.build_meta_features(oof_xgb_probs, oof_iso_scores, oof_context_df)
        X_oof_s = self.scaler.fit_transform(X_oof)
        self.meta_model.fit(X_oof_s, oof_y)

        # Calibrate final meta-learner output probabilities via Platt scaling on independent cal split
        X_cal = self.build_meta_features(cal_xgb_probs, cal_iso_scores, cal_context_df)
        X_cal_s = self.scaler.transform(X_cal)
        raw_cal_prob = self.meta_model.predict_proba(X_cal_s)[:, 1]
        self.calibrator = LogisticRegression(max_iter=300, C=1.0, random_state=self.random_state)
        self.calibrator.fit(_logit(raw_cal_prob).reshape(-1, 1), cal_y)

    def predict_proba(
        self,
        xgb_probs: np.ndarray,
        iso_scores: np.ndarray,
        context_df: pd.DataFrame,
    ) -> np.ndarray:
        X = self.build_meta_features(xgb_probs, iso_scores, context_df)
        Xs = self.scaler.transform(X)
        raw_prob = self.meta_model.predict_proba(Xs)[:, 1]
        if self.calibrator is None:
            return raw_prob
        return self.calibrator.predict_proba(_logit(raw_prob).reshape(-1, 1))[:, 1]


def _validate_inputs(xgb_probs: np.ndarray, iso_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xp = np.asarray(xgb_probs, dtype=float)
    isc = np.asarray(iso_scores, dtype=float)
    if xp.shape != isc.shape:
        raise ValueError(f"Shape mismatch between xgb_probs {xp.shape} and iso_scores {isc.shape}.")
    if np.any(~np.isfinite(xp)) or np.any(xp < 0.0) or np.any(xp > 1.0):
        raise ValueError("xgb_probs must be finite and within [0.0, 1.0].")
    if np.any(~np.isfinite(isc)) or np.any(isc < 0.0) or np.any(isc > 1.0):
        raise ValueError("iso_scores must be finite and within [0.0, 1.0].")
    return xp, isc


def apply_strategy(
    strategy: str,
    xgb_probs: np.ndarray,
    iso_scores: np.ndarray,
    context_df: pd.DataFrame,
    params: dict[str, Any],
    cost_model: BusinessCostModel,
    amounts: np.ndarray | None = None,
    fusion_probs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Execute one of the 6 comparative strategies deterministically over a batch."""
    xp, isc = _validate_inputs(xgb_probs, iso_scores)
    n = len(xp)
    decs = np.full(n, "APPROVE", dtype=object)

    if strategy == "A_xgb_only":
        thr = float(params["xgb_threshold"])
        decs = np.where(xp >= thr, "HARD_BLOCK", "APPROVE")
        return {"decisions": decs, "continuous_score": xp}

    if strategy == "B_iso_only":
        thr = float(params["iso_threshold"])
        decs = np.where(isc >= thr, "HARD_BLOCK", "APPROVE")
        return {"decisions": decs, "continuous_score": isc}

    if strategy == "C_original_four_quadrant":
        fused = fuse_batch(
            xgb_probs=xp,
            iso_scores=isc,
            xgb_threshold=float(params["xgb_threshold"]),
            iso_threshold=float(params["iso_threshold"]),
            manual_review_ratio=float(params.get("manual_review_ratio", 0.70)),
        )
        return {"decisions": fused["decisions"], "continuous_score": xp}

    if strategy == "D_conservative_additive":
        xgb_blk = float(params["xgb_threshold"])
        iso_sup = float(params["iso_support_threshold"])
        iso_ext = float(params["iso_extreme_threshold"])
        mild_xgb = float(params["mild_xgb_floor"])
        borderline_xgb = xgb_blk * float(params.get("manual_review_ratio", 0.70))

        multi_cnt = context_df["multi_indicator_count"].to_numpy(dtype=float)
        is_cold = context_df["is_cold_start"].to_numpy(dtype=float)

        for i in range(n):
            p = float(xp[i])
            s = float(isc[i])
            mc = float(multi_cnt[i])
            cold = is_cold[i] > 0.5

            if p >= xgb_blk:
                decs[i] = "HARD_BLOCK"
            elif p >= borderline_xgb and s >= iso_sup:
                decs[i] = "MANUAL_REVIEW"
            elif (p >= mild_xgb and s >= iso_sup) or (
                s >= iso_ext and (mc >= 2.0 or (not cold and mc >= 1.0 and p >= mild_xgb * 0.5))
            ):
                decs[i] = "STEP_UP_AUTH"
            else:
                decs[i] = "APPROVE"
        return {"decisions": decs, "continuous_score": xp}

    if strategy == "E_cost_sensitive":
        # Effective probability = calibrated XGBoost prob with bounded anomaly uplift when corroborated
        uplift_scale = float(params.get("anomaly_uplift_scale", 0.12))
        iso_sup = float(params.get("iso_support_threshold", 0.70))
        multi_cnt = context_df["multi_indicator_count"].to_numpy(dtype=float)
        corroborated = ((isc >= iso_sup) & (multi_cnt >= 2.0)).astype(float)
        p_eff = np.clip(xp + corroborated * uplift_scale * (isc - iso_sup) / max(1.0 - iso_sup, 1e-3), 0.0, 1.0)

        exp_costs = cost_model.expected_action_costs(p_eff, amounts=amounts)
        min_blk_prob = float(params.get("min_block_prob_floor", 0.35))
        max_rev_rate = float(params.get("max_manual_review_rate", 0.02))
        max_blk_rate = float(params.get("max_false_block_budget", 0.05))

        cost_mat = np.column_stack([exp_costs[a] for a in ACTIONS])
        # Disallow HARD_BLOCK when p_eff < min_blk_prob (never hard-block purely on low-prob anomaly)
        block_col = ACTIONS.index("HARD_BLOCK")
        cost_mat[p_eff < min_blk_prob, block_col] = np.inf

        best_idx = np.argmin(cost_mat, axis=1)
        decs = np.array([ACTIONS[idx] for idx in best_idx], dtype=object)

        # Enforce manual review queue capacity constraint deterministically
        rev_idx = np.where(decs == "MANUAL_REVIEW")[0]
        max_rev_n = max(0, int(np.floor(max_rev_rate * n)))
        if len(rev_idx) > max_rev_n:
            # Rank by net savings over next-best non-review action
            savings = np.minimum(exp_costs["APPROVE"][rev_idx], exp_costs["STEP_UP_AUTH"][rev_idx]) - exp_costs["MANUAL_REVIEW"][rev_idx]
            keep_order = np.argsort(savings)[::-1]
            drop_idx = rev_idx[keep_order[max_rev_n:]]
            for di in drop_idx:
                decs[di] = "STEP_UP_AUTH" if exp_costs["STEP_UP_AUTH"][di] < exp_costs["APPROVE"][di] else "APPROVE"

        # Enforce max hard-block volume safety cap if needed
        blk_idx = np.where(decs == "HARD_BLOCK")[0]
        max_blk_n = max(1, int(np.floor(max_blk_rate * n)))
        if len(blk_idx) > max_blk_n and n >= 100:
            order = np.argsort(p_eff[blk_idx])[::-1]
            drop_blk = blk_idx[order[max_blk_n:]]
            for di in drop_blk:
                decs[di] = "STEP_UP_AUTH"

        return {"decisions": decs, "continuous_score": p_eff, "expected_costs": exp_costs}

    if strategy == "F_learned_fusion":
        if fusion_probs is None:
            raise ValueError("Strategy F_learned_fusion requires precomputed calibrated fusion_probs.")
        fp = np.clip(np.asarray(fusion_probs, dtype=float), 0.0, 1.0)
        mode = str(params.get("f_decision_mode", "cost_sensitive"))
        if mode == "threshold":
            t_blk = float(params["f_block_threshold"])
            t_rev = float(params["f_review_threshold"])
            t_step = float(params["f_step_threshold"])
            decs = np.where(
                fp >= t_blk,
                "HARD_BLOCK",
                np.where(fp >= t_rev, "MANUAL_REVIEW", np.where(fp >= t_step, "STEP_UP_AUTH", "APPROVE")),
            )
            return {"decisions": decs, "continuous_score": fp}

        exp_costs = cost_model.expected_action_costs(fp, amounts=amounts)
        min_blk_prob = float(params.get("min_block_prob_floor", 0.35))
        max_rev_rate = float(params.get("max_manual_review_rate", 0.02))
        cost_mat = np.column_stack([exp_costs[a] for a in ACTIONS])
        cost_mat[fp < min_blk_prob, ACTIONS.index("HARD_BLOCK")] = np.inf
        decs = np.array([ACTIONS[idx] for idx in np.argmin(cost_mat, axis=1)], dtype=object)

        rev_idx = np.where(decs == "MANUAL_REVIEW")[0]
        max_rev_n = max(0, int(np.floor(max_rev_rate * n)))
        if len(rev_idx) > max_rev_n:
            savings = np.minimum(exp_costs["APPROVE"][rev_idx], exp_costs["STEP_UP_AUTH"][rev_idx]) - exp_costs["MANUAL_REVIEW"][rev_idx]
            drop_idx = rev_idx[np.argsort(savings)[::-1][max_rev_n:]]
            for di in drop_idx:
                decs[di] = "STEP_UP_AUTH" if exp_costs["STEP_UP_AUTH"][di] < exp_costs["APPROVE"][di] else "APPROVE"
        return {"decisions": decs, "continuous_score": fp, "expected_costs": exp_costs}

    raise ValueError(f"Unknown strategy '{strategy}'. Supported: {ALL_STRATEGIES}")


def explain_single_decision(
    strategy: str,
    xgb_prob: float,
    iso_score: float,
    context_indicators: dict[str, float],
    top_shap_drivers: list[dict[str, Any]],
    params: dict[str, Any],
    cost_model: BusinessCostModel,
    model_version: str,
    policy_version: str,
    amount: float | None = None,
    fusion_prob: float | None = None,
) -> DecisionExplanation:
    """Produce structured, transparent explanation for a single transaction decision."""
    ctx_df = pd.DataFrame([context_indicators])
    amt_arr = np.array([amount], dtype=float) if amount is not None else None
    fp_arr = np.array([fusion_prob], dtype=float) if fusion_prob is not None else None

    out = apply_strategy(
        strategy=strategy,
        xgb_probs=np.array([xgb_prob], dtype=float),
        iso_scores=np.array([iso_score], dtype=float),
        context_df=ctx_df,
        params=params,
        cost_model=cost_model,
        amounts=amt_arr,
        fusion_probs=fp_arr,
    )
    action = str(out["decisions"][0])
    p_for_cost = float(fusion_prob if (strategy == "F_learned_fusion" and fusion_prob is not None) else out["continuous_score"][0])
    exp_costs = cost_model.expected_action_costs(np.array([p_for_cost]), amounts=amt_arr)
    cost_dict = {k: round(float(v[0]), 3) for k, v in exp_costs.items()}

    reason = (
        f"Policy {strategy} ({policy_version}) selected {action}: "
        f"XGBoost calibrated p={xgb_prob:.4f}, Isolation Forest unusualness={iso_score:.4f}, "
        f"context multi_indicators={int(context_indicators.get('multi_indicator_count', 0))}, "
        f"cold_start={bool(context_indicators.get('is_cold_start', 0))}. "
        "Note: TreeSHAP attributions reflect supervised log-odds drivers, not causal proof or Layer 2 attribution."
    )

    return DecisionExplanation(
        selected_action=action,
        policy_name=strategy,
        policy_version=policy_version,
        model_version=model_version,
        xgb_probability=round(float(xgb_prob), 6),
        iso_anomaly_score=round(float(iso_score), 6),
        fusion_probability=round(float(fusion_prob), 6) if fusion_prob is not None else None,
        thresholds={k: float(v) for k, v in params.items() if isinstance(v, (int, float))},
        top_shap_drivers=top_shap_drivers,
        context_indicators=context_indicators,
        action_expected_costs=cost_dict,
        reason_summary=reason,
    )
