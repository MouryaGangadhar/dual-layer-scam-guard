"""Orchestrates FeatureTransformer -> Layer 1 -> Layer 2 -> PolicyRegistry Fusion -> TreeSHAP."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np

from scam_guard.api.schemas import validate_transaction_payload
from scam_guard.config import load_thresholds_config
from scam_guard.decision.context import extract_context_single
from scam_guard.decision.cost_model import BusinessCostModel
from scam_guard.decision.policies import apply_strategy
from scam_guard.decision.registry import PolicyConfigState, PolicyRegistry
from scam_guard.inference.explainer import ShapRiskExplainer
from scam_guard.inference.fusion import evaluate_fusion
from scam_guard.inference.loader import ModelBundle, load_model_bundle
from scam_guard.training.train_anomaly import normalize_anomaly_scores


_UNSET = object()


class DualLayerInferenceEngine:
    """Thread-safe online & batch scoring engine for Layer 1, Layer 2, Fusion, and TreeSHAP."""

    def __init__(self, bundle: ModelBundle, shadow_bundle: ModelBundle | None = None) -> None:
        self.bundle = bundle
        if shadow_bundle is not None and shadow_bundle.model_version == bundle.model_version:
            shadow_bundle = None
        self.shadow_bundle = shadow_bundle
        self.explainer = ShapRiskExplainer(bundle.raw_xgb, bundle.feature_names)
        self._lock = threading.Lock()
        self.policy_registry = PolicyRegistry()
        self.cost_model = BusinessCostModel()

        thr_cfg = load_thresholds_config()
        fusion_cfg = thr_cfg.get("fusion", {})
        xgb_ovr = fusion_cfg.get("xgb_threshold_override")
        iso_ovr = fusion_cfg.get("iso_threshold_override")

        self.xgb_threshold = float(xgb_ovr) if xgb_ovr is not None else float(bundle.xgb_threshold)
        self.iso_threshold = float(iso_ovr) if iso_ovr is not None else float(bundle.iso_threshold)
        self.manual_review_ratio = float(fusion_cfg.get("xgb_manual_review_ratio", 0.70))
        self.decision_map = dict(thr_cfg.get("decisions", {}))
        if bundle.policy_name != "C_original_four_quadrant":
            self.policy_registry.active = PolicyConfigState(
                policy_name=bundle.policy_name,
                policy_version=bundle.policy_version,
                threshold_config_version="bundle-manifest-v1",
                shadow_policy_name=None,
                params=dict(bundle.policy_params or {"manual_review_ratio": self.manual_review_ratio}),
            )

    @classmethod
    def from_artifacts(cls) -> "DualLayerInferenceEngine":
        bundle = load_model_bundle()
        shadow_bundle: ModelBundle | None = None
        try:
            from scam_guard.lifecycle.registry import ModelLifecycleManager

            mgr = ModelLifecycleManager()
            if mgr.state_path.exists():
                shadow_bundle = mgr.load_shadow_bundle()
        except Exception:
            shadow_bundle = None
        return cls(bundle, shadow_bundle=shadow_bundle)

    def reload_bundle(
        self,
        new_bundle: ModelBundle,
        shadow_bundle: Any = _UNSET,
    ) -> None:
        """Atomically swap active champion bundle, thresholds, TreeSHAP explainer, and shadow state."""
        new_explainer = ShapRiskExplainer(new_bundle.raw_xgb, new_bundle.feature_names)
        with self._lock:
            self.bundle = new_bundle
            self.explainer = new_explainer
            self.xgb_threshold = float(new_bundle.xgb_threshold)
            self.iso_threshold = float(new_bundle.iso_threshold)
            self.policy_registry.active = PolicyConfigState(
                policy_name=new_bundle.policy_name,
                policy_version=new_bundle.policy_version,
                threshold_config_version="bundle-manifest-v1",
                shadow_policy_name=None,
                params=dict(new_bundle.policy_params or {"manual_review_ratio": self.manual_review_ratio}),
            )
            if shadow_bundle is _UNSET:
                if self.shadow_bundle is not None and self.shadow_bundle.model_version == new_bundle.model_version:
                    self.shadow_bundle = None
            else:
                if shadow_bundle is not None and shadow_bundle.model_version == new_bundle.model_version:
                    self.shadow_bundle = None
                else:
                    self.shadow_bundle = shadow_bundle

    def set_shadow_bundle(self, shadow_bundle: ModelBundle | None) -> None:
        with self._lock:
            if shadow_bundle is not None and shadow_bundle.model_version == self.bundle.model_version:
                raise ValueError(
                    f"Cannot set active champion '{self.bundle.model_version}' as its own shadow challenger."
                )
            self.shadow_bundle = shadow_bundle

    def get_policy_state(self) -> dict[str, Any]:
        with self._lock:
            st = self.policy_registry.active
            return {
                "policy_name": st.policy_name,
                "policy_version": st.policy_version,
                "threshold_config_version": st.threshold_config_version,
                "shadow_policy_name": st.shadow_policy_name,
                "xgb_threshold": self.xgb_threshold,
                "iso_threshold": self.iso_threshold,
                "manual_review_ratio": self.manual_review_ratio,
            }

    def set_policy(
        self,
        policy_name: str,
        shadow_policy_name: str | None = None,
        actor: str = "admin",
        database_url: str | None = None,
    ) -> PolicyConfigState:
        with self._lock:
            return self.policy_registry.set_policy(
                policy_name=policy_name,
                shadow_policy_name=shadow_policy_name,
                actor=actor,
                database_url=database_url,
            )

    def update_thresholds(
        self,
        xgb_threshold: float | None = None,
        iso_threshold: float | None = None,
        manual_review_ratio: float | None = None,
    ) -> dict[str, float]:
        with self._lock:
            if xgb_threshold is not None:
                self.xgb_threshold = float(xgb_threshold)
            if iso_threshold is not None:
                self.iso_threshold = float(iso_threshold)
            if manual_review_ratio is not None:
                self.manual_review_ratio = float(manual_review_ratio)
            return {
                "xgb_threshold": self.xgb_threshold,
                "iso_threshold": self.iso_threshold,
                "manual_review_ratio": self.manual_review_ratio,
            }

    def _compute_single_decision(
        self,
        policy_name: str,
        policy_state: PolicyConfigState,
        xgb_prob: float,
        iso_score: float,
        xgb_thr: float,
        iso_thr: float,
        mr_ratio: float,
        dmap: dict[str, str],
        ctx_ind: dict[str, float],
        amount: float,
    ) -> tuple[Any, str, dict[str, float]]:
        """Evaluate decision using default 4-quadrant fusion or an opted-in Phase 7D policy."""
        fusion = evaluate_fusion(
            xgb_prob=xgb_prob,
            iso_score=iso_score,
            xgb_threshold=xgb_thr,
            iso_threshold=iso_thr,
            manual_review_ratio=mr_ratio,
            decision_map=dmap,
        )
        exp_arr = self.cost_model.expected_action_costs(
            np.array([xgb_prob], dtype=float),
            amounts=np.array([amount], dtype=float),
        )
        action_costs = {k: round(float(v[0]), 3) for k, v in exp_arr.items()}

        if policy_name == "C_original_four_quadrant":
            return fusion, fusion.decision, action_costs

        import pandas as pd

        params = self.policy_registry.get_params_for(policy_name, xgb_thr, iso_thr)
        ctx_df = pd.DataFrame([ctx_ind])
        out = apply_strategy(
            strategy=policy_name,
            xgb_probs=np.array([xgb_prob], dtype=float),
            iso_scores=np.array([iso_score], dtype=float),
            context_df=ctx_df,
            params=params,
            cost_model=self.cost_model,
            amounts=np.array([amount], dtype=float),
        )
        decision = str(out["decisions"][0])
        if "continuous_score" in out:
            p_eff = float(out["continuous_score"][0])
            exp_eff = self.cost_model.expected_action_costs(
                np.array([p_eff], dtype=float),
                amounts=np.array([amount], dtype=float),
            )
            action_costs = {k: round(float(v[0]), 3) for k, v in exp_eff.items()}
        return fusion, decision, action_costs

    def score_transaction(
        self,
        payload: dict[str, Any],
        traffic_mode: str = "live",
        explain: bool = True,
    ) -> dict[str, Any]:
        """Score a single transaction payload end-to-end with zero DataFrame overhead on default path."""
        t0 = time.perf_counter()
        if not isinstance(payload, dict):
            raise ValueError("Transaction payload must be a dictionary.")
        payload_with_mode = dict(payload) if "traffic_mode" in payload else {**payload, "traffic_mode": traffic_mode}
        payload = validate_transaction_payload(payload_with_mode)
        effective_traffic_mode = str(payload["traffic_mode"])

        vec = self.bundle.transformer.transform_single(payload)
        xgb_prob = float(self.bundle.calibrated_xgb.predict_proba(vec)[0, 1])

        raw_iso = float(-self.bundle.anomaly_pipeline.decision_function(vec)[0])
        iso_score = float(
            normalize_anomaly_scores(
                raw_scores=raw_iso,
                score_low=self.bundle.iso_score_low,
                score_high=self.bundle.iso_score_high,
            )
        )

        with self._lock:
            xgb_thr = self.xgb_threshold
            iso_thr = self.iso_threshold
            mr_ratio = self.manual_review_ratio
            dmap = dict(self.decision_map)
            pstate = self.policy_registry.active

        ctx_ind = extract_context_single(payload, domain="upi")
        fusion, final_decision, action_costs = self._compute_single_decision(
            policy_name=pstate.policy_name,
            policy_state=pstate,
            xgb_prob=xgb_prob,
            iso_score=iso_score,
            xgb_thr=xgb_thr,
            iso_thr=iso_thr,
            mr_ratio=mr_ratio,
            dmap=dmap,
            ctx_ind=ctx_ind,
            amount=float(payload["amount"]),
        )

        shadow_decision: str | None = None
        shadow_model_version: str | None = None
        with self._lock:
            sh_bundle = self.shadow_bundle
        if sh_bundle is not None and sh_bundle.model_version != self.bundle.model_version:
            sh_vec = sh_bundle.transformer.transform_single(payload)
            sh_xgb = float(sh_bundle.calibrated_xgb.predict_proba(sh_vec)[0, 1])
            sh_raw_iso = float(-sh_bundle.anomaly_pipeline.decision_function(sh_vec)[0])
            sh_iso = float(
                normalize_anomaly_scores(
                    raw_scores=sh_raw_iso,
                    score_low=sh_bundle.iso_score_low,
                    score_high=sh_bundle.iso_score_high,
                )
            )
            _, shadow_decision, _ = self._compute_single_decision(
                policy_name=sh_bundle.policy_name,
                policy_state=pstate,
                xgb_prob=sh_xgb,
                iso_score=sh_iso,
                xgb_thr=sh_bundle.xgb_threshold,
                iso_thr=sh_bundle.iso_threshold,
                mr_ratio=mr_ratio,
                dmap=dmap,
                ctx_ind=ctx_ind,
                amount=float(payload["amount"]),
            )
            shadow_model_version = sh_bundle.model_version
        elif pstate.shadow_policy_name and pstate.shadow_policy_name != pstate.policy_name:
            _, shadow_decision, _ = self._compute_single_decision(
                policy_name=pstate.shadow_policy_name,
                policy_state=pstate,
                xgb_prob=xgb_prob,
                iso_score=iso_score,
                xgb_thr=xgb_thr,
                iso_thr=iso_thr,
                mr_ratio=mr_ratio,
                dmap=dmap,
                ctx_ind=ctx_ind,
                amount=float(payload["amount"]),
            )
            shadow_model_version = self.bundle.model_version

        drivers = self.explainer.explain_single(vec, top_k=3) if explain else []
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        reason = fusion.reason_summary
        if pstate.policy_name != "C_original_four_quadrant":
            reason = (
                f"Policy {pstate.policy_name} ({pstate.policy_version}) -> {final_decision}. "
                f"Baseline 4-quadrant: {fusion.reason_summary}"
            )

        return {
            "transaction_id": str(payload["transaction_id"]),
            "decision": final_decision,
            "quadrant": fusion.quadrant,
            "reason_summary": reason,
            "scores": {
                "xgb_probability": round(xgb_prob, 6),
                "xgb_threshold": round(xgb_thr, 6),
                "xgb_risk_category": fusion.xgb_risk_category,
                "xgb_flagged": fusion.xgb_flagged,
                "iso_anomaly_score": round(iso_score, 6),
                "iso_threshold": round(iso_thr, 6),
                "iso_flagged": fusion.iso_flagged,
                "layer_disagreement": fusion.layer_disagreement,
            },
            "top_risk_drivers": drivers,
            "model_version": self.bundle.model_version,
            "policy_version": pstate.policy_version,
            "threshold_config_version": pstate.threshold_config_version,
            "shadow_decision": shadow_decision,
            "shadow_model_version": shadow_model_version,
            "context_indicators": ctx_ind,
            "action_expected_costs": action_costs,
            "latency_ms": latency_ms,
            "traffic_mode": effective_traffic_mode,
            "scored_at": datetime.now(timezone.utc),
        }

    def score_batch_transactions(
        self,
        payloads: list[dict[str, Any]],
        explain: bool = True,
    ) -> list[dict[str, Any]]:
        """Vectorized batch scoring maintaining exact parity with single-transaction inference."""
        if not payloads:
            return []

        t0 = time.perf_counter()
        payloads = [validate_transaction_payload(p) for p in payloads]
        vectors = np.vstack([self.bundle.transformer.transform_single(p) for p in payloads])
        xgb_probs = self.bundle.calibrated_xgb.predict_proba(vectors)[:, 1]
        raw_isos = -self.bundle.anomaly_pipeline.decision_function(vectors)
        iso_scores = normalize_anomaly_scores(
            raw_scores=raw_isos,
            score_low=self.bundle.iso_score_low,
            score_high=self.bundle.iso_score_high,
        )

        shap_all = None
        if explain:
            shap_vals = self.explainer._explainer.shap_values(vectors)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
            shap_all = np.asarray(shap_vals, dtype=float)

        with self._lock:
            xgb_thr = self.xgb_threshold
            iso_thr = self.iso_threshold
            mr_ratio = self.manual_review_ratio
            dmap = dict(self.decision_map)
            pstate = self.policy_registry.active

        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = round(total_ms / len(payloads), 3)
        now_utc = datetime.now(timezone.utc)
        results: list[dict[str, Any]] = []

        for idx, payload in enumerate(payloads):
            xgb_prob = float(xgb_probs[idx])
            iso_score = float(iso_scores[idx])
            ctx_ind = extract_context_single(payload, domain="upi")
            fusion, final_decision, action_costs = self._compute_single_decision(
                policy_name=pstate.policy_name,
                policy_state=pstate,
                xgb_prob=xgb_prob,
                iso_score=iso_score,
                xgb_thr=xgb_thr,
                iso_thr=iso_thr,
                mr_ratio=mr_ratio,
                dmap=dmap,
                ctx_ind=ctx_ind,
                amount=float(payload["amount"]),
            )
            shadow_decision: str | None = None
            if pstate.shadow_policy_name and pstate.shadow_policy_name != pstate.policy_name:
                _, shadow_decision, _ = self._compute_single_decision(
                    policy_name=pstate.shadow_policy_name,
                    policy_state=pstate,
                    xgb_prob=xgb_prob,
                    iso_score=iso_score,
                    xgb_thr=xgb_thr,
                    iso_thr=iso_thr,
                    mr_ratio=mr_ratio,
                    dmap=dmap,
                    ctx_ind=ctx_ind,
                    amount=float(payload["amount"]),
                )

            drivers: list[dict[str, Any]] = []
            if shap_all is not None:
                row_shap = shap_all[idx]
                row_vals = vectors[idx]
                order = np.argsort(np.abs(row_shap))[::-1][:3]
                for f_idx in order:
                    imp = float(row_shap[f_idx])
                    drivers.append(
                        {
                            "feature": self.explainer.feature_names[int(f_idx)],
                            "feature_value": round(float(row_vals[f_idx]), 5),
                            "shap_impact": round(imp, 5),
                            "direction": "INCREASES_RISK" if imp >= 0.0 else "DECREASES_RISK",
                        }
                    )

            reason = fusion.reason_summary
            if pstate.policy_name != "C_original_four_quadrant":
                reason = (
                    f"Policy {pstate.policy_name} ({pstate.policy_version}) -> {final_decision}. "
                    f"Baseline 4-quadrant: {fusion.reason_summary}"
                )

            results.append(
                {
                    "transaction_id": str(payload["transaction_id"]),
                    "decision": final_decision,
                    "quadrant": fusion.quadrant,
                    "reason_summary": reason,
                    "scores": {
                        "xgb_probability": round(xgb_prob, 6),
                        "xgb_threshold": round(xgb_thr, 6),
                        "xgb_risk_category": fusion.xgb_risk_category,
                        "xgb_flagged": fusion.xgb_flagged,
                        "iso_anomaly_score": round(iso_score, 6),
                        "iso_threshold": round(iso_thr, 6),
                        "iso_flagged": fusion.iso_flagged,
                        "layer_disagreement": fusion.layer_disagreement,
                    },
                    "top_risk_drivers": drivers,
                    "model_version": self.bundle.model_version,
                    "policy_version": pstate.policy_version,
                    "threshold_config_version": pstate.threshold_config_version,
                    "shadow_decision": shadow_decision,
                    "context_indicators": ctx_ind,
                    "action_expected_costs": action_costs,
                    "latency_ms": per_item_ms,
                    "traffic_mode": str(payload.get("traffic_mode", "live")),
                    "scored_at": now_utc,
                }
            )
        return results
