"""Configurable, versioned policy registry preserving original deployed default."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from scam_guard.config import get_project_root, load_thresholds_config
from scam_guard.decision.policies import ALL_STRATEGIES
from scam_guard.monitoring.db import AdminAuditEventRecord, PolicyMetadataRecord, get_session


@dataclass(frozen=True)
class PolicyConfigState:
    policy_name: str
    policy_version: str
    threshold_config_version: str
    shadow_policy_name: str | None
    params: dict[str, Any]


class PolicyRegistry:
    """Manages active and shadow decision policies without silently switching defaults."""

    def __init__(self) -> None:
        thr_cfg = load_thresholds_config()
        root = get_project_root()
        p7d_path = root / "artifacts" / "experiments" / "phase7d" / "frozen_policy_config.json"
        self.frozen_7d: dict[str, Any] = {}
        if p7d_path.exists():
            with p7d_path.open("r", encoding="utf-8") as fh:
                self.frozen_7d = json.load(fh)

        self.active = PolicyConfigState(
            policy_name="C_original_four_quadrant",
            policy_version="C_original_four_quadrant:v1.0",
            threshold_config_version="thresholds-yaml-v1",
            shadow_policy_name=None,
            params={
                "manual_review_ratio": float(thr_cfg.get("fusion", {}).get("xgb_manual_review_ratio", 0.70)),
            },
        )

    def get_params_for(self, policy_name: str, xgb_threshold: float, iso_threshold: float) -> dict[str, Any]:
        if policy_name not in ALL_STRATEGIES:
            raise ValueError(f"Unsupported policy '{policy_name}'. Available: {ALL_STRATEGIES}")
        if policy_name == "A_xgb_only":
            return {"xgb_threshold": xgb_threshold}
        if policy_name == "B_iso_only":
            return {"iso_threshold": iso_threshold}
        if policy_name == "C_original_four_quadrant":
            return {
                "xgb_threshold": xgb_threshold,
                "iso_threshold": iso_threshold,
                "manual_review_ratio": float(self.active.params.get("manual_review_ratio", 0.70)),
            }
        if policy_name == "D_conservative_additive":
            base = dict(self.frozen_7d.get("D_conservative_additive", {}))
            base["xgb_threshold"] = xgb_threshold
            base["iso_threshold"] = iso_threshold
            base.setdefault("iso_support_threshold", 0.62)
            base.setdefault("iso_extreme_threshold", 0.92)
            base.setdefault("mild_xgb_floor", 0.05)
            base.setdefault("manual_review_ratio", 0.70)
            return base
        if policy_name == "E_cost_sensitive":
            base = dict(self.frozen_7d.get("E_cost_sensitive", {}))
            base.setdefault("anomaly_uplift_scale", 0.06)
            base.setdefault("iso_support_threshold", 0.70)
            base.setdefault("min_block_prob_floor", 0.30)
            base.setdefault("max_manual_review_rate", 0.015)
            base.setdefault("max_false_block_budget", 0.02)
            return base
        # F_learned_fusion (experimental requires stacker if used)
        return dict(self.frozen_7d.get("F_learned_fusion", {"f_decision_mode": "cost_sensitive"}))

    def set_policy(
        self,
        policy_name: str,
        shadow_policy_name: str | None = None,
        actor: str = "admin",
        database_url: str | None = None,
    ) -> PolicyConfigState:
        if policy_name not in ALL_STRATEGIES:
            raise ValueError(f"Unknown policy '{policy_name}'.")
        if shadow_policy_name is not None and shadow_policy_name not in ALL_STRATEGIES:
            raise ValueError(f"Unknown shadow policy '{shadow_policy_name}'.")

        ver = f"{policy_name}:p7e-v1"
        thr_ver = "p7d-frozen-v1" if policy_name in {"D_conservative_additive", "E_cost_sensitive", "F_learned_fusion"} else "thresholds-yaml-v1"
        self.active = PolicyConfigState(
            policy_name=policy_name,
            policy_version=ver,
            threshold_config_version=thr_ver,
            shadow_policy_name=shadow_policy_name,
            params=self.active.params,
        )
        with get_session(database_url) as session:
            session.query(PolicyMetadataRecord).filter(PolicyMetadataRecord.is_active.is_(True)).update({"is_active": False})
            session.add(
                PolicyMetadataRecord(
                    policy_name=policy_name,
                    policy_version=ver,
                    threshold_config_version=thr_ver,
                    config_json=json.dumps({"shadow_policy": shadow_policy_name, "params": self.active.params}),
                    is_active=True,
                )
            )
            session.add(
                AdminAuditEventRecord(
                    event_type="POLICY_UPDATED",
                    actor=actor,
                    details_json=json.dumps(
                        {
                            "policy_name": policy_name,
                            "policy_version": ver,
                            "shadow_policy_name": shadow_policy_name,
                        }
                    ),
                )
            )
        return self.active
