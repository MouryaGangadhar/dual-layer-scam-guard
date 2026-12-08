"""Fast pre-initialized TreeSHAP local attribution extractor."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap


class ShapRiskExplainer:
    """Extracts top-k per-transaction risk drivers using a preloaded TreeExplainer."""

    def __init__(self, raw_xgb_model: Any, feature_names: list[str]) -> None:
        self.feature_names = list(feature_names)
        self._explainer = shap.TreeExplainer(raw_xgb_model)

    def explain_single(self, feature_vector: np.ndarray, top_k: int = 3) -> list[dict[str, Any]]:
        """Compute top-k absolute SHAP drivers for a single (1, n_features) vector."""
        shap_vals = self._explainer.shap_values(feature_vector)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        row_shap = np.asarray(shap_vals[0], dtype=float)
        row_vals = np.asarray(feature_vector[0], dtype=float)

        order = np.argsort(np.abs(row_shap))[::-1][:top_k]
        drivers: list[dict[str, Any]] = []
        for idx in order:
            impact = float(row_shap[idx])
            drivers.append(
                {
                    "feature": self.feature_names[int(idx)],
                    "feature_value": round(float(row_vals[idx]), 5),
                    "shap_impact": round(impact, 5),
                    "direction": "INCREASES_RISK" if impact >= 0.0 else "DECREASES_RISK",
                }
            )
        return drivers
