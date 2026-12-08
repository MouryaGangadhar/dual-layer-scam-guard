# Decision Policy Design & Context-Aware Architecture (Phase 7D)

**Modules:**
- `src/scam_guard/decision/cost_model.py`
- `src/scam_guard/decision/context.py`
- `src/scam_guard/decision/policies.py`
- Frozen config: `artifacts/experiments/phase7d/frozen_policy_config.json` (`policy_version: "p7d-frozen-v1"`)
- Preserved backward-compatible baseline: `src/scam_guard/inference/fusion.py`

---

## 1. Six Comparative Strategies Implemented

1. **Strategy A (`A_xgb_only`):** Calibrated Layer 1 XGBoost probability thresholded on Month 5 validation targeting `FPR <= 0.015` (`HARD_BLOCK` vs. `APPROVE`).
2. **Strategy B (`B_iso_only`):** Layer 2 Isolation Forest normalized score (PCA vs. non-PCA selected purely on validation PR-AUC, threshold at 98th legit validation percentile). Treated strictly as an unusualness score, never as a fraud probability.
3. **Strategy C (`C_original_four_quadrant`):** Preserved Phase 1–6 four-quadrant fusion (`HIGH_XGB_* -> HARD_BLOCK`, `LOW_XGB_HIGH_ISO` with borderline `0.70 * thr` -> `MANUAL_REVIEW`, else `STEP_UP_AUTH`).
4. **Strategy D (`D_conservative_additive`):** Context-aware policy treating Layer 2 anomalies as **supporting evidence**:
   - Never hard-blocks purely on an isolated anomaly (`p < xgb_threshold`).
   - Never whitelists travel, new devices, or expensive purchases (`HARD_BLOCK` and `MANUAL_REVIEW` still fire when supervised or multi-indicator risk is high).
   - Suppresses noisy single-indicator anomalies (`multi_indicator_count <= 1`) when `xgb_prob < mild_xgb_floor` (`0.05`) unless `iso_score >= iso_extreme_threshold` (`0.92`) with corroborating non-cold-start evidence.
5. **Strategy E (`E_cost_sensitive`):** Expected-cost minimizer evaluating `APPROVE`, `STEP_UP_AUTH`, `MANUAL_REVIEW`, and `HARD_BLOCK`:
   - Uses calibrated `p_fraud` with bounded anomaly uplift (`+0.06` max when `iso_score >= 0.70` and `multi_indicator_count >= 2`).
   - Disallows `HARD_BLOCK` below `min_block_prob_floor` (`0.30`).
   - Enforces `max_manual_review_rate` (`1.5%`) and `max_false_block_budget` (`2.0%`) deterministically by ranking candidates by net cost savings and routing overflow to `STEP_UP_AUTH` or `APPROVE`.
6. **Strategy F (`F_learned_fusion`):** Interpretable stacking meta-model (`LogisticRegression` selected over `HistGradientBoosting` on Dev M5 cost: `66,559.0` vs. `70,072.8`):
   - Trained exclusively on **expanding temporal Out-Of-Fold (OOF)** predictions (`M0 -> M1`, `M0..1 -> M2`, `M0..2 -> M3`) with zero in-sample predictions.
   - Meta-features: `[logit(xgb_prob), iso_score, xgb_prob * iso_score, is_cold_start, history_reliability, multi_indicator_count]`. Zero fraud archetype or challenge scenario identifiers used.
   - Calibrated via Platt scaling on `Month 4` and routed through cost-sensitive action selection.

---

## 2. Dataset-Specific Context Extraction (`context.py`)

Context indicators adapt cleanly per domain without inventing unavailable fields:
- **Synthetic UPI v2 (`upi`):** `is_cold_start` (`prior_tx_count_30d <= 1` or `account_age_days < 7`), `history_reliability`, and 5 independent indicators (`ind_velocity`, `ind_ratio_spike`, `ind_device_change`, `ind_geo_or_foreign`, `ind_odd_hour`) summed into `multi_indicator_count`.
- **PaySim (`paysim`):** Strictly pre-tx causal indicators (`orig_prev_cnt == 0`, `log_amt_to_orig_prev_ratio >= log1p(2.5)`, `log_amount >= log1p(150000)`, `1 - dest_is_merchant`) — no invented UPI device/geo fields.
- **Feedzai BAF (`baf`):** Missingness count across `-1` sentinel flags, `foreign_request`, `device_distinct_emails_8w > 1`, and `velocity_6h > 8000` — interpreted strictly as account-opening application risk, not payment transactions.

---

## 3. Structured Explainable Output (`DecisionExplanation`)

Every decision produced via `explain_single_decision` returns:
- `xgb_probability`, `iso_anomaly_score`, `fusion_probability` (if Strategy F)
- `thresholds`, `top_shap_drivers` (supervised log-odds TreeSHAP drivers, explicitly disclosed as non-causal and not attributing Layer 2 Isolation Forest), `context_indicators`
- `action_expected_costs` for all 4 actions (`APPROVE`, `STEP_UP_AUTH`, `MANUAL_REVIEW`, `HARD_BLOCK`)
- `selected_action`, `policy_name`, `policy_version`, `model_version`, and `reason_summary`.
