# Phase 7D Methodology & Phase 7C Audit Findings

**Scope:** Scientific validation protocol for Phase 7D (`src/scam_guard/decision/` and `src/scam_guard/training/experiments_7d.py`).

---

## 1. Phase 7C Methodology Audit Findings (`reports/phase7d/phase7c_audit.json`)

Before designing Phase 7D policies, the Phase 7C implementation and outputs were audited directly:

1. **Simultaneous Timestamps & Within-Timestamp Ordering:** Checked `data/synthetic_v2/seed_101/transactions_v2.parquet` (`77,408` rows). Found **`0` duplicate `(account_id, timestamp)` pairs**, confirming zero within-timestamp ordering ambiguity in rolling historical calculations.
2. **Early Stopping & Validation Separation:** In `experiments_7c.py`, `XGBClassifier.fit(...)` passed `eval_set=[(X_cal, y_cal)]` without `early_stopping_rounds`, meaning all 250 trees trained without using `val_cal` for early stopping. `Month 4` was used for sigmoid calibration & Isolation Forest score normalization, `Month 5` was used strictly for threshold tuning (`xgb_threshold` and `iso_threshold`) and PCA vs. non-PCA selection, and `Months 6–7` served as the holdout test split.
3. **Customer-Clustered Confidence Intervals:** `_cluster_bootstrap_recall_ci` resampled by unique `account_id`, properly accounting for correlated transactions belonging to the same account.
4. **Latency Clarification (`7.51–7.90 ms / 1k rows` vs. Single-Transaction API Latency):**
   - Phase 7C's `7.51–7.90 ms / 1k rows` measured **batch matrix scoring only** (`xgb_cal.predict_proba(X)` + `iso.decision_function(X)` on pre-transformed arrays), excluding feature transformation, fusion, TreeSHAP, Pydantic validation, and SQLite DB operations.
   - Section 14 (`scripts/benchmark_7d.py`) measures each component separately for single-transaction vs. batch execution.
5. **Root Cause of Phase 7C Legitimate Anomaly Failures:**
   - **`expensive_electronics` (`20.57%` hard blocks across 3 seeds):** `abnormal_spending_pattern` fraud uses elevated `amount_to_avg_ratio` on `electronics`/`jewelry`/`gaming`. TreeSHAP on Seed 101 `expensive_electronics` confirmed **`amount_to_avg_ratio (+1.4661)`** and **`log_amount (+0.6220)`** pushed mean XGBoost probabilities to `0.348–0.466`—right beside the `0.551–0.584` block threshold—causing seed-to-seed swing (`2.86%` in Seed `101` vs `31.43%` in Seed `202`).
   - **`new_mobile_device` (`100%` flagged in Seeds `101`/`202` vs `0%` in Seed `303`):** In Seeds `101`/`202`, `with_pca` won validation PR-AUC (`0.351`/`0.324`). Under `StandardScaler + PCA(0.95)`, rare binary indicator `is_new_device == 1` (`~1.2%` prevalence) projects to ~9 standard deviations, yielding mean ISO scores `0.892–0.931` (`100%` flagged -> `STEP_UP_AUTH` / `MANUAL_REVIEW`), whereas axis-aligned `without_pca` in Seed `303` averaged `0.404` (`0%` flagged).
   - **`international_or_interstate_travel` (`59.6%`) & `cold_start_new_customer` (`21.4%`):** Layer 2 Isolation Forest assigned high unusualness to rare `is_foreign_ip` / `is_geo_jump` (`mean_iso = 0.757`) and cold-start (`seconds_since_last_tx = 604800`, `mean_iso = 0.563`), and the original 4-quadrant engine unconditionally challenged every `LOW_XGB_HIGH_ISO` row.

---

## 2. Development vs. Fresh Final Evaluation Protocol

Because Phase 7B and Phase 7C holdouts were already inspected, Phase 7D enforces strict separation:

- **Development Data (Tuning & Freezing):** Existing synthetic v2 Seeds **`101, 202, 303`** (`data/synthetic_v2/seed_{101,202,303}/`). Strategy F's meta-model (`LogisticRegression` vs. `HistGradientBoosting`) was trained via **expanding temporal Out-Of-Fold (OOF)** predictions across `Months 0–3` (`M0 -> M1`, `M0..1 -> M2`, `M0..2 -> M3`), calibrated on `Month 4`, and tuned alongside Strategies A, D, and E on `Month 5` (`val_thr`).
- **Frozen Policy Config:** All selected thresholds, policy hyperparameters, PCA selection criteria (strictly `val_pr_auc`), cost assumptions, and meta-model architecture were frozen to `artifacts/experiments/phase7d/frozen_policy_config.json` (`policy_version: "p7d-frozen-v1"`) **before** generating or scoring any fresh evaluation seed.
- **Fresh Untouched Final Evaluation Data:** Three independent synthetic v2 datasets (`final_seed_{404, 505, 606}`), three fresh Legitimate Anomaly Challenge suites (`404, 505, 606`), and 15 fresh Leave-One-Archetype-Out runs (`5 archetypes × 3 fresh seeds`) were generated and scored once using the frozen configuration:
  - **Seed `404`:** `77,707` rows, `2,400` accounts, `1,811` frauds (`2.331%`), Holdout `M6–7`: `19,408` rows (`452` frauds)
  - **Seed `505`:** `77,285` rows, `2,400` accounts, `1,804` frauds (`2.334%`), Holdout `M6–7`: `19,261` rows (`453` frauds)
  - **Seed `606`:** `77,460` rows, `2,400` accounts, `1,788` frauds (`2.308%`), Holdout `M6–7`: `19,333` rows (`448` frauds)
- **Reused External Benchmarks (Explicitly Labeled Reused):** PaySim Config P2 (`step > 450`) and Feedzai BAF Base (`Months 6–7`) were re-evaluated using temporal/nested expanding OOF splits within their training partitions; because their holdouts were inspected in Phase 7B, they are explicitly reported as reused benchmarks rather than fresh validation.
