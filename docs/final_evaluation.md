# Final Evaluation & Cross-Benchmark Results

## 1. Metric Reconciliation (Crucial Reading Note)

Across all tables below:
- **Overall Intervention Rate** = `(HARD_BLOCK + MANUAL_REVIEW + STEP_UP_AUTH) / total_rows`
- **Legitimate-Only Intervention Rate** = `(fp_hard_block + fp_manual_review + fp_step_up) / total_legit`
- **Strict Block Recall** = `tp_hard_block / total_fraud`
- **Total Intervened Recall** = `(tp_hard_block + tp_manual_review + tp_step_up) / total_fraud` *(flags fraud for challenge/review; NOT guaranteed prevention without verified outcomes)*
- **Simulated Business Cost**: Expected/realized cost under assumed penalty weights (`fixed_fraud_loss=500`, `false_block_cost=120`, `step_up_auth_cost=5`, `step_up_effectiveness=0.75`, `manual_review_effectiveness=0.90`).

## 2. Deployed Champion Baseline (`v1.0.0`, Phase 1–6 Synthetic UPI Holdout `N=12,500`)

> **Cross-Dataset Non-Comparability:** `v1.0.0` was evaluated on the original Phase 1–6 synthetic UPI dataset (`50,000` rows, independent rolling sampling), whereas `v2.x` policies were evaluated on the Phase 7C/7D causal v2 dataset (`~50k` rows per seed with strict point-in-time account ledgers and 5 explicit unseen fraud archetypes). **`v1.0.0` and `v2.x` aggregate recall/cost numbers must NOT be compared directly across datasets.**

| Model / Layer | PR-AUC | ROC-AUC | Precision (Block) | Strict Block Recall | Total Intervened Recall | False Block Rate | Simulated Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.83199 | 0.99689 | 0.60731 | 0.88667 | 0.88667 | 0.00696 | 18,820.0 |
| Random Forest | 0.93034 | 0.99911 | 0.82209 | 0.89333 | 0.89333 | 0.00235 | 11,480.0 |
| Calibrated XGBoost (`v1.0.0` L1) | 0.97815 | 0.99970 | 0.90850 | 0.92667 | 0.92667 | 0.00113 | 7,180.0 |
| Isolation Forest + PCA(21) (`v1.0.0` L2) | 0.40660 | 0.97491 | 0.31700 | 0.73333 | 0.73333 | 0.01919 | 48,440.0 |
| Hybrid 4-Quadrant (`C_original_four_quadrant:v1.0`) | — | — | 0.90850 | 0.92667 | 0.94000 | 0.00113 | 7,335.0 |

*(v1.0.0 test set: `12,500` rows, `150` fraud; `233` `STEP_UP_AUTH`, `0` `MANUAL_REVIEW`, `153` `HARD_BLOCK`; legit-only intervention rate `0.01984`; overall intervention rate `0.03088`.)*

## 3. External Benchmark Validation (Phase 7B — Negative & Mixed Findings Preserved)

### PaySim Config P2 (Balance-Quirk-Free Causal Features, `N=347,903`, `3,156` fraud)
- **Calibrated XGBoost**: PR-AUC `0.61171`, ROC-AUC `0.97504`, precision `0.73978`, strict block recall `0.42427`, false block rate `0.00137` (`471` false blocks), simulated cost `965,020` (standalone).
- **Hybrid 4-Quadrant**: Strict block recall `0.42427`, total intervened recall **`0.52630`** (+10.20 pp), `6,844` `STEP_UP_AUTH` + `831` `MANUAL_REVIEW`, layer disagreement `2.206%`, simulated cost **`851,565.0`**.

### Feedzai Bank Account Fraud (`Base.csv`, `N=205,011` test, `2,878` fraud)
- **Calibrated XGBoost**: PR-AUC `0.19296`, ROC-AUC `0.89250`, precision `0.26591`, strict block recall `0.24531`, false block rate `0.00964`, standalone cost `1,319,880.0`.
- **Hybrid 4-Quadrant**: Total intervened recall `0.26581` (`+59` frauds captured across `5,490` disagreement interventions: `5,438` `STEP_UP_AUTH` + `52` `MANUAL_REVIEW`), simulated cost `1,318,435.0`.
- **Conclusion**: Isolation Forest had near-random PR-AUC (`0.01554` with PCA) on static bank-account application tabular features and caused excessive customer friction relative to incremental recall. **Standalone XGBoost (`Strategy A`) remains preferred for non-sequential application domains.**

## 4. Phase 7D Causal v2 Multi-Seed Policy Evaluation (Dev vs. Fresh Holdout Seeds Strictly Separated)

Phase 7D tuned thresholds and policy hyperparameters on **3 Development Seeds `[101, 202, 303]`**, froze parameters (`frozen_policy_config.json`), and evaluated once on **3 Fresh Final Seeds `[404, 505, 606]`**.

### 4A. Development Cohort Mean (Seeds `[101, 202, 303]`)

| Strategy | Strict Block Recall | Total Intervened Recall | False Block Rate | Legit-Only Intervention Rate | Overall Intervention Rate | Simulated Cost (Mean) |
|---|---:|---:|---:|---:|---:|---:|
| `A_xgb_only` | 0.7091 | 0.7091 | 0.00356 | 0.00356 | 0.01995 | 73,580.0 |
| `B_iso_only` | 0.4752 | 0.4752 | 0.02007 | 0.02007 | 0.03065 | 163,766.7 |
| `C_original_four_quadrant` | 0.7091 | 0.7543 | 0.00356 | 0.02273 | 0.03973 | 68,389.2 |
| `D_conservative_additive` | 0.7091 | 0.7624 | 0.00356 | 0.00856 | 0.02608 | 65,035.3 |
| `E_cost_sensitive` | 0.7084 | 0.9141 | 0.00361 | 0.03884 | 0.05918 | 45,059.3 |
| `F_learned_fusion` | 0.7002 | 0.9097 | 0.00320 | 0.03662 | 0.05691 | 44,845.7 |

### 4B. Fresh Final Evaluation Cohort Mean (Unseen Seeds `[404, 505, 606]`)

| Strategy | Policy Role | Strict Block Recall | Total Intervened Recall | False Block Rate | Legit-Only Intervention Rate | Overall Intervention Rate | Manual Review Rate | Simulated Cost (Mean) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `A_xgb_only` | Standalone baseline | 0.7094 | 0.7094 | 0.00331 | 0.00331 | 0.01978 | 0.00000 | 72,980.0 |
| `B_iso_only` | Anomaly-only baseline | 0.4759 | 0.4759 | 0.02002 | 0.02002 | 0.03065 | 0.00000 | 163,526.7 |
| `C_original_four_quadrant` | Original policy on v2 | 0.7094 | 0.7442 | 0.00331 | 0.02253 | 0.03937 | 0.00091 | 69,705.3 |
| **`D_conservative_additive`** | **Recommended Low-Friction Candidate** | 0.7094 | 0.7545 | 0.00331 | **0.00785** | **0.02527** | 0.00143 | 65,914.6 |
| `E_cost_sensitive` | Higher-Intervention Candidate | 0.7198 | 0.9082 | 0.00327 | 0.04341 | 0.06359 | 0.01058 | 45,971.7 |
| `F_learned_fusion` | Experimental Logistic Meta-Learner | 0.7146 | 0.9031 | 0.00391 | 0.04214 | 0.06223 | 0.01155 | 47,554.4 |

- **Leave-One-Archetype-Out (Unseen Fraud, Fresh Seeds `[404, 505, 606]`):** On unseen `account_takeover`, `A_xgb_only` captured `0.3067` whereas `D_conservative_additive` reached `0.9533` with `0.00723` legit-only intervention rate (`0.02205` under Strategy C). On unseen `velocity_burst`, `A_xgb_only` captured `0.0661`, `C` captured `0.5122`, `D` captured `0.2882`.
- **Candidate Policy Recommendation:** Recommend **`D_conservative_additive` (`v2.0.0-conservative-d`)** for initial low-friction acceptance testing in the UPI domain (reducing legitimate anomaly friction by ~65% vs Strategy C while preserving unseen ATO capture), **without** automatic promotion (`v1.0.0` remains champion until explicit sign-off).
