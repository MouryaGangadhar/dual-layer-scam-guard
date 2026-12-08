# Leave-One-Fraud-Archetype-Out & Unseen Fraud Evaluation (Phase 7C)

**Experiment Runner:** `src/scam_guard/training/experiments_7c.py`  
**Results JSON:** `reports/phase7c/phase7c_results.json`  
**Saved Representative Artifacts:** `artifacts/experiments/phase7c/`

> **Methodological Note:** All experiments use the **existing** 4-Quadrant fusion engine (`src/scam_guard/inference/fusion.py`) without optimization (reserved for Phase 7D). Arbitrary PCA tie-breaker bias was removed per Phase 7B Task 8: PCA vs. non-PCA is selected strictly on validation (`Month 5`) PR-AUC. Simulated unseen fraud scenarios measure generalization across held-out synthetic patterns and **do not establish real-world zero-day fraud detection capability**.

---

## 1. Full-Dataset Baseline (All 5 Fraud Archetypes Included)

Evaluated on untouched Holdout Months 6–7 (`~19,400` rows, `450–451` fraud cases per seed):

| Seed | Selected Layer 2 Variant | XGB PR-AUC | XGB Recall (`95% CI`) | ISO Recall | Hybrid Intervened Recall (`95% CI`) | False Block Rate | Total Interv. Rate | XGB Cost | Hybrid Cost (`100%` Eff) | Hybrid Cost (`75% StepUp / 90% Rev`) | Latency (`ms/1k`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `101` | `with_pca` (`val` PR-AUC `0.3506` vs `0.3004`) | 0.8321 | 0.7156 `[0.675, 0.754]` | 0.4689 | 0.7600 `[0.725, 0.794]` | 0.00311 | 0.02179 | 71,080.0 | 63,190.0 | 65,090.0 | 7.79 |
| `202` | `with_pca` (`val` PR-AUC `0.3236` vs `0.2745`) | 0.8310 | 0.7000 `[0.650, 0.741]` | 0.4933 | 0.7467 `[0.706, 0.783]` | 0.00412 | 0.02237 | 76,860.0 | 68,655.0 | 70,605.0 | 7.90 |
| `303` | `without_pca` (`val` PR-AUC `0.3143` vs `0.3098`) | 0.8297 | 0.7117 | 0.4834 | 0.7561 | 0.00344 | 0.02181 | 72,800.0 | 65,465.0 | 66,915.0 | 7.51 |

Seed 101 Hybrid Action Table (`n=19,405`): `APPROVE=18,650` (`108` fraud, `18,542` legit) | `STEP_UP_AUTH=362` (`12` fraud, `350` legit) | `MANUAL_REVIEW=12` (`8` fraud, `4` legit) | `HARD_BLOCK=381` (`322` fraud, `59` legit).

---

## 2. Leave-One-Archetype-Out (LOAO) Results (15 Runs: 5 Archetypes × 3 Seeds)

In each run, the excluded archetype was completely removed from `Train (M0–3)`, `Calibration (M4)`, and `Threshold Tuning (M5)`. Evaluation reports recall on the **excluded archetype + legitimate holdout**.

### 2.1 Mean Across 3 Random Seeds (`101, 202, 303`)
| Excluded Fraud Archetype | XGB Unseen Recall (`Mean±Std`) | ISO Unseen Recall | Hybrid Intervened Recall | Additional Unseen Caught by ISO | Missed by Both | Hybrid False-Block Rate | Hybrid Total Interv. Rate | XGB Cost (`Mean`) | Hybrid Cost `100%` Eff | Hybrid Cost `75%/90%` Eff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `account_takeover` | 0.287 ± 0.081 | 0.967 | **0.980** | +34.7 | 1.0 | 0.0020 | 0.0215 | 24,833 | **9,803** | **13,887** |
| `velocity_burst` | 0.057 ± 0.006 | 0.469 | **0.478** | +84.3 | 104.7 | 0.0017 | 0.0215 | 97,700 | **57,852** | **68,018** |
| `payment_sequence_escalation` | 0.097 ± 0.033 | 0.143 | **0.207** | +11.0 | 79.3 | 0.0017 | 0.0212 | 49,847 | **46,355** | **47,605** |
| `unfamiliar_device_stealth` *(Negative)* | **0.660 ± 0.075** | 0.013 | 0.660 | **+0.0** | 17.0 | 0.0040 | 0.0226 | **17,620** | 19,872 | 19,872 |
| `abnormal_spending_pattern` *(Negative)* | 0.000 ± 0.000 | 0.047 | 0.047 | +2.3 | 47.7 | 0.0029 | 0.0217 | **30,200** | 31,158 | 31,450 |

### 2.2 Detailed Seed `101` Per-Action Confusion Counts & 95% Customer-Clustered CIs (Unseen Slice)
- **`account_takeover` (`50` unseen frauds, `18,955` legit):**
  - XGBoost CI: `0.220 [0.120, 0.360]` (`PR-AUC=0.1484`) | Hybrid CI: `1.000 [1.000, 1.000]`
  - Actions: `APPROVE=18,550` (`0` fraud, `18,550` legit) | `STEP_UP_AUTH=397` (`36` fraud, `361` legit) | `MANUAL_REVIEW=9` (`3` fraud, `6` legit) | `HARD_BLOCK=49` (`11` fraud, `38` legit).
- **`velocity_burst` (`200` unseen frauds, `18,955` legit):**
  - XGBoost CI: `0.050 [0.020, 0.084]` (`PR-AUC=0.0743`) | Hybrid CI: `0.465 [0.394, 0.528]`
  - Actions: `APPROVE=18,674` (`107` fraud, `18,567` legit) | `STEP_UP_AUTH=438` (`77` fraud, `361` legit) | `MANUAL_REVIEW=12` (`6` fraud, `6` legit) | `HARD_BLOCK=31` (`10` fraud, `21` legit).
- **`payment_sequence_escalation` (`100` unseen frauds, `18,955` legit):**
  - XGBoost CI: `0.060 [0.020, 0.110]` (`PR-AUC=0.0472`) | Hybrid CI: `0.230 [0.167, 0.296]`
  - Actions: `APPROVE=18,644` (`77` fraud, `18,567` legit) | `STEP_UP_AUTH=365` (`16` fraud, `349` legit) | `MANUAL_REVIEW=12` (`1` fraud, `11` legit) | `HARD_BLOCK=34` (`6` fraud, `28` legit).
- **`unfamiliar_device_stealth` (`50` unseen frauds, `18,955` legit):**
  - XGBoost CI: `0.740 [0.620, 0.857]` (`PR-AUC=0.5392`) | Hybrid CI: `0.740 [0.620, 0.857]`
  - Actions: `APPROVE=18,527` (`13` fraud, `18,514` legit) | `STEP_UP_AUTH=340` (`0` fraud, `340` legit) | `MANUAL_REVIEW=16` (`0` fraud, `16` legit) | `HARD_BLOCK=122` (`37` fraud, `85` legit).
- **`abnormal_spending_pattern` (`50` unseen frauds, `18,955` legit):**
  - XGBoost CI: `0.000 [0.000, 0.000]` (`PR-AUC=0.0059`) | Hybrid CI: `0.020 [0.000, 0.063]`
  - Actions: `APPROVE=18,593` (`49` fraud, `18,544` legit) | `STEP_UP_AUTH=348` (`1` fraud, `347` legit) | `MANUAL_REVIEW=11` (`0` fraud, `11` legit) | `HARD_BLOCK=53` (`0` fraud, `53` legit).

Charts: `reports/phase7c/loao_unseen_recall.png` and `reports/phase7c/anomaly_score_distributions_v2.png`.

---

## 3. Scientific Interpretation & Limitations
1. **Improvements are strongly archetype-dependent, not universal:**
   - When an unseen scam shifts multiple behavioral/contextual dimensions jointly (`account_takeover` with new device + geo jump + elevated spend, or `velocity_burst` with rapid multi-tx counts), Isolation Forest isolates it strongly (`0.967` and `0.469` recall), driving large unseen-fraud gains even under `75%/90%` realistic intervention effectiveness.
   - When an unseen scam alters only **one** subtle attribute on an otherwise normal-looking domestic session (`unfamiliar_device_stealth` or `abnormal_spending_pattern` with known device), global Isolation Forest provides little (`0.047`) or zero (`0.013`) lift while challenging ~`340–360` extra legitimate transactions—increasing total cost over XGBoost alone.
2. **Known-Fraud Recall Stability:** Across all 5 LOAO splits, Hybrid preserved XGBoost's known-fraud hard-block recall (`61.7%–77.3%`) while boosting known-fraud intervened recall by `+2.5% to +6.6%`.
3. **Inference Latency:** Combined dual-layer scoring + normalization averaged **`7.5–8.7 ms` per 1,000 batch rows** on CPU.
