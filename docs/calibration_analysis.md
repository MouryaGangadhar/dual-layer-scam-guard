# Probability Calibration Analysis (Phase 7D)

**Metrics Evaluated:** Brier Score, Log Loss, and 10-Bin Expected Calibration Error (ECE) across temporal splits (`Month 5 Thr`, `Month 6`, `Month 7`, and combined Holdout).  
**Plots:** `reports/phase7d/calibration_curves.png`

---

## 1. Fresh Synthetic UPI v2 Calibration Results (`Seeds 404, 505, 606`)

| Seed | Model / Stage | Partition | Brier Score | Log Loss | 10-Bin ECE |
|---|---|---|---:|---:|---:|
| `404` | XGBoost Raw (`scale_pos_weight ~ 42`) | Test (`M6–7`) | 0.022100 | 0.078346 | 0.044893 |
| `404` | XGBoost Calibrated (Sigmoid on `M4`) | `M5 Thr` | 0.009231 | 0.037696 | 0.006266 |
| `404` | XGBoost Calibrated | `M6` | 0.009386 | 0.040017 | 0.007733 |
| `404` | XGBoost Calibrated | `M7` | 0.008135 | 0.034484 | 0.006342 |
| `404` | XGBoost Calibrated | Test (`M6–7`) | 0.008760 | 0.037249 | 0.007037 |
| `404` | Strategy F (`LearnedFusionStacker`) | Test (`M6–7`) | **0.008396** | **0.036184** | **0.006060** |
| `505` | XGBoost Raw | Test (`M6–7`) | 0.023513 | 0.083557 | 0.049257 |
| `505` | XGBoost Calibrated | Test (`M6–7`) | 0.009183 | 0.034969 | 0.007536 |
| `505` | Strategy F (`LearnedFusionStacker`) | Test (`M6–7`) | **0.008901** | **0.034087** | **0.005436** |
| `606` | XGBoost Raw | Test (`M6–7`) | 0.023342 | 0.082059 | 0.044589 |
| `606` | XGBoost Calibrated | Test (`M6–7`) | 0.009916 | 0.040897 | 0.008250 |
| `606` | Strategy F (`LearnedFusionStacker`) | Test (`M6–7`) | **0.009567** | **0.040049** | **0.006911** |

**Finding:** Raw `scale_pos_weight`-weighted XGBoost probabilities are severely over-confident (`ECE ~ 0.045–0.049`, `Log Loss ~ 0.08`). Sigmoid calibration on `Month 4` reduces Brier score by **~60%** (`0.023 -> 0.009`) and ECE by **~84%** (`0.045 -> 0.007`), remaining stable across `M5`, `M6`, and `M7`. On stationary prevalence (`~2.3%`), Strategy F improves test Brier, Log Loss, and ECE slightly further across all 3 fresh seeds.

---

## 2. External Reused Benchmarks: Calibration Under Prevalence Shift

| Benchmark | Model | Test Brier | Test Log Loss | Test 10-Bin ECE |
|---|---|---:|---:|---:|
| **PaySim P2** (`step > 450`) | XGBoost Calibrated (on `step 351..400`) | 0.008327 | 0.035875 | 0.007816 |
| **PaySim P2** (`step > 450`) | Strategy F (`LearnedFusionStacker`) | 0.009060 | **0.066787** | 0.008389 |
| **Feedzai BAF Base** (`M6–7`) | XGBoost Calibrated (on `M4`) | 0.012796 | 0.057646 | 0.005852 |
| **Feedzai BAF Base** (`M6–7`) | Strategy F (`LearnedFusionStacker`) | **0.012745** | **0.057378** | **0.005657** |

### Why Strategy F Collapsed on PaySim P2 (`0.0%` Intervened Recall)
In PaySim P2, fraud prevalence shifts **11.5x** from Calibration (`step 351..400`: `0.068%`) to Holdout Test (`step > 450`: `0.907%`). Furthermore, Strategy F's OOF predictions came from `step <= 150` (`0.08%` fraud) without prior shift adjustment. Platt scaling on `step 351..400` compressed Strategy F's maximum output probabilities below the fixed expected-cost `STEP_UP_AUTH` break-even probability (`~0.022`), producing `0` interventions (`Log Loss` degraded to `0.0668`).  
**Lesson:** Expected-cost policies (**Strategies E & F**) depend critically on calibrated probabilities matching the **current deployment base rate**; under severe prevalence shift (`11.5x`), prior-odds recalibration is mandatory before applying expected-cost cutoffs.
