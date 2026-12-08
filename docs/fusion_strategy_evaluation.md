# Cross-Dataset Fusion Strategy Evaluation & Candidate Recommendations (Phase 7D)

**Experiment Suite:** `src/scam_guard/training/experiments_7d.py`  
**Machine-Readable Results:** `reports/phase7d/phase7d_results.json`  
**Performance Benchmarks:** `scripts/benchmark_7d.py` -> `reports/phase7d/performance_benchmarks.json`  
**Visualizations:** `reports/phase7d/{calibration_curves,pr_roc_curves,cost_vs_threshold,cost_vs_effectiveness,pareto_frontier,fresh_loao_comparison,fresh_challenge_friction}.png`

---

## 1. Fresh Synthetic UPI v2 Final Evaluation (`Seeds 404, 505, 606` Mean, Untouched Holdout `M6–7`)

All frozen thresholds and policy parameters (`policy_version: "p7d-frozen-v1"`) were locked on Dev Seeds (`101, 202, 303`) prior to scoring Seeds `404, 505, 606` (`~19,334` test rows, `~451` fraud cases per seed):

| Strategy | Hard-Block Recall | Intervened Recall (`Mean±Std`) | False-Block Rate | Total Legit Interv. Rate | Manual Review Rate | Realized Cost (`Mean±Std`) |
|---|---:|---:|---:|---:|---:|---:|
| `A_xgb_only` | 0.7094 | 0.7094 ± 0.0455 | 0.00331 | **0.00331** | 0.00000 | 72,980.0 ± 6,371.5 |
| `B_iso_only` | 0.4759 | 0.4759 ± 0.0160 | 0.02002 | 0.02002 | 0.00000 | 163,526.7 ± 4,021.5 |
| `C_original_four_quadrant` | 0.7094 | 0.7442 ± 0.0343 | 0.00331 | 0.02253 | 0.00091 | 69,705.3 ± 4,334.5 |
| **`D_conservative_additive`** | 0.7094 | **0.7545 ± 0.0487** | **0.00331** | **0.00785** | 0.00143 | **65,914.6 ± 6,316.4** |
| **`E_cost_sensitive`** | **0.7198** | **0.9082 ± 0.0280** | **0.00327** | 0.04341 | 0.01058 | **45,971.7 ± 5,115.1** |
| `F_learned_fusion` *(LogReg OOF)* | 0.7146 | 0.9031 ± 0.0227 | 0.00391 | 0.04214 | 0.01155 | 47,554.4 ± 3,679.2 |

### Paired Customer-Clustered Bootstrap 95% CIs vs. `A_xgb_only` (Fresh Seed `404`)
- **`C_original_four_quadrant`:** Cost diff `−3,716.3 [−7,034.5, −458.9]`, Intervened Recall diff `+0.0358 [+0.0188, +0.0521]`, FBR diff `0.0000`
- **`D_conservative_additive`:** Cost diff **`−5,328.6 [−8,305.9, −2,232.7]`**, Intervened Recall diff `+0.0315 [+0.0150, +0.0468]`, FBR diff `0.0000`
- **`E_cost_sensitive`:** Cost diff **`−28,183.2 [−36,807.9, −20,048.1]`**, Intervened Recall diff **`+0.2092 [+0.1725, +0.2440]`**, FBR diff `+0.00116 [+0.00073, +0.00164]`
- **`F_learned_fusion`:** Cost diff `−28,659.9 [−37,417.3, −20,285.0]`, Intervened Recall diff `+0.2091 [+0.1725, +0.2450]`, FBR diff `+0.00095 [+0.00052, +0.00147]`

---

## 2. Fresh Leave-One-Archetype-Out (15 Runs: `Seeds 404, 505, 606` × `5` Archetypes)

| Excluded Archetype | `A_xgb_only` | `C_orig_4quad` | `D_conserv_add` | `E_cost_sens` | `F_learned` | Best Unseen Cost Strategy |
|---|---:|---:|---:|---:|---:|---|
| `account_takeover` *(Recall / Cost)* | 0.307 / 23,253 | 0.953 / 13,829 | **0.953 / 11,960** | **0.980** / 21,196 | 0.747 / 24,161 | **`D` (Lowest Cost & `95.3%` Recall at `0.72%` Int)** |
| `velocity_burst` | 0.066 / 97,713 | **0.512 / 67,150** | 0.288 / 81,481 | 0.320 / 85,054 | 0.170 / 94,722 | **`C` (Unconditional ISO caught more single-burst tx)** |
| `unfamiliar_device_stealth` | 0.587 / 18,453 | 0.720 / 18,838 | **0.773 / 16,398** | **0.860** / 22,141 | 0.773 / 22,252 | **`D` (Beats `A` & `C` on both recall and cost)** |
| `payment_sequence_escalation` | 0.063 / 52,513 | 0.213 / 49,600 | 0.203 / 47,907 | 0.383 / 49,499 | **0.397 / 45,700** | **`F` / `D` (`F` catches more escalation; `D` low friction)** |
| `abnormal_spending_pattern` *(Negative)* | **0.000 / 30,200** | 0.000 / 32,761 | 0.000 / 32,496 | 0.020 / 38,284 | 0.020 / 37,404 | **`A` (Neither layer isolates domestic category shift)** |

---

## 3. Fresh Legitimate Anomaly Challenge (`Seeds 404, 505, 606` Mean)

| Challenge Scenario | `A_xgb` (`FBR / Int`) | `C_orig` (`FBR / Int`) | `D_conserv` (`FBR / Int`) | `E_cost_sens` (`FBR / Int`) | `F_learned` (`FBR / Int`) |
|---|---|---|---|---|---|
| `ordinary_control` | `0.02% / 0.02%` | `0.02% / 0.02%` | `0.02% / 0.02%` | `0.00% / 0.38%` | `0.00% / 0.36%` |
| `expensive_electronics` | `27.33% / 27.33%` | `27.33% / 27.33%` | `27.33% / 28.10%` | **`17.24%`** `/ 100.0%` | `35.52% / 100.0%` |
| `large_legitimate_transfer` | `14.38% / 14.38%` | `14.38% / 22.67%` | `14.38% / 34.57%` | **`4.10%`** `/ 99.81%` | `25.43% / 100.0%` |
| `new_mobile_device` | `6.48% / 6.48%` | `6.48% / 68.38%` | `6.48% / 29.81%` | **`5.62%` / `42.48%`** | `11.71% / 47.33%` |
| `international_or_interstate_travel` | `0.00% / 0.00%` | `0.00% / 68.67%` | **`0.00% / 29.43%`** | `0.00% / 43.91%` | `0.19% / 7.52%` |
| `cold_start_new_customer` | `0.00% / 0.00%` | `0.00% / 27.52%` | **`0.00% / 2.76%`** | `0.00% / 8.00%` | `0.00% / 5.52%` |
| `short_period_burst` | `0.10% / 0.10%` | `0.10% / 9.90%` | **`0.10% / 3.91%`** | `0.19% / 15.90%` | `0.57% / 16.48%` |
| `wedding_spending` | `1.62% / 1.62%` | `1.62% / 2.48%` | `1.62% / 4.76%` | **`0.86%`** `/ 18.67%` | `3.91% / 19.71%` |
| `festival_shopping` | `0.48% / 0.48%` | `0.48% / 0.67%` | `0.48% / 2.38%` | `0.57% / 26.00%` | `1.14% / 26.95%` |

**Friction Analysis:** Strategy D cuts Strategy C's `cold_start` friction **10x** (`27.52% -> 2.76%`), `travel` friction **2.3x** (`68.67% -> 29.43%`), `new_mobile_device` friction **2.3x** (`68.38% -> 29.81%`), and `short_period_burst` friction **2.5x** (`9.90% -> 3.91%`). Conversely, `E_cost_sensitive` lowers `expensive_electronics` hard blocks (`27.33% -> 17.24%`) and `large_legitimate_transfer` hard blocks (`14.38% -> 4.10%`), **but challenges ~100%** of those high-ratio scenarios via `STEP_UP_AUTH` / `MANUAL_REVIEW` because calibrated XGBoost probabilities (`~0.35–0.45`) exceed the step-up break-even threshold (`~0.022`).

---

## 4. Reused External Benchmarks (Previously Inspected — Not Fresh Validation)

| Benchmark | Strategy | Hard-Block Rec | Interv. Rec | FBR | Total Interv. | Realized Cost |
|---|---|---:|---:|---:|---:|---:|
| **PaySim P2** (`step > 450`, fixed cost) | `A_xgb_only` | 0.4037 | 0.4037 | 0.00125 | 0.00125 | 992,840.0 |
| **PaySim P2** | `C_original_four_quadrant` | 0.4037 | 0.4905 | 0.00125 | 0.02315 | 941,827.0 |
| **PaySim P2** | **`D_conservative_additive`** | **0.4037** | **0.5158** | **0.00125** | **0.00357** | **859,692.2** |
| **PaySim P2** | `E_cost_sensitive` | 0.0000 | 0.8127 | 0.00000 | 0.01726 | 672,972.6 *(0 hard blocks due to 11.5x shift)* |
| **PaySim P2** | `F_learned_fusion` *(Failed)* | 0.0000 | 0.0000 | 0.00000 | 0.00000 | 1,578,000.0 *(collapsed under 11.5x shift)* |
| **Feedzai BAF Base** (`M6–7`, app domain) | **`A_xgb_only`** | **0.2182** | 0.2182 | 0.00873 | **0.00873** | 1,336,800.0 |
| **Feedzai BAF Base** | `C_original_four_quadrant` | 0.2182 | 0.2526 | 0.00873 | 0.04150 | 1,349,809.2 *(worse than A!)* |
| **Feedzai BAF Base** | **`D_conservative_additive`** | **0.2182** | **0.2519** | 0.00873 | **0.01244** | **1,308,291.2** |
| **Feedzai BAF Base** | `E_cost_sensitive` | 0.0000 | 0.6532 | 0.00000 | 0.09084 | 879,271.4 *(9.08% review/auth friction)* |
| **Feedzai BAF Base** | `F_learned_fusion` | 0.0000 | 0.6522 | 0.00000 | 0.08735 | 874,139.6 *(8.74% friction)* |

*(Under PaySim amount-proportional exposure, Strategy D reduced cost from `2,663,359.7` [`A`] and `2,464,470.9` [`C`] down to `2,281,768.8`, while `E` achieved `1,284,019.6` via 1.73% step-up/review volume without hard blocks.)*

---

## 5. Performance Benchmarks (`scripts/benchmark_7d.py`)

**Hardware:** Windows 11, 16-core Intel64 CPU, `15.69 GB` RAM, Python `3.12.10`. Warm-up: `30` single calls; timed: `300` single calls & `100` `TestClient` API calls.

- **Single-Transaction In-Process (`v2` Seed 404 artifacts, `n_jobs=-1` on IsolationForest):**
  - `FeatureTransformer.transform_single`: `0.085 ms` median (`0.105 ms` p99)
  - `XGBoost (Calibrated)`: `3.463 ms` median (`4.260 ms` p99)
  - `IsolationForest (n_jobs=-1)`: **`48.343 ms`** median (`55.935 ms` p99) — thread-pool sync overhead across 16 cores for `n=1` (`single_tx_cpu_utilization_ratio = 14.414`)
  - `Fusion + Context DataFrame`: `7.875 ms` median (`9.808 ms` p99)
  - `TreeSHAP`: `1.906 ms` median (`2.309 ms` p99)
  - **Total In-Process Single-Tx:** `61.749 ms` median (`70.830 ms` p99, `16.2 tx/sec`)
- **Batch Inference (Model + Fusion, without per-row TreeSHAP):**
  - `100` rows: `13.555 ms` (`7,377 rows/sec`)
  - `1,000` rows: `28.968 ms` (`34,521 rows/sec`)
  - `10,000` rows: `117.849 ms` (`11.785 ms / 1k rows`, **`84,854 rows/sec`**)
- **End-to-End FastAPI `TestClient` (`/v1/score` using Phase 2 `artifacts/` + SQLite BackgroundTask):**
  - `19.9–20.38 ms` median (`21.77 ms` p95, `22.98 ms` p99, `49.3 req/sec`)
- **Memory Usage:** Process RSS `429.18 MB -> 430.54 MB` (`+1.36 MB`), `tracemalloc` peak delta `0.48 MB`.

---

## 6. Recommended Candidate Policy Per Domain (Not Auto-Promoted)

No single strategy dominates all domains and constraints:
1. **Synthetic UPI v2 (Low-Friction Operational Profile, `< 1%` total intervention budget):** Recommend **`D_conservative_additive`** (`0.785%` total intervention vs `2.253%` in `C`, higher recall `0.7545`, significantly lower cost than `A` and `C` across paired 95% CIs, and `10x` lower cold-start friction).
2. **Synthetic UPI v2 (Minimum Expected-Cost Profile, `~4%` step-up budget tolerable):** Recommend **`E_cost_sensitive`** (`0.9082` recall, `0.00327` FBR, lowest cost `45,971.7`, and zero sensitivity collapse under prevalence shifts if probabilities are calibrated; requires setting `min_block_prob_floor` per base rate and monitoring `expensive_electronics` step-up rate).
3. **PaySim Config P2 (Transaction Stream with Severe Prevalence Shift):** Recommend **`D_conservative_additive`** (`0.5158` recall, `0.00357` total intervention, `859,692.2` cost; preserves `0.4037` hard-block recall without collapsing like `F` or losing hard blocks like uncalibrated `E`).
4. **Feedzai BAF Base (Application Domain):** Recommend **Standalone `A_xgb_only`** (or **`D_conservative_additive`** only if `1.24%` lightweight secondary verification is acceptable for a `+3.37%` recall lift). Standalone XGBoost remains recommended when secondary verification cost is high because Layer 2 Isolation Forest has near-random discrimination (`ROC-AUC = 0.544`) on BAF's 57-dim tabular application features.
