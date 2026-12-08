# Legitimate Anomaly Stress Testing Analysis (Phase 7C — Task 5)

**Challenge Generator:** `src/scam_guard/data/challenge_legit.py`  
**Results JSON:** `reports/phase7c/phase7c_results.json`  
**Chart:** `reports/phase7c/legit_anomaly_interventions.png`

---

## 1. Stress-Test Design (Independent of Model Outputs)

To measure customer friction honestly, an independent challenge suite of `5,000` legitimate evaluation transactions per seed (`1,500` ordinary control + `350` each across `10` genuine unusual behavioral scenarios) was generated across `3` seeds (`101, 202, 303`). Every account was warmed up with realistic 30-day transaction histories prior to the challenge event, and all behavioral features were derived causally via `compute_causal_behavioral_features`.

---

## 2. Results by Scenario (Mean Across 3 Seeds, `n = 350` per Unusual Scenario, `1,500` Control)

| Scenario | Mean XGB Prob | Mean ISO Score | XGB / Hybrid False-Block Rate | ISO Flag Rate | Hybrid Total Intervention Rate (`Mean±Std`) | Seed 101 Actions (`APPR / STEP / REV / BLK`) |
|---|---:|---:|---:|---:|---:|---|
| `ordinary_control` | 0.0013 | 0.1333 | 0.0002 | 0.0000 | **0.0002 ± 0.0003** | `1500 / 0 / 0 / 0` |
| `gradual_habit_shift` | 0.0026 | 0.1626 | 0.0000 | 0.0000 | **0.0000 ± 0.0000** | `350 / 0 / 0 / 0` |
| `unusual_transaction_time` | 0.0082 | 0.2768 | 0.0019 | 0.0000 | **0.0019 ± 0.0027** | `350 / 0 / 0 / 0` |
| `festival_shopping` | 0.0696 | 0.3489 | 0.0171 | 0.0000 | **0.0171 ± 0.0070** | `341 / 0 / 0 / 9` |
| `wedding_spending` | 0.0560 | 0.4240 | 0.0267 | 0.0019 | **0.0286 ± 0.0070** | `340 / 0 / 0 / 10` |
| `short_period_burst` | 0.0578 | 0.3755 | 0.0181 | 0.0886 | **0.1019 ± 0.1245** | `350 / 0 / 0 / 0` |
| `large_legitimate_transfer` | 0.3349 | 0.5793 | 0.0257 | 0.1667 | **0.1895 ± 0.1097** | `270 / 79 / 1 / 0` |
| `expensive_electronics` | 0.4185 | 0.4831 | **0.2057** | 0.0019 | **0.2076 ± 0.1258** | `339 / 0 / 1 / 10` |
| `cold_start_new_customer` | 0.0040 | 0.5652 | 0.0000 | 0.2143 | **0.2143 ± 0.1162** | `240 / 110 / 0 / 0` |
| `international_or_interstate_travel` | 0.0069 | 0.7942 | 0.0000 | **0.5962** | **0.5962 ± 0.0362** | `146 / 204 / 0 / 0` |
| `new_mobile_device` | 0.1253 | 0.7425 | 0.0486 | **0.6667** | **0.6838 ± 0.4472** | `0 / 301 / 39 / 10` |

---

## 3. Core Trade-Off Analysis & Phase 7D Recommendations

1. **Both Models Have Distinct Failure Modes on Genuine Unusual Traffic:**
   - **Layer 1 (XGBoost) False Blocks:** Because `abnormal_spending_pattern` and `account_takeover` in training share `electronics`/`transfers` + high `amount_to_avg_ratio`, XGBoost false-blocked **`20.57%`** of `expensive_electronics` purchases (`0.2057`, high variance across seeds `±0.126`), **`4.86%`** of `new_mobile_device`, and **`2.67%`** of `wedding_spending`.
   - **Layer 2 (Isolation Forest) High Challenge Friction:** While Isolation Forest caused **zero** extra hard blocks, it routed **`59.6%`** of legitimate `international_or_interstate_travel`, **`66.7%`** of `new_mobile_device`, **`21.4%`** of `cold_start_new_customer`, and **`16.7%`** of `large_legitimate_transfer` into `STEP_UP_AUTH`.
2. **Why `gradual_habit_shift` Had `0.0%` Friction:** Because our causal 30-day rolling mean updated naturally across the customer's preceding 5 elevated transactions, `amount_to_avg_ratio` remained near `1.0`—demonstrating the importance of causal rolling baselines.
3. **Recommendations for Phase 7D (Hybrid Fusion Optimization):**
   - Introduce **cost-sensitive and confidence-aware thresholds** so cold-start accounts (`prior_tx_count_30d <= 1`) and isolated domestic device/travel anomalies are either handled via dedicated cold-start/travel-aware thresholds or require higher anomaly severity (`iso_score >= higher_stepup_cutoff`) before triggering `STEP_UP_AUTH`.
   - Test conservative additive / learned out-of-fold fusion strategies that balance unseen-fraud capture against `59%–68%` step-up friction on travel and new-device scenarios.
