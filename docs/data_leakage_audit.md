# Comprehensive Data Leakage & Separability Audit (Phase 7A — Task 2)

**Dataset Audited:** `data/raw/transactions.parquet` (`50,000` rows across Months 0–7) and chronological splits (`data/processed/{train,val,test}.parquet`).  
**Diagnostics Source:** `reports/phase7a/phase7a_diagnostics.json` and `reports/phase7a/feature_distributions.png`.

---

## 1. Executive Summary of Findings

1. **No classical pipeline target leakage exists:** `transaction_id` overlap across splits is `0`, exact 27-feature vector duplicates across train/test are `0`, and all scalers, PCA projections, Isolation Forest, sigmoid calibration, and thresholds are fitted exclusively on Train (Months 0–4) and Validation (Month 5), never Test (Months 6–7).
2. **However, the synthetic generator creates unrealistically strong univariate shortcuts:** A single engineered ratio (`amount_to_avg_ratio`) achieves `0.9648` univariate ROC-AUC on Train, and `tx_count_10m` achieves `0.9573` univariate ROC-AUC. Dropping behavioral history shortcuts causes XGBoost Test PR-AUC to collapse from `0.9781` to `0.1747`.
3. **Rolling features are inconsistent with actual chronological account history:** `generate_data.py` samples `tx_count_10m`, `tx_count_24h`, `seconds_since_last_tx`, and `avg_amount_30d` independently of each account's actual prior timestamps (`100%` mismatch between `timestamp.diff()` and `seconds_since_last_tx` on the highest-frequency account in Train).
4. **Validation split reuse:** Month 5 (`6,250` rows, `75` fraud cases) is currently reused for XGBoost early-stopping eval, probability calibration, threshold selection, Isolation Forest score normalization, and the Drift Reference baseline.

---

## 2. Feature Availability & Leakage Risk Table

| Feature (Model Input) | Raw Source Column(s) | Available Pre-Authorization? | Leakage / Realism Risk | Audit Assessment |
|---|---|---|---|---|
| `log_amount` | `amount` | Yes | Low (direct tx input) | Univariate AUC `0.8570`; high because fraud archetypes multiply base amount `2x–10.5x`. |
| `amount_to_avg_ratio` | `amount`, `avg_amount_30d` | Yes (if rolling store strictly excludes current tx) | **High Separability Shortcut** | Univariate AUC **`0.9648`**. In synthetic data, `avg_amount_30d` is generated from static `acct_base_amount` rather than past rows. |
| `log_amount_ratio` | `amount`, `avg_amount_30d` | Yes | **High Separability Shortcut** | Monotonic transform of `amount_to_avg_ratio`; identical univariate AUC **`0.9648`**. |
| `tx_count_10m` | `tx_count_10m` | Yes (if computed strictly `< t_now`) | **High Separability Shortcut + History Mismatch** | Univariate AUC **`0.9573`**. Legit rows use `Poisson(0.35)` while fraud injects `1–10`; not derived from actual prior timestamps. |
| `tx_count_24h` | `tx_count_24h` | Yes (strictly `< t_now`) | **High Separability Shortcut + History Mismatch** | Univariate AUC **`0.9092`**. Sampled independently of actual account history. |
| `velocity_burst_ratio` | `tx_count_10m`, `tx_count_24h` | Yes | **High Separability Shortcut** | Univariate AUC **`0.9123`**. Amplifies synthetic `tx_count_10m` burst separation. |
| `log_seconds_since_last` | `seconds_since_last_tx` | Yes | **High Separability Shortcut + History Mismatch** | Univariate AUC **`0.9075`**. `100%` mismatch vs. actual chronological account timestamp deltas in Train. |
| `log_account_age` | `account_age_days` | Yes | Medium (Archetype C shortcut) | Univariate AUC `0.5663`, but Archetype C specifically sets `account_age_days` to `2–60` combined with high amount. |
| `hour_sin`, `hour_cos` | `timestamp` | Yes | Low | Univariate AUC `0.5016` / `0.5640`. |
| `is_foreign_ip` | `ip_country` | Yes | Low–Medium | Univariate AUC `0.6188` (`25.6%` fraud vs `1.84%` legit). |
| `is_new_device` | `is_new_device` | Yes | Medium | Univariate AUC `0.7062` (`45.6%` fraud vs `4.35%` legit). |
| `is_geo_jump` | `is_geo_jump` | Yes | Low–Medium | Univariate AUC `0.6046` (`24.5%` fraud vs `3.61%` legit). |
| `risk_interaction` | `is_new_device * is_geo_jump` | Yes | Medium | Univariate AUC `0.6117` (`22.9%` fraud vs `0.60%` legit). |
| `channel_*` (5 cols) | `channel` | Yes | Low | Univariate AUCs `0.5068–0.5392`. |
| `merchant_*` (8 cols) | `merchant_category` | Yes | Low | Univariate AUCs `0.5024–0.6047`. |

---

## 3. Cross-Split Integrity & Temporal Checks

- **Duplicate `transaction_id` across splits:** `0`
- **Exact 27-feature vector duplicates (`test` in `train`):** `0`
- **Account overlap across chronological splits:** `3,332` unique accounts in Train; `2,838` appear in Val and `3,253` appear in Test. While returning customers across months are expected in production, static account baseline spend (`acct_base_amount`) without genuine time-varying rolling computation makes `amount_to_avg_ratio` unusually clean.
- **Chronological rolling-history consistency check:** On the most active account in Train (`ACCT_*`), `100%` of consecutive transactions had `|timestamp_delta - seconds_since_last_tx| > 60s`, confirming `seconds_since_last_tx` was synthetically injected per row rather than aggregated from causal event history.

---

## 4. Feature-Label Correlation Analysis (Train Split, `n=31,250`)

Top 12 features ranked by Univariate ROC-AUC (`max(AUC, 1 - AUC)`):

| Feature | Univariate ROC-AUC | Pearson $r$ | Spearman $\rho$ | Train Fraud Mean | Train Legit Mean |
|---|---:|---:|---:|---:|---:|
| `amount_to_avg_ratio` | 0.9648 | +0.3666 | +0.1753 | 4.3629 | 1.1645 |
| `log_amount_ratio` | 0.9648 | +0.2949 | +0.1753 | 1.6164 | 0.7150 |
| `tx_count_10m` | 0.9573 | +0.4053 | +0.2115 | 3.7947 | 0.4177 |
| `velocity_burst_ratio` | 0.9123 | +0.1476 | +0.1888 | 0.4037 | 0.1006 |
| `tx_count_24h` | 0.9092 | +0.3215 | +0.1572 | 8.2827 | 3.0005 |
| `log_seconds_since_last` | 0.9075 | -0.2420 | -0.1537 | 5.6827 | 8.7523 |
| `log_amount` | 0.8570 | +0.1567 | +0.1347 | 8.6291 | 7.1470 |
| `is_new_device` | 0.7062 | +0.2091 | +0.2091 | 0.4560 | 0.0435 |
| `is_foreign_ip` | 0.6188 | +0.1796 | +0.1796 | 0.2560 | 0.0184 |
| `risk_interaction` | 0.6117 | +0.2618 | +0.2618 | 0.2293 | 0.0060 |
| `merchant_groceries` | 0.6047 | -0.0516 | -0.0516 | 0.0587 | 0.2681 |
| `is_geo_jump` | 0.6046 | +0.1182 | +0.1182 | 0.2453 | 0.0361 |

Distribution histograms for the top 6 features are saved at `reports/phase7a/feature_distributions.png`.

---

## 5. Feature Ablation Experiments (Test Set, Months 6–7)

Fresh XGBoost models trained on Train (Months 0–4), thresholded on Val (Month 5 at `FPR <= 0.015`), and evaluated on Holdout Test (Months 6–7):

| Ablation Experiment | Features | Test PR-AUC | Test ROC-AUC | Recall@2%FPR | Test F1 | Test FPR |
|---|---:|---:|---:|---:|---:|---:|
| All 27 features (Baseline) | 27 | 0.9781 | 0.9997 | 1.0000 | 0.9175 | 0.00113 |
| Drop velocity & timing (`tx_count_10m`, `tx_count_24h`, `velocity_burst_ratio`, `log_seconds_since_last`) | 23 | 0.7032 | 0.9904 | 0.8667 | 0.6122 | 0.00162 |
| Drop amount-to-avg ratios (`amount_to_avg_ratio`, `log_amount_ratio`) | 25 | 0.9698 | 0.9996 | 1.0000 | 0.9037 | 0.00121 |
| Drop device/geo flags (`is_new_device`, `is_geo_jump`, `is_foreign_ip`, `risk_interaction`) | 23 | 0.9374 | 0.9992 | 1.0000 | 0.8676 | 0.00170 |
| Drop `log_account_age` | 26 | 0.9639 | 0.9995 | 1.0000 | 0.9060 | 0.00105 |
| Amount + categoricals + hour only (no behavioral shortcuts) | 16 | 0.1747 | 0.8722 | 0.3333 | 0.2324 | 0.01126 |

**Interpretation:** Nearly all of XGBoost's `0.9781` PR-AUC comes from the synthetic behavioral shortcuts (velocity + amount ratios + device/geo). Without those synthetic shortcuts, raw transaction amount + channel + merchant + time yields `0.1747` PR-AUC.

---

## 6. Recommended Corrections for Subsequent Phases

1. **Phase 7B (Independent External Benchmark):** Evaluate the entire pipeline on **PaySim** (and optionally **Feedzai BAF** separately) to eliminate self-generated synthetic optimism and test transaction-time feature availability (e.g., auditing PaySim `oldbalanceOrg`/`newbalanceOrig` vs. `isFlaggedFraud`).
2. **Phase 7C (Leave-One-Archetype-Out + Legitimate Anomaly Stress Test):** Hold out each fraud archetype completely during training and create an independent legitimate-anomaly stress suite to measure true generalization without synthetic shortcuts.
3. **Phase 7D (Causal Chronological History + Improved Fusion):** Implement causal chronological rolling aggregation in the persistent `TransactionHistoryStore` (strictly `< timestamp`), separate calibration from threshold tuning (e.g., Month 4 or temporal CV for calibration vs. Month 5 for threshold optimization), and model realistic intervention effectiveness (`< 100%`) and friction costs.
4. **Fresh Untouched Holdout Evaluation Set:** Because Months 6–7 (`test.parquet`) have now been inspected in Phase 7A, generate a fresh independently seeded synthetic holdout (`seed=999`, or later chronological months) for all revised synthetic experiments in Phases 7C–7D.
