# Realistic Business Cost Modeling & Sensitivity Analysis (Phase 7D)

**Module:** `src/scam_guard/decision/cost_model.py` (`BusinessCostModel`)  
**Results Source:** `reports/phase7d/phase7d_results.json`, `reports/phase7d/cost_vs_effectiveness.png`, `reports/phase7d/cost_vs_threshold.png`

---

## 1. Expected-Cost Formulation (Replacing Naive 100%-Effectiveness Assumptions)

In Phases 1–6, evaluation assumed 100% of `STEP_UP_AUTH` and `MANUAL_REVIEW` interventions prevented fraud and ignored abandonment friction and intervention cost on fraudulent rows. Phase 7D models **expected cost** across both legitimate (`y=0`) and fraudulent (`y=1`) observations:

$$\text{ExpectedCost}(a \mid p) = (1 - p) \cdot C(a \mid \text{legit}) + p \cdot C(a \mid \text{fraud})$$

### Default Experimental Cost Assumptions (`p7d-frozen-v1`)
| Parameter | Default Value | Definition |
|---|---:|---|
| `fixed_fraud_loss` ($L$) | `500.0` | Assumed fraud loss exposure in fixed mode (or `clip(0.25 * amount, 100, 2500)` in amount-proportional mode) |
| `false_block_cost` | `120.0` | Customer churn, lost interchange, and support penalty for `HARD_BLOCK \| legit` |
| `step_up_auth_cost` | `5.0` | Direct OTP / biometric challenge operational cost (paid on all `STEP_UP_AUTH`) |
| `step_up_abandonment_rate` | `0.03` | Assumed 3% legitimate checkout abandonment (`0.03 × 80.0 = +2.40` -> total `7.40` per legit step-up) |
| `step_up_effectiveness` ($e_{\text{step}}$) | `0.75` | Assumed fraction of fraud stopped by step-up (`0.25 × L` residual fraud loss remains) |
| `manual_review_cost` | `25.0` | Analyst investigation SLA cost (paid on all `MANUAL_REVIEW`) |
| `manual_review_abandonment_rate` | `0.01` | Assumed 1% legitimate abandonment (`0.01 × 80.0 = +0.80` -> total `25.80` per legit review) |
| `manual_review_effectiveness` ($e_{\text{rev}}$) | `0.90` | Assumed fraction of fraud stopped by review (`0.10 × L` residual fraud loss remains) |
| `fraud_block_effectiveness` | `1.00` | `HARD_BLOCK` prevents `100%` of transaction fraud |

> **Important Disclosure:** All effectiveness values (`75%`, `90%`) and cost units are **experimental assumptions**, not empirically measured bank recovery rates. Neither PaySim simulation units nor BAF application outcomes are converted into INR/USD without domain calibration.

---

## 2. Sensitivity Analysis (Fresh Holdout Seed `404`, `n = 19,408`)

### 2.1 Sensitivity to `STEP_UP_AUTH` Effectiveness (`MANUAL_REVIEW` Fixed at `90%`)
| `STEP_UP_AUTH` Effectiveness | A: XGB Only | C: Orig 4-Quad | D: Conservative Add. | E: Cost-Sensitive | F: Learned Fusion |
|---:|---:|---:|---:|---:|---:|
| **25%** | 74,700.0 | 72,339.4 | 70,233.6 | 53,961.6 | **51,841.0** |
| **50%** | 74,700.0 | 71,714.4 | 69,858.6 | 50,974.2 | **49,748.2** |
| **75% (Baseline)** | 74,700.0 | 71,089.4 | 69,483.6 | 46,808.6 | **46,311.2** |
| **90%** | 74,700.0 | 70,714.4 | 69,258.6 | **37,043.8** | 37,733.8 |
| **100%** | 74,700.0 | 70,464.4 | 69,108.6 | 31,202.4 | **30,670.4** |

### 2.2 Sensitivity to Fraud Loss, Friction, & Exposure Assumptions
| Cost Scenario (Seed `404`) | A: XGB Only | C: Orig 4-Quad | D: Conservative Add. | E: Cost-Sensitive | F: Learned Fusion |
|---|---:|---:|---:|---:|---:|
| Baseline Fixed (`Loss=500, Block=120, Step=5, Aband=3%`) | 74,700.0 | 71,089.4 | 69,483.6 | 46,808.6 | **46,311.2** |
| High Fraud Loss (`Loss=1000, Block=120`) | 145,200.0 | 134,764.4 | 133,908.6 | 77,987.8 | **77,322.4** |
| Low Fraud Loss (`Loss=250, Block=120`) | 39,450.0 | 39,251.9 | 37,271.1 | **27,212.6** | 27,453.2 |
| High False-Block Penalty (`Loss=500, Block=240`) | 78,900.0 | 75,289.4 | 73,683.6 | **48,371.6** | 50,862.0 |
| High Friction / Abandonment (`Step=12, Aband=8%`) | 74,700.0 | 74,996.4 *(worse than A)* | 69,889.6 | 51,359.8 | **50,163.2** |
| Amount-Proportional (`25%` of amt, `[100, 2500]`) | 135,671.0 | 129,444.3 | 127,932.6 | 65,859.5 | **62,932.5** |

### Key Break-Even Findings
1. Under **high step-up friction/abandonment** (`Step=12, Aband=8%`), Strategy C (`74,996.4`) becomes **worse than standalone XGBoost (`74,700.0`)**, whereas Strategy D (`69,889.6`) remains cost-saving because it suppresses noisy single-indicator challenges.
2. Expected-cost optimization (**Strategies E & F**) consistently lowers modeled cost across **all** tested effectiveness levels (`25%–100%`) and cost regimes on UPI v2, at the trade-off of higher overall `STEP_UP_AUTH` volume (`~4.2%–4.3%` vs. `0.79%` in D).
