# Implementation Audit & Metric Reconciliation (Phase 7A)

**Audit Scope:** Complete inspection of the six-phase **Dual-Layer Scam & Drift Guard** implementation at `D:\Dev\Projects\dual-layer-scam-guard` prior to any Phase 7 code changes.  
**Verification Sources:** Direct inspection of source modules, `artifacts/evaluation_report.json`, `artifacts/feature_metadata.json`, `reports/phase7a/phase7a_diagnostics.json`, and automated test execution (`18 passed`).

---

## 1. Component-by-Component Implementation Audit (Task 1)

| Component | Status | Actual Observed Implementation & Gaps |
|---|---|---|
| **Dataset Generation** (`src/scam_guard/data/generate_data.py`) | **Implemented (with realism gaps)** | Generates 50,000 rows across `month` 0–7 (`6,250` rows/month, `1.20%` fraud rate, subtle Month 6–7 drift). **Gap:** Behavioral history fields (`tx_count_10m`, `tx_count_24h`, `seconds_since_last_tx`, `avg_amount_30d`) are sampled independently rather than computed chronologically from each account's prior rows (`100%` timestamp delta mismatch on sampled account). Fraud archetypes create overly clean univariate separation. |
| **Dataset Adapters** (`src/scam_guard/data/adapters.py`) | **Implemented (unvalidated on real external files)** | Implements `SyntheticUPIAdapter`, `BAFDatasetAdapter`, and `PaySimAdapter` with documented limitations. **Gap:** Only `SyntheticUPIAdapter` has been executed against actual data; `BAFDatasetAdapter` and `PaySimAdapter` have not yet been validated on downloaded Feedzai BAF or Kaggle PaySim datasets, and proxy mappings (e.g., `BAF.velocity_6h / 36`) need dataset-specific verification. |
| **Feature Transformer** (`src/scam_guard/features/transformer.py`) | **Implemented** | Deterministic 27-feature transformer (`FeatureTransformer`) supporting `transform_dataframe` and `transform_single`. Batch-vs-single-row parity verified to `atol=1e-9` in `tests/unit/test_feature_parity.py`. Unknown categories map safely to all-zero OHE columns. |
| **Transaction History Store** (`src/scam_guard/features/history_store.py`) | **Partially Implemented** | Defines `TransactionHistoryStore` ABC and `InMemoryHistoryStore`. **Gap:** Not wired into FastAPI scoring routes, simulation pipelines, or dataset generation; no durable SQLite/DB-backed implementation exists yet; no out-of-order event protection. |
| **Chronological Splitting** (`src/scam_guard/training/split.py`) | **Implemented (with validation reuse caveat)** | Strictly splits Months 0–4 (`train`, `31,250`), Month 5 (`val` + `reference.parquet`, `6,250`), Months 6–7 (`test`, `12,500`) sorted chronologically. **Gap:** Month 5 is reused simultaneously for early-stopping eval, probability calibration, threshold tuning, and drift reference. |
| **Baseline Training** (`src/scam_guard/training/train_baselines.py`) | **Implemented** | Trains `StandardScaler + LogisticRegression(class_weight="balanced")` and `RandomForestClassifier(class_weight="balanced_subsample")`, tunes thresholds on Month 5 targeting `FPR <= 0.015`, evaluates val and test. |
| **XGBoost Training & Calibration** (`src/scam_guard/training/train_xgb.py`) | **Implemented** | Trains `XGBClassifier(tree_method="hist")` with `scale_pos_weight = 30875 / 375 = 82.3333` computed strictly on train. Calibrates via `CalibratedClassifierCV(FrozenEstimator(raw_model), method="sigmoid")` on Month 5. **Gap:** Calibration and threshold selection share the exact same Month 5 split (only 75 fraud rows), and no Brier score or calibration curve is logged. |
| **Isolation Forest Training** (`src/scam_guard/training/train_anomaly.py`) | **Implemented** | Fits strictly on `X_train[y_train == 0]` (`30,875` legit rows). Normalizes `-decision_function(X)` via 5th and 99.5th percentiles of legitimate Month 5 rows; sets `iso_threshold` at 98th percentile (`0.702476`). |
| **PCA Experiments** (`src/scam_guard/training/train_anomaly.py`) | **Implemented** | Compares `StandardScaler + IsolationForest` (`without_pca`) vs. `StandardScaler + PCA(0.95) + IsolationForest` (`with_pca`, 21 components, `95.847%` variance). Selects empirically via validation PR-AUC (prefers PCA if within `0.005`). |
| **Fusion Engine** (`src/scam_guard/inference/fusion.py`) | **Partially Implemented (Needs Improvement)** | Implements 4-Quadrant rules (`APPROVE`, `STEP_UP_AUTH`, `MANUAL_REVIEW`, `HARD_BLOCK`). **Gaps:** (1) `MANUAL_REVIEW` got `0` hits on both val and test because sigmoid calibration pushed probabilities outside `[0.55688, 0.79555)` with `iso_flagged=True`. (2) Hybrid business cost (`7,335.0`) is worse than standalone XGBoost (`7,180.0`) because `STEP_UP_AUTH` generated `231` legit friction hits (`+1,155`) for `2` extra fraud catches (`-1,000`). (3) Cost evaluator assumes 100% intervention effectiveness and ignores intervention costs on true-fraud rows. |
| **SHAP Explainability** (`src/scam_guard/inference/explainer.py`, `run_pipeline.py`) | **Implemented** | Preloads `shap.TreeExplainer(raw_xgb)` once at API startup; returns top-3 features with values, SHAP log-odds impacts, and directions. Global mean \|SHAP\| saved to `artifacts/shap_global.json` and `artifacts/shap_summary.png`. **Note:** Explains uncalibrated raw log-odds rather than calibrated probabilities (standard TreeSHAP behavior, should be documented). |
| **FastAPI Endpoints** (`src/scam_guard/api/routes.py`, `main.py`, `schemas.py`) | **Implemented (with persistence durability gap)** | Strict Pydantic v2 `extra="forbid"`, lifespan preloading, `/`, `/v1/health`, `/v1/score`, `/v1/score/batch`, `/v1/predictions/recent`, `/v1/predictions/{id}`, `/v1/metrics`, `/v1/models`, `/v1/feedback`, `/v1/admin/thresholds` (`X-Admin-Key`), `/v1/simulate`, `/v1/monitoring/drift/*`. **Gap:** `/v1/score` persists via non-durable `BackgroundTasks`; duplicate `transaction_id` silently returns `200` with old DB state unreturned or skipped without explicit idempotency contract. |
| **Database Persistence** (`src/scam_guard/monitoring/db.py`) | **Partially Implemented** | SQLAlchemy 2.0 ORM (`prediction_logs`, `feedback_records`, `drift_reports`, `model_registry`) working on SQLite locally (`data/scam_guard.db`). **Gaps:** No `decision_policy_version` or `threshold_config_version` columns; no `history_events` table; `BackgroundTasks` may drop writes on crash; Alembic is installed in `.venv` but no migration scripts exist. |
| **Drift Monitoring** (`src/scam_guard/monitoring/drift_job.py`, `worker.py`) | **Partially Implemented (Flawed Policy Semantics)** | Runs KS-test + PSI (numeric), Chi-square + proportion shift (categorical), Evidently HTML report, and `layer_disagreement_rate`. **Gaps:** (1) Directly emits `RETRAIN_REQUIRED` on covariate shift or disagreement alone without verified outcome degradation. (2) No missing-value drift check. (3) No multiple-testing correction (e.g., Bonferroni/Benjamini-Hochberg) or alert suppression/deduplication. (4) Feedback metrics in `/v1/metrics` ignore selection bias / unreviewed rows. |
| **Simulation Scenarios** (`src/scam_guard/simulation.py`, `simulator/replay.py`) | **Implemented (Synthetic Tuning Caveat)** | Implements `normal`, `zero_day`, and `drift` waves. **Caveat:** `zero_day` deliberately crafts low-`tx_count_10m` + odd-hour + `is_geo_jump=1` + foreign IP rows that evade Layer 1 while tripping Layer 2 (`100%` disagreement), rather than testing natural held-out fraud archetypes. |
| **Automated Tests** (`tests/unit/`, `tests/integration/`) | **Partially Implemented** | 18 passing tests covering validation, parity, fusion, drift, and core API routes. **Missing:** Temporal leakage tests, out-of-order/cold-start history tests, duplicate transaction ID idempotency tests, missing-model/DB-error handling tests, `MANUAL_REVIEW` API integration tests, latency/throughput benchmarks. |
| **Docker Configuration** (`docker/*`, `compose.yaml`) | **Config Written Only (Not Built/Executed)** | Dockerfiles and `compose.yaml` exist and YAML syntax was validated, **but no images have been built, no containers run, and PostgreSQL integration has not been executed** (Docker Desktop is not installed). |
| **MLflow Integration** (`src/scam_guard/training/run_pipeline.py`) | **Partially Implemented** | Graceful offline fallback works (`mlflow_logged: false` in `evaluation_report.json`). **Gap:** No local D-drive MLflow tracking store (`sqlite:///./mlflow.db` or `./mlruns`) configured when HTTP server is offline; no candidate-model registry/promotion/rollback workflow. |

---

## 2. Exact Metric Reconciliation (Task 3)

Verified by re-evaluating saved artifacts (`xgb_calibrated.joblib`, `anomaly_pipeline.joblib`, `feature_metadata.json`) directly against `data/processed/train.parquet`, `val.parquet`, and `test.parquet` (`recompute_matches_saved == True`).

### 2.1 Exact Partition Counts
| Split | Months | Total Rows | Confirmed Fraud (`is_fraud=1`) | Confirmed Legit (`is_fraud=0`) | Fraud Rate |
|---|---|---:|---:|---:|---:|
| Train | 0–4 | 31,250 | 375 | 30,875 | 1.200% |
| Validation & Reference | 5 | 6,250 | 75 | 6,175 | 1.200% |
| Holdout Test | 6–7 | 12,500 | 150 | 12,350 | 1.200% |
| **Total** | **0–7** | **50,000** | **600** | **49,400** | **1.200%** |

### 2.2 Supervised & Unsupervised Model Confusion Matrices (Holdout Test Set, `n=12,500`)
All operating thresholds were selected on **Month 5 Validation** targeting `FPR <= 0.015` (supervised) or `98th percentile` of legit validation scores (Isolation Forest). Notice **Validation FPR** vs. **Observed Test FPR** differ slightly due to Month 6–7 temporal shift:

| Model | Val Threshold | Val FPR | Test FPR | TP | TN | FP | FN | Precision | Recall | Recall@2%FPR | PR-AUC | ROC-AUC | Standalone Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.95000 | 0.00745 | 0.00696 | 133 | 12,264 | 86 | 17 | 0.60731 | 0.88667 | 0.98667 | 0.83199 | 0.99689 | 18,820.0 |
| Random Forest | 0.74189 | 0.00211 | 0.00235 | 134 | 12,321 | 29 | 16 | 0.82209 | 0.89333 | 1.00000 | 0.93034 | 0.99911 | 11,480.0 |
| **XGBoost (Calibrated)** | **0.79555** | **0.00130** | **0.00113** | **139** | **12,336** | **14** | **11** | **0.90850** | **0.92667** | **1.00000** | **0.97815** | **0.99970** | **7,180.0** |
| Isolation Forest (No PCA) | 0.70376 | 0.02008 | 0.01903 | 125 | 12,115 | 235 | 25 | 0.34722 | 0.83333 | 0.83333 | 0.39712 | 0.98514 | 40,700.0 |
| Isolation Forest (With PCA) | 0.70248 | 0.02008 | 0.01919 | 110 | 12,113 | 237 | 40 | 0.31700 | 0.73333 | 0.74667 | 0.40660 | 0.97491 | 48,440.0 |

> **Correction Note:** Earlier summary wording (`Recall = 100%`) referred to **Recall@2%FPR = `1.0000`**, whereas XGBoost's thresholded recall at `xgb_threshold = 0.79555` is **`0.92667` (`139 / 150`)** with `11` missed frauds (`FN=11`).

### 2.3 Hybrid Decision Engine Per-Action Breakdown

#### Month 5 Validation (`n=6,250`, `75` fraud / `6,175` legit)
| Action | Total | Confirmed Fraud (`is_fraud=1`) | Confirmed Legit (`is_fraud=0`) |
|---|---:|---:|---:|
| `APPROVE` | 6,048 | 4 | 6,044 |
| `STEP_UP_AUTH` | 128 | 5 | 123 |
| `MANUAL_REVIEW` | 0 | 0 | 0 |
| `HARD_BLOCK` | 74 | 66 | 8 |

#### Holdout Test Months 6–7 (`n=12,500`, `150` fraud / `12,350` legit)
| Action | Total | Confirmed Fraud (`is_fraud=1`) | Confirmed Legit (`is_fraud=0`) |
|---|---:|---:|---:|
| `APPROVE` | 12,114 | 9 | 12,105 |
| `STEP_UP_AUTH` | 233 | 2 | 231 |
| `MANUAL_REVIEW` | 0 | 0 | 0 |
| `HARD_BLOCK` | 153 | 139 | 14 |

#### Quadrant Breakdown (Test)
- `HIGH_XGB_HIGH_ISO`: `114` total (`108` fraud, `6` legit) -> `HARD_BLOCK`
- `HIGH_XGB_LOW_ISO`: `39` total (`31` fraud, `8` legit) -> `HARD_BLOCK`
- `LOW_XGB_HIGH_ISO`: `233` total (`2` fraud, `231` legit) -> `STEP_UP_AUTH` (`0` in `MANUAL_REVIEW`)
- `LOW_XGB_LOW_ISO`: `12,114` total (`9` fraud, `12,105` legit) -> `APPROVE`

### 2.4 Why `MANUAL_REVIEW` Equals Zero (`0`)
In `fusion.py`, `MANUAL_REVIEW` triggers **only** when **both**:
1. `xgb_prob` falls inside the borderline band `[borderline_floor, xgb_threshold)` = `[0.556884, 0.795548)`, **AND**
2. `iso_score >= iso_threshold` (`0.702476`).

Inspection of the calibrated XGBoost probabilities shows sigmoid calibration produces sharp bimodal separation (`p98 = 0.001098`, `p99 = 0.888828` on test):
- **Validation:** Only `2` rows fell in `[0.556884, 0.795548)`, and **`0` of those `2`** were `iso_flagged`.
- **Test:** Only `11` rows fell in `[0.556884, 0.795548)`, and **`0` of those `11`** were `iso_flagged`.

Thus, `MANUAL_REVIEW` is reachable in unit tests (`test_fusion.py`) but functionally unreachable on the current dataset under sigmoid calibration + `manual_review_ratio = 0.70`.

### 2.5 Exact Business Cost Formula & Units
In `src/scam_guard/training/evaluate.py` and `config/thresholds.yaml`, business cost is measured in **abstract cost units** (`missed_fraud_cost = 500.0`, `false_block_cost = 120.0`, `manual_review_cost = 25.0`, `step_up_auth_cost = 5.0`):

$$\text{Cost}_{\text{current}} = 500 \cdot N_{\text{fraud, APPROVE}} + 120 \cdot N_{\text{legit, HARD\_BLOCK}} + 25 \cdot N_{\text{legit, MANUAL\_REVIEW}} + 5 \cdot N_{\text{legit, STEP\_UP\_AUTH}}$$

- **XGBoost Standalone (Test):** `11 * 500 + 14 * 120 = 5,500 + 1,680 = 7,180.0`
- **Hybrid Fusion (Test):** `9 * 500 + 14 * 120 + 0 * 25 + 231 * 5 = 4,500 + 1,680 + 1,155 = 7,335.0`
- **Why Hybrid Lost to XGBoost (`+155.0`):** `STEP_UP_AUTH` rescued `2` frauds (`-1,000` saved) at the cost of challenging `231` legitimate transactions (`+1,155` friction). Furthermore, the current formula **omits intervention cost on true-fraud rows** (`2 * 5 = 10.0`) and **optimistically assumes 100% of `STEP_UP_AUTH` and `MANUAL_REVIEW` interventions prevent fraud**—both assumptions must be corrected in Phase 7D.
