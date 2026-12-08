# Dual-Layer Scam & Drift Guard — Final Project Acceptance Report

**Workspace:** `D:\Dev\Projects\dual-layer-scam-guard`  
**Status:** Development Frozen (Phase 7F Acceptance Complete)  
**Active Default Champion:** `v1.0.0` (`C_original_four_quadrant:v1.0`)

---

## 1. Project Objective

Build an end-to-end, reproducible, explainable hybrid fraud detection and operational monitoring platform demonstrating practical ML engineering across data validation, leak-free feature engineering, calibrated supervised classification (XGBoost), unsupervised behavioral anomaly detection (Isolation Forest), local attribution (TreeSHAP), decision policy optimization, durable ACID persistence, 7-state drift monitoring, and versioned champion–challenger lifecycle management.

> **Honesty & Scope Statement:** This platform evaluates synthetic UPI datasets and public benchmark datasets (`PaySim` and `Feedzai BAF`). It does **not** claim real-world zero-day fraud capture guarantees, banking-grade compliance, or production/cloud deployment readiness.

---

## 2. Complete System Architecture

```mermaid
flowchart LR
    Client["Client / Simulator / Ops Console"] -->|"POST /v1/score"| API["FastAPI Service (Uvicorn)"]
    API --> Idemp["Canonical Payload SHA-256 Guard"]
    Idemp --> Hist["SQLiteTransactionHistoryStore\n(Attempted Velocity vs Completed Spend)"]
    Hist --> FT["FeatureTransformer (27 Deterministic Features)"]
    FT --> L1["Layer 1: Calibrated XGBoost"]
    FT --> L2["Layer 2: PCA(21) + Isolation Forest"]
    FT --> SHAP["Preloaded TreeSHAP (Top-3 Drivers)"]
    L1 --> Fusion["PolicyRegistry / Bundle Fusion"]
    L2 --> Fusion
    Fusion --> DB[("SQLite WAL / PostgreSQL\ntransactions + prediction_logs + history")]
    Shadow["Optional Shadow Challenger\n(In-Memory Only)"] -.-> Fusion
    DB --> Mon["7-State Evidence Monitor\n(Quality Gate + BH-FDR + Alerts + Versioned Feedback)"]
    Ref["Month 5 Reference Baseline"] --> Mon
    Mon --> Dash["Streamlit 6-Tab Operations Console"]
    API --> Dash
```

Core packages under `src/scam_guard/`:
- `data/`: causal v2 generator (`generate_v2.py`), legitimate challenge generator (`challenge_legit.py`), PaySim & Feedzai BAF adapters (`adapters.py`), schema validator (`validate.py`).
- `features/`: `FeatureTransformer` (`transformer.py`), persistent chronological `SQLiteTransactionHistoryStore` (`history_store.py`).
- `training/`: chronological splitter (`split.py`), baselines (`train_baselines.py`), calibrated XGBoost (`train_xgb.py`), legit-only PCA + Isolation Forest (`train_anomaly.py`), metrics & plots (`evaluate.py`), local D-drive SQLite MLflow tracker (`mlflow_tracker.py`).
- `decision/`: expected-cost model (`cost_model.py`), context extractor (`context.py`), Strategies `A`–`F` (`policies.py`), runtime `PolicyRegistry` (`registry.py`).
- `inference/`: SHA-256 verified bundle loader (`loader.py`), 4-quadrant fusion (`fusion.py`), TreeSHAP explainer (`explainer.py`), thread-safe single + vectorized batch + shadow scoring engine (`engine.py`).
- `api/`: FastAPI lifespan & CORS (`main.py`), `X-Admin-Key` auth (`dependencies.py`), idempotency hashing (`idempotency.py`), Pydantic v2 strict contracts (`schemas.py`), scoring/monitoring/lifecycle routes (`routes.py`).
- `lifecycle/`: immutable bundle packager (`bundle.py`), atomic champion–challenger registry (`registry.py`), CLI (`cli.py`).
- `monitoring/`: SQLAlchemy 2.0 ORM + WAL/FK/retry layer (`db.py`), data quality checks (`quality.py`), 7-state BH-FDR drift engine (`drift_job.py`), persistent alert lifecycle (`alerts.py`), graceful shutdown polling worker (`worker.py`).

---

## 3. Final Feature Inventory (27 Online Features)

Computed identically across offline batches (`transform_dataframe`) and online requests (`transform_single`):
1. `log_amount`, `amount_to_avg_ratio`, `log_amount_ratio`, `velocity_burst_ratio`
2. `log_seconds_since_last`, `log_account_age`, `hour_sin`, `hour_cos`
3. `is_foreign_ip`, `is_new_device`, `is_geo_jump`, `risk_interaction`
4. `tx_count_10m`, `tx_count_24h`
5. Channel one-hot (`5`): `channel_UPI`, `channel_CARD_ECOM`, `channel_CARD_POS`, `channel_NETBANKING`, `channel_WALLET`
6. Merchant one-hot (`8`): `merchant_groceries`, `merchant_electronics`, `merchant_travel`, `merchant_utilities`, `merchant_jewelry`, `merchant_gaming`, `merchant_transfers`, `merchant_dining`

---

## 4. Dataset Descriptions

1. **Synthetic UPI Baseline (`data/raw/transactions.parquet`, Phase 1–6):** `50,000` transactions (`600` fraud, `1.2%`); chronological split `train=31,250` (Months 0–4), `val=6,250` (Month 5 / drift reference), `test=12,500` (Months 6–7). Used to train Champion `v1.0.0`.
2. **Synthetic Causal UPI (`v2`, Phase 7C/7D):** Multi-seed ~50k-row causal streams with point-in-time rolling history ledgers and 5 unseen fraud archetypes: **3 Development Seeds `[101, 202, 303]`** for policy calibration and **3 Fresh Final Seeds `[404, 505, 606]`** for frozen holdout evaluation.
3. **PaySim (`data/raw/paysim/PS_20174392719_1491204439457_log.csv`):** `6,362,620` rows (`8,213` fraud), evaluated chronologically (`step <= 350` train, `351–400` cal, `401–450` thr, `> 450` test `N=347,903`) under P1 (with pre-tx balances) and P2 (balance-quirk-free).
4. **Feedzai BAF (`data/raw/baf/Base.csv`):** `1,000,000` bank-account opening applications (`11,029` fraud), evaluated chronologically (`N=205,011` test, `57` features). Variants I–V excluded as instructed.

> **Important Non-Comparability Note:** `v1.0.0` (Phase 1–6 dataset) and `v2.x` policies (Phase 7D causal v2 dataset) evaluate on structurally different data distributions and must **not** be directly compared on raw recall or cost numbers.

---

## 5. Verified ML Evaluation Results (Reconciled)

All metrics distinguish **Strict Block Recall** (`HARD_BLOCK` fraud capture), **Total Intervened Recall** (`HARD_BLOCK + MANUAL_REVIEW + STEP_UP_AUTH` flags—not guaranteed prevention), **False Block Rate** (`fp_block / legit`), **Legitimate-Only Intervention Rate** (`fp_intervened / legit`), **Overall Intervention Rate** (`total_intervened / total_rows`), and **Simulated Business Cost** (assumed synthetic penalty weights).

### Champion `v1.0.0` (`N=12,500` Phase 1–6 Holdout)
- **Calibrated XGBoost (L1):** PR-AUC `0.97815`, ROC-AUC `0.99970`, precision `0.90850`, strict block recall `0.92667`, FPR `0.00113`, standalone cost `7,180.0`.
- **Isolation Forest + PCA(21) (L2):** PR-AUC `0.40660`, ROC-AUC `0.97491`, strict block recall `0.73333`, FPR `0.01919`.
- **Hybrid 4-Quadrant (`C_original_four_quadrant:v1.0`):** Strict block recall `0.92667`, total intervened recall `0.94000`, false block rate `0.00113`, legit-only intervention rate `0.01984`, overall intervention rate `0.03088`, simulated cost `7,335.0`.

### External Benchmarks (Phase 7B)
- **PaySim P2 (`N=347,903`):** Standalone XGBoost PR-AUC `0.61171`, ROC-AUC `0.97504`, precision `0.73978`, strict block recall `0.42427`, cost `965,020` -> Hybrid total intervened recall `0.52630`, simulated cost `851,565.0` (`7,675` disagreements).
- **Feedzai BAF `Base.csv` (`N=205,011`):** Standalone XGBoost PR-AUC `0.19296`, ROC-AUC `0.89250`, precision `0.26591`, strict block recall `0.24531`, cost `1,319,880.0` -> Hybrid total intervened recall `0.26581` (`5,490` extra interventions for `+59` frauds; PCA IsoForest PR-AUC `0.01554`). **Conclusion:** Standalone XGBoost (`Strategy A`) is preferred for static non-sequential domains.

### Phase 7D Causal v2 Cohort (Dev Seeds `[101, 202, 303]` vs. Fresh Final Seeds `[404, 505, 606]`)

| Strategy | Cohort | Strict Block Recall | Total Intervened Recall | False Block Rate | Legit-Only Int. Rate | Overall Int. Rate | Simulated Cost (Mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| `A_xgb_only` | Dev `[101,202,303]` | 0.7091 | 0.7091 | 0.00356 | 0.00356 | 0.01995 | 73,580.0 |
| `D_conservative_additive` | Dev `[101,202,303]` | 0.7091 | 0.7624 | 0.00356 | 0.00856 | 0.02608 | 65,035.3 |
| `E_cost_sensitive` | Dev `[101,202,303]` | 0.7084 | 0.9141 | 0.00361 | 0.03884 | 0.05918 | 45,059.3 |
| `A_xgb_only` | Fresh `[404,505,606]` | 0.7094 | 0.7094 | 0.00331 | 0.00331 | 0.01978 | 72,980.0 |
| `C_original_four_quadrant` | Fresh `[404,505,606]` | 0.7094 | 0.7442 | 0.00331 | 0.02253 | 0.03937 | 69,705.3 |
| **`D_conservative_additive`** | Fresh `[404,505,606]` | 0.7094 | 0.7545 | 0.00331 | **0.00785** | **0.02527** | 65,914.6 |
| `E_cost_sensitive` | Fresh `[404,505,606]` | 0.7198 | 0.9082 | 0.00327 | 0.04341 | 0.06359 | 45,971.7 |
| `F_learned_fusion` | Fresh `[404,505,606]` | 0.7146 | 0.9031 | 0.00391 | 0.04214 | 0.06223 | 47,554.4 |

*(Full 6-strategy tables appear in `docs/final_evaluation.md` and `reports/phase7f/metric_reconciliation_addendum.md`.)*

---

## 6. Operational Performance (`reports/phase7f/final_benchmarks.json`)

Measured cleanly on Windows 11 (`Intel64`, 16 logical CPUs, Python `3.12.10`, 30 warmup runs, `tracemalloc` strictly excluded from timed loops):
- **Feature + Context Extraction:** `0.0450 ms` p50 (`22,168.2 rps`)
- **XGBoost L1:** `1.0447 ms` p50 (`944.79 rps`)
- **Isolation Forest L2:** `8.0018 ms` p50 (`123.65 rps`)
- **TreeSHAP (`top_k=3`):** `1.0034 ms` p50 (`964.11 rps`)
- **Decision Engine:** `0.0560 ms` p50 (`17,771.14 rps`)
- **Full In-Process Scoring:** `10.1672 ms` p50 / `11.1112 ms` p95 / `16.5125 ms` p99 (`97.52 rps`)
- **Vectorized Batch (`N=100`):** `18.566 ms` (`5,386.19 rps`)
- **Isolated DB Write + WAL Storage:** `0.8105 ms` p50 (`2,239.1 bytes/tx`)
- **Live Uvicorn HTTP + Atomic SQLite:** `16.3699 ms` p50 (`60.11 rps` sequential; `83.3484 ms` p50 / `47.04` wall rps across 8 concurrent threads)
- **Isolated Memory Pass (`50` tx) & Cold Start:** `132.76 KB` current / `222.74 KB` peak traced; cold engine `1,782.25 ms`, live Uvicorn startup `3,510.45 ms`.

---

## 7. Test, E2E Demo & Database Integrity Verification

- **Complete Automated Pytest Suite:** **49 passed, 0 failed, 0 skipped** across `tests/unit` and `tests/integration`. Note: Windows sandbox blocks loopback sockets required by `TestClient`'s AnyIO blocking portal; tests run cleanly with loopback access enabled.
- **13-Step Isolated Live E2E Demonstration (`reports/phase7f/final_acceptance_verification.json`):** `all_13_steps_passed: true` against temporary `.cache/final_demo.db` & `.cache/final_demo_registry`:
  1. FastAPI startup & `/v1/health` (`v1.0.0` active)
  2. Live Streamlit startup & `/_stcore/health`
  3. Normal scoring (`APPROVE`)
  4. Suspicious scoring (`HARD_BLOCK`)
  5. Top-3 SHAP risk drivers verified (`is_foreign_ip`, `tx_count_24h`, `amount_to_avg_ratio`)
  6. Persistent prediction logging verified via `/v1/predictions/{id}`
  7. Duplicate transaction idempotency (`200` replay + `409` payload conflict)
  8. Append-only versioned feedback (`feedback_version=1`, `CONFIRMED_FRAUD`)
  9. Drift wave simulation + monitoring trigger (`RETRAIN_RECOMMENDED`, `3` persistent alerts generated)
  10. Candidate D (`v2.0.0-conservative-d`) promotion, live scoring, and rollback to `v1.0.0`
  11. Candidate E (`v2.1.0-cost-e`) promotion, live scoring, and rollback to `v1.0.0`
  12. Champion–challenger shadow scoring (`v1.0.0` decision + in-memory `shadow_model_version=v2.0.0-conservative-d`)
  13. Clean termination of demo FastAPI & Streamlit processes (confirmed `poll() is not None`).
- **Original Database Integrity Audit (Read-Only `?mode=ro&immutable=1`):**
  - `data/scam_guard.db`: File size (`90,112` bytes) and logical rows (`prediction_logs=0`, `feedback_records=0`, `drift_reports=0`, `model_registry=1` matching `v1.0.0` @ `2026-12-03T13:47:09.175599+00:00`, `PRAGMA quick_check=ok`) match Phase 1–6 initialization; SHA-256 changed solely because SQLite format header bytes `18–19` switched to WAL mode (`2, 2`) when an earlier unconfigured CLI call opened the default URL prior to redirecting `config.py` to `scam_guard_v7e.db`. Limitation: no pre-existing external `.bak` dump existed beyond the initial SHA-256 size/hash record.
  - `data/scam_guard_v7e.db`: `200,704` bytes, `PRAGMA quick_check=ok`; contains `10` Phase 7E/7F tables with `model_registry=2` and `admin_audit_events=3` written by Phase 7F smoke/unit runs prior to adding unit-test `DATABASE_URL` isolation.

---

## 8. Model Registry Status

- **Active Champion (unchanged):** `v1.0.0` (`C_original_four_quadrant:v1.0`)
- **Registered Candidates (not auto-promoted):**
  - `v2.0.0-conservative-d` (`D_conservative_additive:p7d-frozen-v1`) — recommended initial low-friction candidate for UPI acceptance testing
  - `v2.1.0-cost-e` (`E_cost_sensitive:p7d-frozen-v1`) — higher-intervention cost-sensitive candidate
- **MLflow Local Tracking:** Verified runs in `sqlite:///D:/Dev/Projects/dual-layer-scam-guard/.cache/mlflow.db` (`experiment_id=1`, `FINISHED` status).

---

## 9. Known Limitations & Remaining Optional Deployment Tasks

- **Known Limitations:** Synthetic UPI datasets do not guarantee real-world zero-day fraud capture; single-node SQLite + shared `X-Admin-Key` + SHA-256-checked `.joblib` artifacts do not substitute for OAuth2/mTLS RBAC, KMS-signed ONNX/XGBoost-JSON bundles, and managed HA PostgreSQL required in real banking environments.
- **Pending Optional Deployment Task:** Docker runtime build & Compose verification (`compose.yaml` + `docker/Dockerfile.*`) remains **Pending / Not Verified** because `docker --version` returned `DOCKER_NOT_FOUND` (Docker/WSL2 was intentionally not installed; estimated ~2–3 GB image storage would target `C:` WSL2 VHDX unless configured to `D:` first).

---

## 10. Exact User Launch & Demonstration Commands (Windows PowerShell)

```powershell
# 1. Open workspace and activate virtual environment
cd D:\Dev\Projects\dual-layer-scam-guard
.\.venv\Scripts\Activate.ps1

# 2. Start FastAPI backend (Terminal 1)
$env:DATABASE_URL="sqlite:///./data/scam_guard_v7e.db"
uvicorn scam_guard.api.main:app --host 127.0.0.1 --port 8000

# 3. Start Streamlit Dashboard (Terminal 2)
.\.venv\Scripts\Activate.ps1
streamlit run dashboard/app.py --server.port 8501

# 4. Optional: Start scheduled drift worker (Terminal 3)
.\.venv\Scripts\Activate.ps1
$env:DATABASE_URL="sqlite:///./data/scam_guard_v7e.db"
python -m scam_guard.monitoring.worker

# 5. Run transaction simulations (Terminal 4)
.\.venv\Scripts\Activate.ps1
python simulator/replay.py --mode normal --count 60
python simulator/replay.py --mode zero_day --count 60
python simulator/replay.py --mode drift --count 60 --trigger-drift

# 6. Access UI & API docs in browser
# Streamlit Ops Console: http://127.0.0.1:8501
# FastAPI Swagger UI:    http://127.0.0.1:8000/docs

# 7. View local D-drive MLflow experiments UI (optional terminal)
mlflow ui --backend-store-uri sqlite:///D:/Dev/Projects/dual-layer-scam-guard/.cache/mlflow.db --host 127.0.0.1 --port 5000

# 8. Inspect model registry CLI
python -m scam_guard.lifecycle.cli active
python -m scam_guard.lifecycle.cli list
python -m scam_guard.lifecycle.cli compare v2.0.0-conservative-d

# 9. Run complete automated test suite
.\.venv\Scripts\python.exe -m pytest tests/unit tests/integration -v -o faulthandler_timeout=30

# 10. Safely shut down all services
# Press Ctrl+C in each running FastAPI, Streamlit, MLflow UI, or worker terminal.
```
