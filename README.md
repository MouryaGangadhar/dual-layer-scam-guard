# Dual-Layer Scam & Drift Guard

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://dual-layer-scam-guard.streamlit.app/)
[![CI](https://github.com/MouryaGangadhar/dual-layer-scam-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/MouryaGangadhar/dual-layer-scam-guard/actions/workflows/ci.yml)

**Live Demo:** https://dual-layer-scam-guard.streamlit.app/ *(Free ₹0 Streamlit Community Cloud deployment — standalone read-only `v1.0.0` inference & TreeSHAP explorer; see [Cloud vs. Full-Stack Scope](#streamlit-community-cloud-deployment-free-0-standalone-demo))*

An explainable, hybrid machine learning platform for real-time financial fraud detection, combining calibrated supervised classification, unsupervised behavioral anomaly detection, cost-sensitive fusion policies, local TreeSHAP attribution, strict input validation, atomic persistence, champion–challenger lifecycle management, and evidence-based 7-state drift monitoring.

> **Portfolio & Scope Notice:** This is an ML engineering portfolio demonstration, **not** a production banking system. Evaluated datasets include synthetic UPI streams (Phase 1–6 and Phase 7C causal v2) and public benchmarks (PaySim and Feedzai Bank Account Fraud `Base.csv`). Strong metrics on synthetic/benchmark cohorts do **not** guarantee real-world production fraud capture; `Total Intervened Recall` includes challenge/review flags (`STEP_UP_AUTH` / `MANUAL_REVIEW`), and business costs reflect assumed simulation weights. The public cloud demo at `dual-layer-scam-guard.streamlit.app` runs standalone in-process scoring only and omits database persistence, drift monitoring, MLflow, and admin operations available in the full local/Docker Compose stack.

---

## 1. System Architecture & Data Flow

```mermaid
flowchart LR
    Client["Client / Swagger UI / Simulator / Ops Console"] -->|"POST /v1/score or /v1/score/batch"| Schema["Pydantic Strict Contract\n(Placeholder, Finite & Country Guards;\nGenuine Unseen Categories Preserved)"]
    Schema -->|"HTTP 422 on Invalid Input"| Reject["Zero Inference & Zero DB Writes"]
    Schema -->|"Valid Payload"| Idemp["Payload SHA-256 Idempotency Guard\n(200 Replay / 409 Conflict)"]
    Idemp --> Hist["SQLiteTransactionHistoryStore\n(Causal Attempted vs Completed Spend;\nReject or Quarantine Late Events)"]
    Hist --> FT["Stateless FeatureTransformer\n(Frozen 27-Feature Schema)"]
    FT --> L1["Layer 1: Calibrated XGBoost"]
    FT --> L2["Layer 2: PCA(21) + Isolation Forest"]
    FT --> SHAP["Preloaded TreeSHAP (Top-3 Drivers)"]
    L1 --> Fusion["PolicyRegistry Fusion\n(Champion v1.0.0 Policy C / Candidates D & E)"]
    L2 --> Fusion
    Fusion --> AtomicDB[("ACID SQLite WAL / PostgreSQL\ntransactions + prediction_logs + history")]
    Shadow["Optional Shadow Challenger\n(In-Memory Only, Zero Duplicate Writes)"] -.-> Fusion
    AtomicDB --> Mon["7-State Evidence Monitor\n(Quality + device_id + BH-FDR + Window Fingerprint\n+ Mature-Cohort Verified Performance)"]
    Ref["Month 5 Reference Baseline"] --> Mon
    Mon --> Dash["Streamlit 6-Tab Operations Console"]
    Schema -.->|"Shared Validator"| PyEngine["Direct Python Engine\n(score_transaction / score_batch_transactions)"]
```

---

## 2. Key Capabilities

- **Dual-Layer Detection + Cost-Sensitive Policies:** Fuses calibrated supervised XGBoost (Layer 1) with legitimate-only PCA(21) + Isolation Forest (Layer 2) into `APPROVE`, `STEP_UP_AUTH`, `MANUAL_REVIEW`, and `HARD_BLOCK`.
- **Strict Input Validation Without Breaking Unseen Categories:** Rejects empty/whitespace IDs, exact Swagger `"string"` placeholders, non-finite numbers, boolean coercions, malformed `ip_country` codes, and invalid `traffic_mode` values at both HTTP endpoints (`422`) and direct Python entry points (`ValueError`) before any inference or persistence—while accepting genuine unfamiliar categories (`channel`, `merchant_category`, `device_id`) and keeping them observable to data-quality monitoring.
- **Durable ACID Persistence & Idempotency:** Synchronous SQLAlchemy transactions (`WAL`, `foreign_keys=ON`, `run_with_db_retry`), SHA-256 payload idempotency, and persistent per-account rolling history separating attempted fraud bursts from completed spend baselines.
- **Evidence-Based 7-State Drift & Quality Monitoring:** Benjamini–Hochberg FDR + PSI/Cohen's d/TVD covariate drift, `device_id` & schema quality gating, deterministic SHA-256 window fingerprinting with configurable `25`-new-row stride gating, cooldown-gated persistent alerts, and explicit `INSUFFICIENT_EVIDENCE` gating when mature verified labels are below threshold (`>= 20` confirmed, `>= 5` fraud positives).
- **Model Lifecycle & Local MLflow Tracking:** Immutable SHA-256 verified model bundles, atomic `os.replace()` champion–challenger promotion/rollback, in-memory shadow evaluation, and local D-drive SQLite MLflow tracking.

---

## 3. Consolidated Model Performance (Actual Evaluated Metrics)

> **Cross-Dataset Non-Comparability:** `v1.0.0` (Phase 1–6 synthetic UPI holdout), Phase 7B external benchmarks (PaySim Config P2 and Feedzai BAF), and Phase 7D `v2.x` policies (Causal v2 fresh seeds `[404, 505, 606]`) evaluate on different datasets, thresholds, and schemas and must **not** be compared directly across rows from different datasets. `Accuracy (Block)` evaluates `HARD_BLOCK` vs. non-block decisions; `—` denotes metrics not separately computed in that benchmark artifact.

| Dataset / Evaluation Cohort | Model / Policy (Thresholds) | Accuracy (Block) | Precision (Block) | Recall (Strict Block / Intervened) | F1 (Block) | PR-AUC | ROC-AUC | FPR / False Block Rate | Overall Intervention Rate | Simulated Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **UPI v1 Holdout** (`N=12,500`, 150 fraud) | Logistic Regression (`thr=0.95`) | 0.99176 | 0.60731 | 0.88667 / — | 0.72087 | 0.83199 | 0.99689 | 0.00696 | — | 18,820.0 |
| **UPI v1 Holdout** (`N=12,500`, 150 fraud) | Random Forest (`thr=0.74189`) | 0.99640 | 0.82209 | 0.89333 / — | 0.85623 | 0.93034 | 0.99911 | 0.00235 | — | 11,480.0 |
| **UPI v1 Holdout** (`N=12,500`, 150 fraud) | **XGBoost Calibrated (`v1.0.0` L1, `0.79555`)** | 0.99800 | 0.90850 | 0.92667 / — | 0.91749 | 0.97815 | 0.99970 | 0.00113 | — | 7,180.0 |
| **UPI v1 Holdout** (`N=12,500`, 150 fraud) | Isolation Forest + PCA(21) (`v1.0.0` L2, `0.70248`) | 0.97784 | 0.31700 | 0.73333 / — | 0.44266 | 0.40660 | 0.97491 | 0.01919 | — | 48,440.0 |
| **UPI v1 Holdout** (`N=12,500`, 150 fraud) | **Hybrid Champion (`v1.0.0`, Policy C)** | 0.99800 | 0.90850 | 0.92667 / **0.94000** | — | — | — | 0.00113 | 0.03088 | 7,335.0 |
| **PaySim Config P2** (`N=347,903`) | Calibrated XGBoost | — | 0.73978 | 0.42427 / — | — | 0.61171 | 0.97504 | 0.00137 | — | 965,020.0 |
| **PaySim Config P2** (`N=347,903`) | Hybrid 4-Quadrant (Policy C) | — | — | 0.42427 / **0.52630** | — | — | — | — | — | 851,565.0 |
| **Feedzai BAF Base** (`N=205,011`) | Calibrated XGBoost *(preferred on BAF)* | — | 0.26591 | 0.24531 / — | — | 0.19296 | 0.89250 | 0.00964 | — | 1,319,880.0 |
| **Feedzai BAF Base** (`N=205,011`) | Hybrid 4-Quadrant (Policy C) | — | — | — / 0.26581 | — | — | — | — | — | 1,318,435.0 |
| **Causal v2 Fresh `[404,505,606]`** | `A_xgb_only` (`xgb=0.5632`) | 0.99000 | 0.83697 | 0.7094 / 0.7094 | 0.76800 | 0.83112 | 0.98423 | 0.00331 | 0.01978 | 72,980.0 |
| **Causal v2 Fresh `[404,505,606]`** | `B_iso_only` (`iso=0.69592`) | 0.96823 | 0.36220 | 0.4759 / 0.4759 | 0.41137 | 0.36760 | 0.88269 | 0.02002 | 0.03065 | 163,526.7 |
| **Causal v2 Fresh `[404,505,606]`** | `C_original_four_quadrant` | 0.99000 | 0.83697 | 0.7094 / 0.7442 | 0.76800 | 0.83112 | 0.98423 | 0.00331 | 0.03937 | 69,705.3 |
| **Causal v2 Fresh `[404,505,606]`** | **`D_conservative_additive` (`v2.0.0-conservative-d`)** | 0.99000 | 0.83697 | 0.7094 / **0.7545** | 0.76800 | 0.83112 | 0.98423 | 0.00331 | **0.02527** | 65,914.6 |
| **Causal v2 Fresh `[404,505,606]`** | `E_cost_sensitive` (`v2.1.0-cost-e`) | 0.99028 | 0.84038 | 0.7198 / **0.9082** | 0.77548 | 0.82901 | 0.98411 | 0.00327 | 0.06359 | 45,971.7 |
| **Causal v2 Fresh `[404,505,606]`** | `F_learned_fusion` (LR meta-learner) | 0.98953 | 0.81397 | 0.7146 / 0.9031 | 0.76112 | 0.82123 | 0.97943 | 0.00391 | 0.06223 | 47,554.4 |

- **Unseen Fraud Archetype Highlight (Causal v2 `[404, 505, 606]`):** On unseen `account_takeover`, `A_xgb_only` captured `0.3067` whereas `D_conservative_additive` reached `0.9533` while cutting legitimate-only customer friction ~65% vs. Strategy C (`0.00785` vs `0.02253`).
- **Negative External Finding Preserved:** On static account-opening tabular features (Feedzai BAF), Isolation Forest performed near random (`PR-AUC 0.01554`), confirming standalone XGBoost (`Strategy A`) is preferable for non-sequential domains.

---

## 4. Installation & Local Execution (Windows PowerShell)

### Prerequisites & Fresh-Clone Setup
- Python **3.12+**
- Install package and dev dependencies in a clean virtual environment:
  ```powershell
  git clone <your-repo-url>
  cd dual-layer-scam-guard
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install -e ".[dev]"
  ```
- Generate the synthetic UPI dataset and trained champion `v1.0.0` artifacts (`artifacts/*.joblib`, `artifacts/feature_metadata.json`, `artifacts/evaluation_report.json`, `data/reference/reference.parquet`, and `data/processed/{train,val,test}.parquet`):
  ```powershell
  python -m scam_guard.data.generate_data --rows 50000
  python -m scam_guard.training.run_pipeline
  ```
  > **Artifacts Not Recreated From Repo Files Alone:** Third-party benchmark datasets `data/raw/paysim/` (~493 MB) and `data/raw/baf/` (~1.36 GB Feedzai BAF `Base.csv`) are excluded from Git and must be downloaded separately from Kaggle/Feedzai if re-running external benchmarks (`src/scam_guard/benchmarks/paysim_exp.py`, `src/scam_guard/benchmarks/baf_exp.py`, `scripts/phase7a_audit.py`). Neither external dataset is required for the primary synthetic UPI pipeline, FastAPI/Streamlit apps, Docker Compose stack, or the 124 tests. Optional Phase 7D `v2.x` candidate bundles require running `scripts/benchmark_7d.py` and `scripts/build_phase7f_bundles.py`; the active champion bundle (`v1.0.0`) is created automatically on API startup (`ModelLifecycleManager.ensure_initialized()`).

### Start Services & Run Verification
```powershell
.\.venv\Scripts\Activate.ps1

# Optional: configure local .env from safe template
Copy-Item -Force .env.example .env

# 1. Start FastAPI backend (single-worker SQLite runtime)
.\.venv\Scripts\uvicorn.exe scam_guard.api.main:app --host 127.0.0.1 --port 8000 --workers 1

# 2. Start Streamlit Operations Console (separate terminal)
.\.venv\Scripts\streamlit.exe run dashboard/app.py --server.port 8501

# 3. Run complete unit & integration test suite (124 tests)
.\.venv\Scripts\python.exe -m pytest tests/unit tests/integration -v -o faulthandler_timeout=30
```

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **Streamlit Console:** `http://127.0.0.1:8501`

### Docker Compose Execution (Isolated Demo Stack)

#### Prerequisites & Required Artifacts
- **Docker Engine / Docker Desktop** with **Docker Compose** (`docker compose`).
- Because `.gitignore` excludes generated model binaries and datasets for GitHub hygiene, a fresh clone must generate the required artifacts before building the Docker images:
  ```powershell
  python -m scam_guard.data.generate_data --rows 50000
  python -m scam_guard.training.run_pipeline
  ```
  This creates `data/raw/transactions.parquet`, `data/reference/reference.parquet`, `data/processed/{train,val,test}.parquet`, and the trained `artifacts/*.joblib`, `artifacts/feature_metadata.json`, and `artifacts/evaluation_report.json` files (champion bundle `v1.0.0` is bootstrapped automatically into `SCAM_GUARD_REGISTRY_DIR` on API startup). `.dockerignore` automatically excludes `.venv/`, `.env`, `*.db*`, `data/raw/`, `data/synthetic_v2/`, `data/processed/train.parquet`, `data/processed/val.parquet`, `artifacts/benchmarks/`, `artifacts/experiments/`, and host `artifacts/registry/registry_state.json` so Docker builds stay small and never copy host databases or host state.

#### Build, Start & Port Configuration
```powershell
# Default localhost-bound ports (API :8000, Dashboard :8501, Postgres :5432, MLflow :5000)
docker compose up -d --build
docker compose ps
```
If ports `8000`, `8501`, `5432`, or `5000` are already in use by local services, override the host bindings via environment variables (all bound strictly to `127.0.0.1`):
```powershell
$env:API_HOST_PORT="18000"
$env:DASHBOARD_HOST_PORT="18501"
$env:POSTGRES_HOST_PORT="15432"
$env:MLFLOW_HOST_PORT="15000"
docker compose up -d --build
```
- **Docker API / Swagger UI:** `http://127.0.0.1:${API_HOST_PORT:-8000}/docs` (`--workers 1`)
- **Docker Streamlit Console:** `http://127.0.0.1:${DASHBOARD_HOST_PORT:-8501}`
- **Docker MLflow UI:** `http://127.0.0.1:${MLFLOW_HOST_PORT:-5000}`

#### Storage, Isolation & Shutdown
- **Isolated named volumes:** `compose.yaml` stores container state in Docker named volumes (`pg_data`, `mlflow_artifacts`, `docker_registry`, `docker_reports`, `docker_mlruns`). Neither host `./data` nor host `./artifacts/registry` is mounted into containers, preserving any local SQLite database and host registry state.
- **Registry isolation:** `SCAM_GUARD_REGISTRY_DIR=/app/registry_state` seeds the isolated `docker_registry` volume from the image's baked model bundles on first startup (`v1.0.0`, Policy `C_original_four_quadrant:v1.0`), avoiding Windows-vs-Linux path mismatches.
- **Shutdown:**
  ```powershell
  docker compose down       # Stop and remove containers while preserving volumes
  docker compose down -v    # Stop containers and wipe demo PostgreSQL/MLflow/registry volumes
  ```

#### Docker Troubleshooting
- **Port already allocated:** Override `API_HOST_PORT`, `DASHBOARD_HOST_PORT`, `POSTGRES_HOST_PORT`, or `MLFLOW_HOST_PORT` before running `docker compose up -d`.
- **MLflow PostgreSQL driver:** `docker/Dockerfile.mlflow` installs `psycopg2-binary` on top of `ghcr.io/mlflow/mlflow:v2.19.0` so MLflow connects to PostgreSQL (`mlflow_db`) cleanly.
- **Database persistence check:** `docker compose restart api` preserves scored rows inside the `pg_data` PostgreSQL volume (`/v1/predictions/{transaction_id}` continues returning persisted records once `api` returns to `healthy`).

### Streamlit Community Cloud Deployment (Free ₹0 Standalone Demo)

A lightweight, read-only portfolio demonstration ([`streamlit_app.py`](streamlit_app.py)) is deployed publicly at **https://dual-layer-scam-guard.streamlit.app/** (`₹0` hosting cost) so reviewers can test live fraud scoring and TreeSHAP explanations directly in a browser without spinning up backend infrastructure:

- **Live URL:** https://dual-layer-scam-guard.streamlit.app/
- **Entry point:** `streamlit_app.py` (uses [`requirements.txt`](requirements.txt) and [`.streamlit/config.toml`](.streamlit/config.toml))
- **Dependencies:** [`requirements.txt`](requirements.txt) (minimal inference-only subset: `streamlit`, `numpy`, `pandas`, `scikit-learn==1.6.1`, `xgboost`, `shap`, `scipy`, `joblib`, `pyyaml`, `pydantic`, `pydantic-settings`, `sqlalchemy`; omits FastAPI, Uvicorn, PostgreSQL driver, MLflow, Evidently, and dev tools)
- **Frozen inference bundle:** [`cloud_artifacts/v1.0.0/`](cloud_artifacts/v1.0.0/) (`2.81 MiB` total across `manifest.json`, `xgb_raw.joblib`, `xgb_calibrated.joblib`, `anomaly_pipeline.joblib`, and `evaluation_report.json` — SHA-256 verified via `load_validated_bundle`, cached with `@st.cache_resource(max_entries=1)`, and byte-preserved across Windows/Linux via [`.gitattributes`](.gitattributes) `cloud_artifacts/** -text`)
- **Local standalone check:**
  ```powershell
  streamlit run streamlit_app.py
  ```
- **Streamlit Community Cloud settings (`share.streamlit.io`):**
  - **Repository:** `MouryaGangadhar/dual-layer-scam-guard`
  - **Branch:** `main`
  - **Main file path:** `streamlit_app.py`
  - **Python version:** `3.12`

#### Public Cloud Demo vs. Full Local / Docker Compose Stack

| Capability | Public Cloud Demo (`streamlit_app.py`) | Full Stack (Local / `compose.yaml`) |
|---|---|---|
| Dual-layer scoring + Policy C + TreeSHAP | Active (in-process `v1.0.0`) | Active (FastAPI `--workers 1`) |
| Strict Pydantic validation & unseen categories | Active (UI error banner) | Active (HTTP `422`) |
| Persistent transaction storage & idempotency | **Not included** (transient memory only) | Active (PostgreSQL / SQLite WAL) |
| Continuous 7-state drift monitoring & alerts | **Not included** (never fabricated) | Active (BH-FDR + drift worker) |
| MLflow experiment & bundle tracking | **Not included** | Active (MLflow server + PostgreSQL) |
| Champion–challenger promote / rollback API | **Disabled** (public read-only) | Active (`X-Admin-Key` protected) |
| Acceptance & incident record | See [`docs/final_deployment_acceptance.md`](docs/final_deployment_acceptance.md) | See [`docs/phase_a_monitoring_acceptance.md`](docs/phase_a_monitoring_acceptance.md) |

---

## 5. API & Dashboard Usage

### Key API Endpoints
- **Health & Scoring:** `GET /v1/health`, `POST /v1/score`, `POST /v1/score/batch` (max `500`), `GET /v1/predictions/recent`, `GET /v1/predictions/{transaction_id}`
- **Feedback & Monitoring:** `POST /v1/feedback`, `GET /v1/metrics` (includes `verified_feedback_performance.evaluation_status`), `POST /v1/monitoring/drift/run`, `GET /v1/monitoring/drift/latest`, `GET /v1/monitoring/drift/history`, `GET /v1/monitoring/quality`, `GET /v1/monitoring/alerts`, `POST /v1/monitoring/alerts/{id}/acknowledge`, `GET /v1/monitoring/feedback-stats`, `POST /v1/simulate`
- **Lifecycle & Admin (`X-Admin-Key` required on mutations):** `GET /v1/models`, `GET /v1/lifecycle/models`, `GET /v1/lifecycle/compare/{version}`, `PUT /v1/admin/thresholds`, `PUT /v1/admin/policy`, `PUT /v1/admin/models/shadow`, `POST /v1/admin/models/promote`, `POST /v1/admin/models/rollback`

### Streamlit 6-Tab Console (`dashboard/app.py`)
1. **Live Overview:** Total scored count, decision breakdown, 4-quadrant heatmap, recent flagged & disagreement events.
2. **Transaction & SHAP Inspector:** Local TreeSHAP top-3 drivers, context features, and versioned analyst feedback submission.
3. **Model Benchmarks:** Holdout Months 6–7 baselines + Phase 7D fresh-seed comparisons + evaluation plots.
4. **Chaos Simulator:** Trigger `normal`, `zero_day`, or `drift` simulation waves (`POST /v1/simulate`) or manual drift runs.
5. **Drift & Disagreement Monitor:** 7-state drift status, `data_quality` status (`OK`/`WARNING`/`CRITICAL` including `device_id`), persistent alert lifecycle, and trend plots.
6. **System & Governance:** Active thresholds/policies, `INSUFFICIENT_EVIDENCE` / `DEGRADED` / `HEALTHY` verified performance gate banner, label selection-bias audit, model registry bundles, and local MLflow verification summary.

---

## 6. Project Directory Structure

```text
dual-layer-scam-guard/
├── .dockerignore                # Excludes .venv, *.db*, raw/v2 data, host registry state & test/doc files
├── .env.example                 # Template configuration (no secrets)
├── .gitattributes               # Preserves exact CRLF/binary bytes for cloud_artifacts/** SHA-256 checks
├── .github/                     # CI / GitHub configuration
├── .gitignore                   # Excludes .venv, .cache, *.db, raw/processed/v2 datasets, artifacts
├── .streamlit/config.toml         # Light analytical theme for standalone Streamlit Cloud demo
├── compose.yaml                 # Hardened multi-service Docker Compose specification
├── Makefile                     # Developer automation targets
├── README.md                    # Portfolio overview, architecture, metrics & usage
├── artifacts/                   # Full local/Docker champion v1.0.0 models, evaluation_report.json & registry
├── cloud_artifacts/v1.0.0/      # Minimal SHA-256 verified v1.0.0 bundle (2.81 MiB) for Streamlit Cloud
├── config/                      # model_config.yaml, drift_config.yaml, thresholds.yaml
├── dashboard/app.py             # 6-tab Streamlit Operations Console (backed by FastAPI)
├── data/                        # Raw/processed/v2 datasets, reference baseline, SQLite DBs
├── docker/                      # Dockerfiles (API, dashboard, worker, MLflow) & init_db.sql
├── docs/                        # Detailed audits, Phase A acceptance, backlog, interview & GitHub prep
├── pyproject.toml               # Dependencies, pytest configuration, Ruff lint baseline & CLI entrypoints
├── reports/                     # Phase 7A-7F JSONs, plots & Evidently HTML reports
├── requirements.txt             # Minimal Streamlit Community Cloud runtime dependencies
├── scripts/                     # Integrity, audit, benchmark & bundle packaging scripts
├── simulator/replay.py          # CLI traffic replay client
├── src/scam_guard/              # Core application package (api, data, decision, features, inference, lifecycle, monitoring, training)
├── streamlit_app.py             # Standalone ₹0 Streamlit Community Cloud demo entrypoint
└── tests/                       # 95 unit tests + 29 integration tests (124 total)
```

---

## 7. Known Limitations & Future Enhancements

- **Single-worker concurrency scope:** `_DRIFT_RUN_LOCK` serializes drift evaluation within one Uvicorn worker (`--workers 1`); multi-worker/distributed deployments require PostgreSQL advisory/row locking (see [`docs/deferred_engineering_backlog.md`](docs/deferred_engineering_backlog.md)).
- **Historical DB carry-over:** Local dev DB `data/scam_guard_v7e.db` retains pre-remediation legacy records (placeholder `id=361` and pre-Phase-A alert offset `6`) preserved intentionally for audit continuity.
- **Label coverage & simulation assumptions:** Local demo traffic contains only 1 confirmed feedback label (`evaluation_status = INSUFFICIENT_EVIDENCE`), and business costs reflect simulated assumed penalties.
- **Non-production packaging notes:** Pickle (`.joblib`) artifacts are SHA-256 verified rather than KMS-signed; `X-Admin-Key` should be replaced with mTLS/OIDC in production; Docker Compose runtime is verified for single-worker local demo usage (`--workers 1`, localhost-bound ports, isolated named volumes).
- **CI linting baseline & deferred code-quality recommendations:** CI intentionally enforces the `E4`/`E7`/`E9`/`F` Ruff linting baseline pinned to `ruff==0.17.6` in [`pyproject.toml`](pyproject.toml). An additional `117` advisory Ruff `0.17.6` findings (such as `UP017`, `I001`, `BLE001`, `RUF046`, `B008`, `TRY004`, and `S110`) remain deferred code-quality recommendations, not resolved findings.

---

## 8. GitHub Readiness Summary & Documentation Index

Before pushing from the repository root (`dual-layer-scam-guard/`):
- `.gitignore` excludes `.venv/`, `.cache/`, `.env`, `.env.*` (keeping `.env.example`), `*.pem`, `*.key`, `*.crt`, `*.db*`, `data/raw/*`, `data/processed/*`, `data/synthetic_v2/`, `artifacts/*`, `reports/*.html`, `reports/*.json`, `reports/phase7*/`, `mlruns/`, and `mlartifacts/`.
- Always initialize and commit strictly inside the project root directory (never a parent directory; see [`docs/github_readiness_review.md`](docs/github_readiness_review.md)).

### Documentation Index
- **Acceptance & Governance:** [`docs/final_deployment_acceptance.md`](docs/final_deployment_acceptance.md) | [`docs/phase_a_monitoring_acceptance.md`](docs/phase_a_monitoring_acceptance.md) | [`docs/deferred_engineering_backlog.md`](docs/deferred_engineering_backlog.md) | [`docs/github_readiness_review.md`](docs/github_readiness_review.md)
- **Evaluation & Audits:** [`docs/final_evaluation.md`](docs/final_evaluation.md) | [`docs/final_acceptance_report.md`](docs/final_acceptance_report.md) | [`docs/data_leakage_audit.md`](docs/data_leakage_audit.md) | [`docs/implementation_audit.md`](docs/implementation_audit.md)
- **Architecture & Operations:** [`docs/persistence_architecture.md`](docs/persistence_architecture.md) | [`docs/drift_monitoring_policy.md`](docs/drift_monitoring_policy.md) | [`docs/model_lifecycle.md`](docs/model_lifecycle.md) | [`docs/deployment_guide.md`](docs/deployment_guide.md) | [`docs/security_and_limitations.md`](docs/security_and_limitations.md)
- **Interview Prep:** [`docs/interview_preparation.md`](docs/interview_preparation.md)
