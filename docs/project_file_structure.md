# Project File Structure

```text
D:\Dev\Projects\dual-layer-scam-guard\
├── .env.example                           # Safe template environment config (no secrets)
├── .gitignore                             # Excludes .venv, .cache, *.db, raw CSV/parquet, artifacts
├── compose.yaml                           # Hardened multi-service Docker Compose specification
├── Makefile                               # Convenience developer targets
├── pyproject.toml                         # Package dependencies, pytest config, CLI scripts
├── README.md                              # Complete portfolio documentation & quickstart
├── artifacts/                             # Preserved Phase 1-6 models + Phase 7F registry
│   ├── xgb_raw.joblib                     # Champion v1.0.0 raw XGBoost (TreeSHAP source)
│   ├── xgb_calibrated.joblib              # Champion v1.0.0 sigmoid-calibrated XGBoost
│   ├── anomaly_pipeline.joblib            # Champion v1.0.0 StandardScaler + PCA(21) + IsolationForest
│   ├── feature_metadata.json              # Ordered 27-feature schema, thresholds, iso bounds
│   ├── evaluation_report.json             # Phase 1-6 chronological validation & test metrics
│   ├── benchmarks/                        # Phase 7B PaySim & Feedzai BAF benchmark artifacts
│   ├── experiments/                       # Phase 7C & Phase 7D candidate models & frozen_policy_config.json
│   └── registry/                          # Phase 7F immutable bundles & atomic registry_state.json
│       ├── registry_state.json
│       └── bundles/
│           ├── v1.0.0/                    # Active champion (C_original_four_quadrant:v1.0)
│           ├── v2.0.0-conservative-d/     # Candidate (D_conservative_additive:p7d-frozen-v1)
│           └── v2.1.0-cost-e/             # Candidate (E_cost_sensitive:p7d-frozen-v1)
├── config/
│   ├── model_config.yaml                  # Dataset, split, XGBoost & Isolation Forest hyperparameters
│   ├── drift_config.yaml                  # 7-state monitoring thresholds, BH-FDR, cooldowns
│   └── thresholds.yaml                    # Default 4-quadrant decision map & business cost model
├── dashboard/
│   └── app.py                             # 6-tab Streamlit Operations Console
├── data/
│   ├── raw/                               # Synthetic transactions, PaySim & BAF Base.csv
│   ├── processed/                         # Chronological train / val / test splits
│   ├── reference/                         # Month 5 covariate drift baseline (reference.parquet)
│   ├── scam_guard.db                      # Preserved Phase 1-6 SQLite DB
│   └── scam_guard_v7e.db                  # Phase 7E/7F durable development SQLite DB
├── docker/
│   ├── Dockerfile.api
│   ├── Dockerfile.dashboard
│   ├── Dockerfile.worker
│   └── init_db.sql
├── docs/                                  # Comprehensive Phase 7E & 7F engineering documentation
├── reports/                               # Phase 7A-7F experimental JSONs, plots & Evidently HTML
├── scripts/                               # Audit, packaging, simulation, integrity & benchmark runners
├── simulator/
│   └── replay.py                          # CLI chaos & scenario replay tool
├── src/scam_guard/
│   ├── config.py                          # Workspace-aware Pydantic Settings & YAML loader
│   ├── simulation.py                      # Normal, zero_day & drift wave generators
│   ├── api/                               # FastAPI routes, idempotency hashing, schemas, auth
│   ├── data/                              # Causal v2 generator, legacy generator, PaySim/BAF adapters
│   ├── decision/                          # BusinessCostModel, Policies A-F, Context, PolicyRegistry
│   ├── features/                          # FeatureTransformer (27 cols) & SQLiteTransactionHistoryStore
│   ├── inference/                         # Bundle loader + SHA-256 verification, Fusion, SHAP, Engine
│   ├── lifecycle/                         # Immutable bundler, Champion-Challenger registry & CLI
│   ├── monitoring/                        # SQLAlchemy ORM, Data Quality, 7-State Drift, Alerts, Worker
│   └── training/                          # Split, XGBoost, IsoForest, Baselines, Eval, MLflow tracker
└── tests/
    ├── unit/                              # Unit test suites (data, fusion, causal v2, 7D, 7E, 7F)
    └── integration/                       # FastAPI & Streamlit AppTest integration suites
```
