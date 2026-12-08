# Final Deployment Acceptance Report — Dual-Layer Scam & Drift Guard

**Acceptance Date:** 2026-12-08  
**Final Cloud Deployment Status:** **PASS — Accepted for Portfolio Publication**  
**Public Application URL:** https://dual-layer-scam-guard.streamlit.app/  
**GitHub Repository:** https://github.com/MouryaGangadhar/dual-layer-scam-guard  
**Cloud Hosting Provider & Cost:** Streamlit Community Cloud (`₹0` / free tier)

---

## 1. Deployment Summary & Active Artifacts

The standalone portfolio demonstration (`streamlit_app.py`) was deployed to Streamlit Community Cloud without modifying or exposing the local/Docker full-stack infrastructure.

- **Active Champion Model:** `v1.0.0` (frozen calibrated XGBoost + legitimate-only PCA(21) Isolation Forest)
- **Active Decision Policy:** `C_original_four_quadrant:v1.0`
- **Frozen Thresholds:**
  - `xgb_threshold`: `0.795548`
  - `iso_threshold`: `0.702476`
  - `manual_review_ratio`: `0.70`
- **Inference Bundle (`cloud_artifacts/v1.0.0/`, `2,947,126` bytes / `2.81 MiB`):**
  - `manifest.json` (`14,104` B)
  - `xgb_raw.joblib` (`379,165` B)
  - `xgb_calibrated.joblib` (`379,955` B)
  - `anomaly_pipeline.joblib` (`2,163,648` B)
  - `evaluation_report.json` (`10,254` B)

---

## 2. Deployment Configuration

- **Repository / Branch:** `MouryaGangadhar/dual-layer-scam-guard` (`main`)
- **Entry Point:** `streamlit_app.py`
- **Dependency Specification:** `requirements.txt` (minimal runtime inference dependencies only: `streamlit>=1.57,<2.0`, `numpy>=1.26,<2.2`, `pandas>=2.2,<2.3`, `scikit-learn==1.6.1`, `xgboost>=2.0,<4.0`, `shap>=0.45,<1.0`, `scipy>=1.12`, `joblib>=1.4`, `pyyaml>=6.0`, `pydantic>=2.7`, `pydantic-settings>=2.2`, `sqlalchemy>=2.0`)
- **Python Version:** `3.12`
- **Theme Config:** `.streamlit/config.toml` (light analytical palette, telemetry disabled)
- **Process Caching:** `@st.cache_resource(max_entries=1)` for the `DualLayerInferenceEngine` + `TreeExplainer`, `@st.cache_data(max_entries=1)` for `evaluation_report.json`

---

## 3. Manual Cloud Acceptance Testing Results (8 December 2026)

All end-to-end acceptance checks passed on https://dual-layer-scam-guard.streamlit.app/:

| Check | Expected / Verified Outcome | Result |
|---|---|---|
| Normal UPI grocery preset | Decision `APPROVE` (`LOW_XGB_LOW_ISO`) | **PASS** |
| Suspicious cross-border burst preset | Decision `HARD_BLOCK` (`HIGH_XGB_HIGH_ISO`) | **PASS** |
| Novel behavioral anomaly preset | Decision `STEP_UP_AUTH` (`LOW_XGB_HIGH_ISO`, layer disagreement) | **PASS** |
| Local TreeSHAP explanation charts | Top-3 risk driver bar chart & table rendered cleanly | **PASS** |
| Verified Benchmarks tab & global SHAP | Holdout, PaySim, BAF, Causal v2 tables & global SHAP chart rendered | **PASS** |
| Architecture & Scope tab | System workflow and cloud vs. full-stack boundary table rendered | **PASS** |
| Unauthenticated public access | Verified in Chrome Incognito with no login/credentials required | **PASS** |
| Frozen champion `v1.0.0` integrity | SHA-256 verification passed via `load_validated_bundle(..., verify_checksums=True)` | **PASS** |
| Cloud hosting cost | Verified `₹0` on Streamlit Community Cloud | **PASS** |

---

## 4. SHA-256 Line-Ending Incident & Resolution

During initial Streamlit Community Cloud startup on Linux, bundle integrity verification failed with:

- **Error:** `SHA-256 mismatch for 'evaluation_report.json'`
- **Expected (`manifest.json`):** `f7a70ac10b208a717ba02041c5284df7777b49f0429aca49c1d951ec5af56117`
- **Received on Linux cloud container:** `f790b9d3a447a3e0665c7666fbf761c8c107f78a92285ef53b1d75342bfe0d9d`

**Root Cause:** Git on Windows (`core.autocrlf=true`) normalized the `389` CRLF (`\r\n`) line endings in `evaluation_report.json` (`10,254` bytes) to LF (`\n`) upon commit (`9,865` bytes), changing its SHA-256 digest when checked out on Linux.

**Resolution:**
1. Added `.gitattributes` containing `cloud_artifacts/** -text` so Git preserves exact raw bytes across Windows and Linux without weakening SHA-256 verification.
2. Re-indexed the artifacts with `git add --renormalize cloud_artifacts/` so Git replaced the normalized text blobs with exact byte blobs matching `manifest.json`.
3. Redeployed on Streamlit Community Cloud; `load_validated_bundle` verified all checksums cleanly.

---

## 5. Cloud Demo Scope vs. Full-Stack Architecture

To stay stateless and free-tier compatible, the public application at https://dual-layer-scam-guard.streamlit.app/ deliberately runs **only** the read-only in-process inference pipeline and verified evaluation summaries. Specifically, the public cloud application **does not provide**:

- Persistent transaction storage or SHA-256 payload idempotency (PostgreSQL / SQLite WAL)
- Continuous 7-state covariate drift monitoring, data-quality checks, or persisted alerts
- MLflow experiment and artifact tracking UI
- Administrative model lifecycle operations (`PUT /v1/admin/*`, `POST /v1/admin/models/promote`, `rollback`)

Those full-stack capabilities remain intact and verified in the repository's local and Docker Compose runtime (`compose.yaml`, `src/scam_guard/api/`, `dashboard/app.py`).

---

## 6. Known Limitations

1. **Simulated & Benchmark Datasets:** Model evaluation metrics reflect synthetic UPI cohorts (Phase 1–6 and Causal v2) and public benchmarks (PaySim and Feedzai BAF); strong metrics do not imply production fraud capture guarantees, and business costs use assumed penalty weights.
2. **External Benchmark Exclusion:** Raw PaySim (`~493 MB`) and Feedzai BAF (`~1.36 GB`) datasets are excluded from GitHub and the cloud app; external summary metrics shown in the UI are precomputed verified records.
3. **Stateless Public Scoring:** Transactions scored on the public Streamlit URL are evaluated transiently in memory and discarded on session reset.
4. **Full-Stack Single-Worker Scope:** In the separate Docker/local API stack (`--workers 1`), drift run serialization uses an in-process lock (`_DRIFT_RUN_LOCK`) suited for single-worker deployment.
