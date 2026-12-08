# Champion–Challenger Model Lifecycle & Retraining Governance

## Lifecycle Architecture (`src/scam_guard/lifecycle/registry.py`)

`ModelLifecycleManager` coordinates immutable bundles via atomic state updates (`artifacts/registry/registry_state.json` written using `.tmp` + `os.replace`) and database audit events (`admin_audit_events`).

```mermaid
flowchart LR
    Cand["Immutable Candidate Bundle\n(v2.0.0-conservative-d)"] -->|"1. register (SHA-256 + Schema Check)"| Reg["Model Registry"]
    Reg -->|"2. compare"| Comp["Champion vs Challenger Report"]
    Reg -->|"3. shadow enable (In-Memory Only)"| Shadow["Live Shadow Scoring\n(No Duplicate DB/History Writes)"]
    Reg -->|"4. explicit admin promote"| Champ["Active Champion (Atomic Swap)"]
    Champ -->|"5. rollback (if needed)"| Prev["Previous Champion (v1.0.0)"]
    Drift["7-State Drift Monitor"] -.->|"RETRAIN_RECOMMENDED\n(Human Review Only)"| Gate["Human Gate (No Auto-Promote)"]
```

## Explicit Lifecycle CLI & API Commands

- **CLI (`python -m scam_guard.lifecycle.cli`)**:
  - `list`, `active`, `inspect <version>`, `register <bundle_dir>`, `compare <candidate_version>`, `promote <candidate_version>`, `rollback [--target <version>]`
- **FastAPI Endpoints**:
  - `GET /v1/lifecycle/models`
  - `GET /v1/lifecycle/models/{model_version}`
  - `GET /v1/lifecycle/compare/{candidate_version}`
  - `PUT /v1/admin/models/shadow` *(requires `X-Admin-Key`)*
  - `POST /v1/admin/models/promote` *(requires `X-Admin-Key`)*
  - `POST /v1/admin/models/rollback` *(requires `X-Admin-Key`)*

## Shadow Scoring Semantics

When a challenger bundle is enabled via `PUT /v1/admin/models/shadow`, `DualLayerInferenceEngine.score_transaction`:
- Evaluates the champion bundle for the authoritative live decision (`decision`).
- Evaluates the challenger bundle in-memory and attaches `shadow_decision` + `shadow_model_version` to `ScoreResponse` and `prediction_logs`.
- **Never** writes duplicate rows to `transactions`, `prediction_logs`, or `transaction_history`.

## How a Verified Retraining Dataset Should Be Constructed

1. **Snapshot Selection**: Extract mature cohort transactions (`>= 24h` old) joined against highest-version (`feedback_version DESC`) confirmed labels (`CONFIRMED_FRAUD`, `CONFIRMED_LEGIT`) — **strictly excluding** `PENDING_INVESTIGATION`, `UNDER_INVESTIGATION`, and `UNKNOWN`.
2. **Bias Mitigation**: Include random-audit feedback from `APPROVE` decisions alongside intervened cases (`HARD_BLOCK`, `MANUAL_REVIEW`, `STEP_UP_AUTH`) to avoid censoring false negatives (`selection_bias_warning`).
3. **Causal Integrity**: Recompute rolling history features using point-in-time `event_timestamp` causality and retain strict chronological train/calibration/threshold/test splits.
4. **Human Gate**: Never trigger automated retraining or model promotion on covariate drift or disagreement alerts alone.
