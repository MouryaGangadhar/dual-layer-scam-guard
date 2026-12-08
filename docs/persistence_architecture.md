# Phase 7E Persistence Architecture

## Overview

Phase 7E replaces non-durable FastAPI `BackgroundTasks` database writes in `POST /v1/score` and `POST /v1/score/batch` with **atomic, retryable SQLAlchemy transactions** backed by SQLite (with WAL journal mode and strict foreign-key enforcement) for local development and compatible with PostgreSQL in multi-node deployments.

## Database Schema & Entity Relationships

```mermaid
erDiagram
    transactions ||--|| prediction_logs : "1:1 scored output"
    transactions ||--o| transaction_history : "causal activity row"
    prediction_logs ||--o{ feedback_records : "1:N append-only versions"
    account_state ||--o{ transaction_history : "per-account causality"

    transactions {
        int id PK
        string transaction_id UK
        string account_id
        datetime event_timestamp
        datetime processing_timestamp
        string payload_hash
        float amount
        string channel
        string merchant_category
        string device_id
        string ip_country
    }

    prediction_logs {
        int id PK
        string transaction_id UK
        string policy_version
        string threshold_config_version
        string shadow_decision
        string decision
        string quadrant
        float xgb_probability
        float iso_anomaly_score
        datetime scored_at
    }

    account_state {
        string account_id PK
        datetime account_open_timestamp
        datetime last_event_timestamp
        string last_country
        string last_location
    }

    transaction_history {
        int id PK
        string transaction_id UK
        string account_id
        datetime event_timestamp
        float amount
        bool is_completed_payment
        string decision_outcome
    }

    feedback_records {
        int id PK
        string transaction_id FK
        int feedback_version
        string verified_status
        string outcome_source
        int supersedes_feedback_id
        datetime created_at
    }
```

Additional governance & operational tables in `src/scam_guard/monitoring/db.py`:
- `drift_reports`: Persisted 7-state monitoring snapshots (`status`, `seven_state_status`, `data_quality_json`, `disagreement_metrics_json`, `verified_perf_json`, `retraining_recommendation_json`, `signals_json`).
- `monitoring_alerts`: Deduplicated persistent alerts (`OPEN`, `ACKNOWLEDGED`, `RESOLVED`) with `consecutive_windows` and `cooldown_until`.
- `policy_registry`: Versioned history of active and shadow policies (`C_original_four_quadrant:v1.0` default preserved).
- `admin_audit_events`: Audit trail of threshold updates, policy switches, and alert acknowledgements (never stores API keys).

## Durability, Retry & Failure Semantics

1. **SQLite Pragmas (`_configure_sqlite_connection`)**:
   - `PRAGMA foreign_keys=ON`
   - `PRAGMA journal_mode=WAL`
   - `PRAGMA synchronous=NORMAL`
   - `PRAGMA busy_timeout=5000`
2. **Atomic Transaction Boundary**:
   - `_score_and_persist_atomically` writes `TransactionRecord` (flushed first so FK children succeed), updates `account_state` + `transaction_history` via `SQLiteTransactionHistoryStore.record_event_in_session`, and writes `PredictionLog` within a single `get_session()` unit-of-work.
   - Any mid-write exception rolls back the entire transaction so no orphaned rows exist across tables.
3. **Bounded Retry & Honest Failure**:
   - `run_with_db_retry` retries transient `sqlite3.OperationalError` (`locked` / `busy`) up to 4 attempts with exponential backoff (`base_delay_sec=0.05`).
   - Exhausted retries or hard operational errors raise `DatabaseUnavailableError` -> FastAPI returns **HTTP `503 Service Unavailable`** rather than faking a `200 OK`.

## Idempotency Guarantee

- `src/scam_guard/api/idempotency.py` normalizes payloads (`timestamp` coerced to canonical UTC ISO string, categorical/country casing trimmed, operational/transient fields handled deterministically) and computes a SHA-256 `payload_hash`.
- Resubmitting the identical payload with the same `transaction_id` returns **HTTP `200`** with `idempotency_replayed=True` from persisted `PredictionLog` without double-counting velocity history.
- Resubmitting the same `transaction_id` with a materially different payload returns **HTTP `409 Conflict`**.
- Concurrent duplicate requests racing into `INSERT INTO transactions` hit the unique constraint (`IntegrityError`), recover cleanly by inspecting `payload_hash`, and return either `200` cached replay or `409 Conflict` with **zero duplicate history rows**.
