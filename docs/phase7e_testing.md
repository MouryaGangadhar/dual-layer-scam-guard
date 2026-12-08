# Phase 7E Testing & Verification Report

## Automated Test Suite Coverage

1. **Unit Tests (`tests/unit/`)**: `32` tests covering schema validation, feature parity, 4-quadrant fusion, Phase 7C causal history generation, Phase 7D policies, Phase 7E persistence/retry/chronological history store (`test_phase7e_persistence_and_history.py`), and Phase 7E evidence-based monitoring (`test_drift.py`, `test_phase7e_monitoring.py`).
2. **Integration Tests (`tests/integration/`)**: `9` tests covering existing FastAPI contracts (`test_api.py`) plus Phase 7E idempotency replay/conflict/concurrent storm, simulated mid-write DB `503` rollback atomicity, server-side persistent history + out-of-order `422` rejection, same-account concurrent requests, versioned feedback, `/v1/admin/policy` auth + shadow mode, and monitoring endpoints (`test_phase7e_api.py`).

## Windows Sandbox Diagnostic Finding (Root Cause of Earlier Hang)

During initial testing inside Windows Standard Sandbox mode, `tests/integration/test_api.py::test_health_endpoint` stalled with 0% CPU. Using `pytest -o faulthandler_timeout=10`, the thread stack trace pinpointed `starlette.testclient.TestClient.__enter__` -> `anyio.from_thread.start_blocking_portal` -> `asyncio.proactor_events._make_self_pipe` -> `socket._fallback_socketpair()` -> `accept()`. Windows sandbox drops internal loopback sockets required by `TestClient`'s AnyIO blocking portal. Running integration tests cleanly with loopback socket permission outside the sandbox completes all 9 integration tests in ~6.4 seconds.

## 12-Scenario Failure & Monitoring Verification (`scripts/verify_phase7e_sim.py`)

Executed against isolated SQLite database `data/test_phase7e_sim.db` (`reports/phase7e/simulation_results.json`):
1. `1_normal_persistent_history`: Chronological server-side velocity and device/geo change features derived accurately.
2. `2_zero_day_disagreement_alert`: Disagreement spike triggers `DISAGREEMENT_ALERT`.
3. `3_macro_covariate_drift`: Shifted numeric/categorical distributions trigger `DATA_DRIFT_DETECTED` with `recommended=False` for automatic retraining.
4. `4_data_quality_investigation`: Negative amounts + unseen OOV channels + duplicates trigger `INVESTIGATION_REQUIRED` (never retraining).
5. `5_db_failure_503_rollback`: Injected mid-transaction `OperationalError` returns HTTP `503` with `0` orphan rows across `transactions`, `prediction_logs`, and `transaction_history`.
6. `6_idempotent_retry_replay`: Identical retry returns `200` with `idempotency_replayed=True`.
7. `7_idempotency_payload_conflict`: Altered payload on same `transaction_id` returns `409 Conflict`.
8. `8_concurrent_duplicate_storm`: 6 concurrent threads submitting the same `transaction_id` produce `1` ledger row and `1` history row.
9. `9_out_of_order_reject_and_quarantine`: Out-of-order event returns `422` under `reject` and `200` quarantined under `quarantine`.
10. `10_delayed_versioned_feedback_and_retrain_rec`: Append-only `v1 -> v2` feedback triggers `selection_bias_warning=True` and escalates shifted window to `RETRAIN_RECOMMENDED` (`auto_retrain_enabled=False`).
11. `11_alert_dedup_cooldown_recovery`: First signal opens alert, repeated signal is cooldown-suppressed, and clean window resolves alert (`RESOLVED`).
12. `12_restart_recovery_and_policy_audit`: Restarted FastAPI instance preserves account history counters (`tx_count_10m >= 2`), logs admin audit events, and defaults safely to `C_original_four_quadrant:v1.0`.
