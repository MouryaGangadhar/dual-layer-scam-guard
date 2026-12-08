# Phase A — Monitoring Remediation Acceptance & Freeze Report

**Project:** Dual-Layer Scam & Drift Guard  
**Phase Scope:** Phase A (Priority 1 Monitoring Correctness Remediation)  
**Acceptance Date:** 2026-12-07  
**Acceptance Status:** **PASS WITH DOCUMENTED LIMITATIONS**

---

## 1. Executive Summary and Final Acceptance Decision

Phase A (Priority 1) remediated the core drift monitoring window-counting, critical-streak progression, schema persistence, and threshold-configuration defects identified in the Focused Engineering Audit.

Following code inspection, isolated non-destructive SQLite backup migration verification, completed automated unit and integration testing (`55 passed, 0 failed, 0 skipped, 5 warnings`), and live single-worker runtime verification across duplicate executions and a backend restart, **Phase A is formally accepted with status `PASS WITH DOCUMENTED LIMITATIONS` and frozen for the current baseline.**

> [!IMPORTANT]
> This acceptance applies strictly to the current **single-worker local application configuration** (`uvicorn scam_guard.api.main:app --host 127.0.0.1 --port 8000 --workers 1` with SQLite persistence). It does **not** constitute production-readiness certification or multi-worker deployment approval.

---

## 2. Original Monitoring Defects and Root Causes

1. **Duplicate and overlapping window inflation of `consecutive_windows`:**
   - *Symptom:* Pre-Phase-A drift checks executed seconds apart over identical or slightly expanded windows (`180` and `360` rows on `2026-12-03`) incremented all active `monitoring_alerts.consecutive_windows` counters from `1` to `6`.
   - *Root Cause:* `run_drift_analysis()` in [`src/scam_guard/monitoring/drift_job.py`](../src/scam_guard/monitoring/drift_job.py) persisted a new `DriftReportRecord` on every `/v1/monitoring/drift/run` request without fingerprinting the evaluated `PredictionLog` rows, and `sync_monitoring_alerts()` in [`src/scam_guard/monitoring/alerts.py`](../src/scam_guard/monitoring/alerts.py) incremented `existing.consecutive_windows += 1` unconditionally on every triggered call.
2. **Sustained critical drift streak lacked independence and warning/legacy isolation:**
   - *Symptom:* Re-evaluating identical windows, overlapping minor windows, or inheriting un-fingerprinted historical rows risked triggering `RETRAIN_RECOMMENDED` via sustained drift without independent window progression.
   - *Root Cause:* Prior drift history did not track observation window boundaries, fingerprints, or qualifying-window status, and could not isolate legacy un-fingerprinted records from newly observed independent windows.
3. **Hardcoded alert threshold values:**
   - *Symptom:* `_build_active_signals()` used inline numeric thresholds instead of reading `config/drift_config.yaml` (`thresholds`), creating risk of divergence between 7-state drift status classification and alert severity.
4. **Sandbox test hang during dependency version capture (`bundle.py`):**
   - *Symptom:* Running `tests/unit` inside the Windows terminal sandbox hung indefinitely at `test_corrupted_bundle_artifact_rejected_before_deserialization` (`faulthandler` timeout in `socket.py:accept` via `_fallback_socketpair`).
   - *Root Cause:* `collect_dependency_versions()` in [`src/scam_guard/lifecycle/bundle.py`](../src/scam_guard/lifecycle/bundle.py) executed `__import__("evidently")`, triggering `evidently.utils.sync` -> `asyncio.new_event_loop()` at import time on Windows, whose loopback self-pipe socket `accept()` blocked under sandbox loopback restrictions.

---

## 3. Complete Phase A Implementation Summary

- **Deterministic window fingerprinting:** Added SHA-256 `window_fingerprint` calculation over ascending `(PredictionLog.id, PredictionLog.transaction_id)` pairs, alongside persisted `min_prediction_id`, `max_prediction_id`, `min_scored_at`, `max_scored_at`, `new_rows_count`, and `is_independent_window` metadata.
- **Duplicate & minimum-stride gating:** Configured `min_new_rows_for_independent_window: 25` in `config/drift_config.yaml`. Identical repeated checks (`is_duplicate_window = True`) skip inserting duplicate `drift_reports` rows, reuse existing HTML report paths, and set `is_independent_window = False`. Overlapping windows with `< 25` new prediction IDs are persisted for auditability but marked `is_independent_window = False` and do not advance alert counters or critical drift streaks.
- **Single-process concurrency serialization:** Added module-level `_DRIFT_RUN_LOCK = threading.Lock()` around `run_drift_analysis()` to prevent concurrent threads in the same worker from double-counting the same observation window.
- **Qualifying critical streak & streak resets:** `consecutive_critical_drift` counts only consecutive prior qualifying fingerprinted reports (`window_fingerprint IS NOT NULL` and `is_independent_window == True`) with `drifted_features_share >= critical_drift_share` and `status != "INVESTIGATION_REQUIRED"`. Qualifying warning-only or healthy windows break the streak (`0`); duplicate/non-qualifying overlapping checks neither increment nor break the streak.
- **Config-driven alert signals:** Refactored `_build_active_signals()` to resolve all drift and disagreement thresholds dynamically from `config/drift_config.yaml` (`thresholds`).
- **Decoupled alert window counter vs. cooldown:** Added `advance_window_counter: bool = True` to `sync_monitoring_alerts()`, passing `advance_window_counter=is_independent_window` so `consecutive_windows` advances only on qualifying independent windows regardless of `cooldown_until`.
- **Idempotent schema migration:** Added `migrate_db_schema(engine)` called automatically inside `init_db()`, non-destructively adding the 7 window-tracking columns and `ix_drift_reports_window_fingerprint` index while leaving legacy rows as `window_fingerprint = NULL` and `is_independent_window = 0`.
- **Side-effect-free dependency provenance:** Replaced `__import__` in `collect_dependency_versions()` with `importlib.metadata.version(...)`.

---

## 4. Modified Source Files, Configuration Files and Tests

| File | Role in Phase A |
|---|---|
| [`config/drift_config.yaml`](../config/drift_config.yaml) | Added `drift.min_new_rows_for_independent_window: 25` alongside existing FDR, drift share, disagreement, and `alert_cooldown_minutes: 15` thresholds. |
| [`src/scam_guard/monitoring/db.py`](../src/scam_guard/monitoring/db.py) | Added 7 window-tracking columns to `DriftReportRecord`, added idempotent `migrate_db_schema(engine)`, and invoked it in `init_db()`. |
| [`src/scam_guard/monitoring/alerts.py`](../src/scam_guard/monitoring/alerts.py) | Added `advance_window_counter: bool = True` to `sync_monitoring_alerts()` outside the cooldown `if/else` block. |
| [`src/scam_guard/monitoring/drift_job.py`](../src/scam_guard/monitoring/drift_job.py) | Added `_DRIFT_RUN_LOCK`, `compute_window_fingerprint()`, duplicate/stride independence logic, qualifying critical-streak loop, config-driven `_build_active_signals()`, and updated `get_latest_drift_report()` / `get_drift_history()`. |
| [`src/scam_guard/api/schemas.py`](../src/scam_guard/api/schemas.py) | Exposed `window_fingerprint`, `is_independent_window`, and `window_metadata` on `DriftStatusResponse`. |
| [`src/scam_guard/lifecycle/bundle.py`](../src/scam_guard/lifecycle/bundle.py) | Updated `collect_dependency_versions()` to use `importlib.metadata.version()` instead of importing packages at runtime. |
| [`tests/unit/test_phase_a_monitoring_remediation.py`](../tests/unit/test_phase_a_monitoring_remediation.py) | Added 4 unit/regression tests covering duplicate checks, overlapping `<25` vs `>=25` strides, concurrent threads, warning resets, restart persistence, custom YAML thresholds, and legacy DB migration. |

---

## 5. Database Schema Changes and Non-Destructive Migration Evidence

### Schema Additions (`drift_reports`)

`migrate_db_schema(engine)` checks existing columns via `sqlalchemy.inspect(engine)` and runs additive `ALTER TABLE` statements only for missing columns:
- `window_fingerprint VARCHAR(64)` + `CREATE INDEX IF NOT EXISTS ix_drift_reports_window_fingerprint ON drift_reports (window_fingerprint)`
- `min_prediction_id INTEGER`
- `max_prediction_id INTEGER`
- `min_scored_at DATETIME`
- `max_scored_at DATETIME`
- `new_rows_count INTEGER DEFAULT 0 NOT NULL`
- `is_independent_window BOOLEAN DEFAULT 0 NOT NULL`

Legacy rows automatically receive `window_fingerprint = NULL` and `is_independent_window = 0` (`False`), ensuring un-fingerprinted historical rows are never treated as qualifying independent windows.

### Migration Verification Evidence
1. **Isolated WAL-consistent temporary snapshot verification (`sqlite3.Connection.backup`):**
   - Source opened read-only via `file:D:/Dev/Projects/dual-layer-scam-guard/data/scam_guard_v7e.db?mode=ro` (without `immutable=1`).
   - Pre-migration and post-migration `PRAGMA integrity_check` returned `[('ok',)]`.
   - Two consecutive `migrate_db_schema()` calls verified idempotency: pass 1 added the 7 columns; pass 2 returned `[]`.
   - Source DB SHA-256 and mtime remained unchanged; temporary test DB files were removed after checks.
2. **Live `data/scam_guard_v7e.db` migration:**
   - Pre- and post-migration `PRAGMA integrity_check` returned `[('ok',)]`.
   - Pass 2 returned `[]`.
   - All existing historical rows (`365` predictions at migration time, `6` legacy `drift_reports`, `3` `OPEN` alerts with `consecutive_windows = 6`, `1` feedback record, `8` admin audit events) were preserved intact.

---

## 6. Fingerprint Generation and Duplicate-Window Detection Methodology

- **Fingerprint function (`compute_window_fingerprint`):** Iterates over the evaluated `PredictionLog` window ordered ascending by `id` and hashes each entry as `f"{int(r.id)}:{r.transaction_id}|"` with SHA-256 (`digest.hexdigest()`).
- **Duplicate detection:** `run_drift_analysis()` retrieves `latest_fingerprinted` (most recent `DriftReportRecord` with non-empty `window_fingerprint`, skipping legacy rows). If `latest_fingerprinted.window_fingerprint == window_fp`, `is_duplicate_window = True` and `is_independent_window = False`.
- **Write side-effects on duplicate runs:** Duplicate checks skip Evidently HTML regeneration (reusing `latest_fingerprinted.report_html_path`) and skip inserting a new `DriftReportRecord`. However, **duplicate runs are not entirely write-free**: `sync_monitoring_alerts()` still executes, updating `monitoring_alerts.last_observed_at` and—when `cooldown_until` has expired—refreshing `severity`, `explanation_json`, and `cooldown_until`.

---

## 7. Minimum-New-Row Qualification Rule and Overlapping-Window Behaviour

- **Trailing window query:** `run_drift_analysis()` pulls up to `max_window_rows` (`500` in `config/drift_config.yaml`) from `PredictionLog` ordered by `PredictionLog.id DESC` (with no `traffic_mode` filter), reversed into ascending order.
- **Independence stride rule:** Against `latest_qualifying` (most recent fingerprinted record with `is_independent_window = True`), `new_rows_count = sum(1 for r in rows_asc if int(r.id) > int(latest_qualifying.max_prediction_id or 0))`.
- If no prior qualifying fingerprinted record exists (e.g., only legacy un-fingerprinted rows exist), `new_rows_count = len(rows_asc)` and `is_independent_window = not is_duplicate_window`.
- Otherwise, `is_independent_window = (not is_duplicate_window) and (new_rows_count >= min_new_rows_for_independent_window)` (default `25`).
- **Overlapping-window limitation:** While small overlapping steps (`1..24` new rows) are prevented from advancing persistence counters, two qualifying windows spaced `>= 25` new rows apart can still share up to `475 / 500` rows.

---

## 8. Sustained Critical Drift Logic and Streak Reset Behaviour

- In `run_drift_analysis()`, `consecutive_critical_drift` iterates backwards over the latest 50 `DriftReportRecord` rows:
  - Skips rows where `window_fingerprint` is missing or `is_independent_window` is `False` (excluding legacy and sub-stride overlapping checks without resetting the streak).
  - Increments `consecutive_critical_drift` while `float(pr.drifted_features_share) >= critical_drift_share` (`0.30`) and `pr.status != "INVESTIGATION_REQUIRED"`.
  - Executes `break` on the first qualifying independent window below `critical_drift_share` (healthy or warning-only), resetting the sustained critical streak to `0`.
- In `evaluate_drift_dataframes()`:
  - `effective_critical_streak = consecutive_drift_cycles + 1` only if `drift_share >= crit_share and is_independent_window`; otherwise it stays `consecutive_drift_cycles`.
  - `RETRAIN_RECOMMENDED` triggers on sustained critical drift when `effective_critical_streak >= sustained_drift_cycles_for_retrain` (`3`), or immediately when critical drift coincides with elevated disagreement (`drift_share >= crit_share and disagreement_rate >= warn_dis`) or verified performance degradation alongside shift.
  - Automatic retraining remains disabled (`auto_retrain_enabled: False`, `human_approval_required: True`).

---

## 9. Config-Driven Alert Thresholds

`_build_active_signals(result, thresholds_cfg=t_sec)` reads all thresholds from `config/drift_config.yaml`:
- `warning_drift_share`: `0.15` (used upstream in `dataset_drift_detected`)
- `critical_drift_share`: `0.30` (`CRITICAL` vs `WARNING` severity on `data_drift`)
- `warning_disagreement_rate`: `0.06` (`LOW_XGB_HIGH_ISO` trigger for `layer_disagreement`)
- `critical_disagreement_rate`: `0.12` (`CRITICAL` vs `WARNING` severity on `layer_disagreement`)
- `warning_high_xgb_low_iso_rate`: `0.15` (`HIGH_XGB_LOW_ISO` trigger for `layer_disagreement`)
- `alert_cooldown_minutes`: `15` (passed to `sync_monitoring_alerts()`)

---

## 10. Alert Synchronization, Persisted Cooldown and Counter Advancement

- **Counter vs. cooldown separation:** In `sync_monitoring_alerts()`, `if advance_window_counter: existing.consecutive_windows += 1` executes before the `cooldown_until` check. Passing `advance_window_counter=is_independent_window` ensures duplicate or non-qualifying checks (`False`) never increment `consecutive_windows`, whether suppressed or refreshed after cooldown expiry.
- **Persisted cooldown state:** All cooldown state lives in SQLite (`MonitoringAlertRecord.cooldown_until`, compared via `_ensure_utc(existing.cooldown_until)` against UTC `now`). No in-memory cooldown state exists or is lost on restart.
- **`last_observed_at` & `updated_alert_ids` semantics:**
  - `existing.last_observed_at = now` executes on every active trigger, including cooldown-suppressed checks (`suppressed_alert_ids`), keeping last-seen telemetry current without extending `cooldown_until`.
  - When `now >= cd_until`, `updated_alert_ids` records that existing alert metadata (`severity`, `explanation_json`, and `cooldown_until = now + timedelta(minutes=cooldown_minutes)`) was refreshed in SQLite. **`updated_alert_ids` does not represent outbound notification delivery or independent-window counter advancement.**

### Documented Unresolved Historical Cooldown Observation

During live Swagger UI testing, the first duplicate drift check (`2026-12-07T14:38:29.751237Z`, ~27 minutes after the first fingerprinted execution at `2026-12-07T14:11:04.919799Z`) returned `suppressed_alert_ids = [1, 2, 3]` under a configured `15`-minute cooldown (`alert_cooldown_minutes: 15`), while the post-restart duplicate (`2026-12-07T15:28:05.776820Z`) returned `updated_alert_ids = [1, 2, 3]`.

- Persisted `drift_reports` row 7 (`14:11:04.919799Z`) recorded `signals_json` with `updated_alert_ids = [1, 2, 3]`, indicating its cooldown would have been set to approximately `14:26:05Z`.
- Under the inspected implementation (`alerts.py`), a call at `14:38:29.751237Z` enters `suppressed_alert_ids` only if persisted `cooldown_until > 14:38:29.751237Z`.
- While an intervening `sync_monitoring_alerts()` / `/v1/monitoring/drift/run` execution after `14:26:05Z` and before `14:38:29.75Z` could explain `cooldown_until` being pushed past `14:38:29.75Z`, **duplicate runs do not write `DriftReportRecord` rows and subsequent runs overwrite `last_observed_at` and `cooldown_until` in place, and pre-restart server logs are not persisted in SQLite.**
- Accordingly, historical database evidence and available logs are **insufficient to prove** that an intervening call occurred. This is recorded strictly as an **unresolved historical observability gap** (not a demonstrated counter-inflation defect), and duplicate-execution audit trail logging is deferred to Phase C.

---

## 11. Automated Testing Results

The following automated pytest results were recorded prior to this documentation freeze and were **not** rerun during this documentation-only task:

- **Sandboxed unit suite (`BypassSandbox: false`):** `.\.venv\Scripts\python.exe -m pytest tests/unit -vv --tb=short -o faulthandler_timeout=30` -> **42 passed, 3 warnings in 11.63s**.
- **Combined unit + integration suite (`BypassSandbox: true`, one-time user-approved bypass required on Windows because Starlette `TestClient` / AnyIO opens loopback self-pipe sockets blocked in Standard Sandbox Mode):** `.\.venv\Scripts\python.exe -m pytest tests/unit tests/integration -v --tb=short -o faulthandler_timeout=30` -> **55 passed (42 unit + 13 integration), 0 failed, 0 skipped, 5 warnings in 18.95s**.

**Recorded warnings (5 total in combined run, non-blocking):**
1. `fastapi/testclient.py:1` — `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead.`
2. `sklearn/linear_model/_logistic.py:451` — `OptimizeWarning: Unknown solver options: iprint` (occurrence 1 of 2 in `test_learned_fusion_stacker_and_decision_explanation`)
3. `sklearn/linear_model/_logistic.py:451` — `OptimizeWarning: Unknown solver options: iprint` (occurrence 2 of 2 in `test_learned_fusion_stacker_and_decision_explanation`)
4. `mlflow/store/tracking/sqlalchemy_store.py:356` — `SADeprecationWarning: The noload loader strategy is deprecated...` (`test_local_sqlite_mlflow_logging_and_retrieval`)
5. [`src/scam_guard/api/routes.py:357`](../src/scam_guard/api/routes.py#L357) — `StarletteDeprecationWarning: 'HTTP_422_UNPROCESSABLE_ENTITY' is deprecated. Use 'HTTP_422_UNPROCESSABLE_CONTENT' instead.` (`test_persistent_history_api_flow_and_out_of_order_rejection`)

---

## 12. Manual Swagger API Verification Results

| Stage | Predictions | Drift reports | Alert counters | Qualifying windows |
|---|---:|---:|---:|---:|
| Baseline | 425 | 6 | 6 | 0 |
| First fingerprinted run | 425 | 7 | 7 | 1 |
| First duplicate run | 425 | 7 | 7 | 1 |
| Post-restart duplicate run | 425 | 7 | 7 | 1 |

*Note: Between the Dec 5 migration snapshot (`365` rows) and Dec 7 manual verification (`425` rows), 60 `sim_normal` records (`id 366..425`, `2026-12-07 06:20:59–06:21:01 UTC`, all `v1.0.0`) were present from simulation traffic and included in the 425-row drift window (`max_window_rows = 500`).*

**Observed execution details:**
- **Fingerprint throughout:** `aad16f148f724ab109a23eaf2220d8ac824f66dd07141bd4c7499fb4385b1d19`
- **Original fingerprinted report ID:** `7`
- **Original report timestamp:** `2026-12-07T14:11:04.919799Z` (`window_size = 425`, `min_prediction_id = 1`, `max_prediction_id = 425`, `new_rows_count = 425`, `is_independent_window = true`, `is_duplicate_window = false`, `prior_qualifying_critical_streak = 0`)
- **First duplicate timestamp:** `2026-12-07T14:38:29.751237Z` (`suppressed_alert_ids = [1, 2, 3]`, `updated_alert_ids = []`)
- **Post-restart duplicate timestamp:** `2026-12-07T15:28:05.776820Z` (`updated_alert_ids = [1, 2, 3]`, `suppressed_alert_ids = []`)
- **Both duplicate executions returned:**
  - `is_duplicate_window = true`
  - `is_independent_window = false`
  - `new_rows_count = 0`
  - `prior_qualifying_critical_streak = 1`
- No duplicate `drift_reports` rows were inserted (`count = 7`), report ID `7` retained its original timestamp and `is_independent_window = true`, and no artificial `consecutive_windows` increments occurred (`7` throughout). Alert `last_observed_at` timestamps (and `cooldown_until`/metadata when expired) were refreshed in SQLite.

---

## 13. Backend Restart and Persistence Verification

Host process inspection corroborated the backend restart between the first duplicate check (`14:38:29Z`) and post-restart duplicate check (`15:28:05Z`):
- **Backend (Uvicorn):** PID `17076`, startup `2026-12-07 20:55:59 IST` (`15:25:59 UTC`), port `8000`, `--workers 1` (`scam_guard.api.main:app`).
- **Frontend (Streamlit):** PID `10856`, startup `2026-12-07 19:22:38 IST`, port `8501` (`dashboard/app.py`).
- **Post-restart checks:** `GET /v1/health` returned `HTTP 200` (`status: ok`, `models_loaded: true`, `db_connected: true`, `history_store_ready: true`, `active_model_version: v1.0.0`, `active_policy_version: C_original_four_quadrant:v1.0`). Subsequent duplicate drift check at `15:28:05.776820Z` recognized fingerprint `aad16f14...` from persisted DB state.

---

## 14. Final Database Integrity and Registry Verification

Verified via WAL-aware SQLite read-only connection (`file:D:/Dev/Projects/dual-layer-scam-guard/data/scam_guard_v7e.db?mode=ro`, without `immutable=1`) and [`artifacts/registry/registry_state.json`](../artifacts/registry/registry_state.json):

- `PRAGMA integrity_check`: `[('ok',)]`
- **Table row counts:** `prediction_logs = 425`, `transactions = 425`, `transaction_history = 425`, `account_state = 411`, `feedback_records = 1`, `drift_reports = 7`, `monitoring_alerts = 3`, `admin_audit_events = 8`.
- **Legacy `drift_reports` (`id 1..6`):** All 6 have `window_fingerprint = NULL` and `is_independent_window = 0`.
- **Report `id = 7`:** Retains `checked_at = '2026-12-07 14:11:04.919799'`, `window_fingerprint = 'aad16f148f724ab109a23eaf2220d8ac824f66dd07141bd4c7499fb4385b1d19'`, `is_independent_window = 1`.
- **Monitoring alerts (`id 1..3`):** `data_drift`, `layer_disagreement`, `retrain_recommended`; all `state = 'OPEN'`, `severity = 'CRITICAL'`, `consecutive_windows = 7`, `last_observed_at = '2026-12-07 15:28:05.776820'`, `cooldown_until = '2026-12-07 15:43:05.776820'`.
- **Registry state:** `active_champion_version = "v1.0.0"`, `active_policy_name = "C_original_four_quadrant"`, `active_policy_version = "C_original_four_quadrant:v1.0"`, `shadow_challenger_version = null`.

---

## 15. Known Limitations and Deferred Engineering Work

1. **Legacy alert counter carry-over:** Pre-remediation checks (`1..6`) remain embedded in `consecutive_windows = 7` on alerts `1..3`; historical alert counts must not be interpreted as 7 independent observations.
2. **Overlapping qualifying windows:** Qualifying sliding windows spaced by `>= 25` new rows can share up to `475` of `500` records and are not statistically independent samples.
3. **Heuristic 25-row stride:** `min_new_rows_for_independent_window = 25` is an engineering configuration choice, not a statistically derived optimum.
4. **Single-process concurrency boundary:** `_DRIFT_RUN_LOCK` protects only within a single Uvicorn process (`--workers 1`); multi-worker or multi-instance deployments remain unsupported (deferred to Phase C).
5. **Unresolved duplicate-run audit gap:** Duplicate checks overwrite `last_observed_at` and (when expired) `cooldown_until` in place without recording an audit trail (deferred to Phase C).
6. **Non-production traffic mix & sparse verified labels:** Scored records reflect simulator waves and API tests rather than live production traffic, and `feedback_records = 1` is well below evaluation thresholds (`min_confirmed_feedback_samples = 20`, `min_confirmed_fraud_positives = 5`).
7. **Deferred Phase B & Phase C items:** Detailed in [`docs/deferred_engineering_backlog.md`](./deferred_engineering_backlog.md), including input validation, data quality consistency, feedback maturity/coverage alignment, batch/shadow parity, and deprecation warnings.

---

## 16. Final Acceptance Criteria Matrix

| Criterion | Source Inspection | Automated Tests | Manual Runtime | Remaining Gap / Assumption | Status |
|---|---|---|---|---|---|
| Duplicate-window detection | Yes | Yes (Phase A tests) | Yes (`14:38:29Z`, `15:28:05Z`) | No duplicate-run audit history | **PASS** |
| Min 25-new-row rule | Yes | Yes (`+5` vs `+25`) | Partial (`425` and `0` observed) | `1..24` boundary unit-tested only; assumes monotonic IDs | **PASS** |
| Overlapping-window handling | Yes | Yes | Partial (report 7 overlapped `1..365`) | Up to 475/500 overlap in qualifying runs | **PASS** |
| Single-process concurrency lock | Yes | Yes (`ThreadPoolExecutor(4)`) | Single worker verified (`--workers 1`) | Multi-worker unsafe (out of Phase A scope) | **PASS** |
| Restart persistence | Yes | Yes (`dispose_engines` + `init_db`) | Yes (restart `20:55:59 IST`, check `15:28:05Z`) | — | **PASS** |
| Legacy exclusion from streak | Yes | Yes (`test_legacy_db_migration_...`) | Yes (`1..6` ignored; report 7 `streak=0`) | Legacy alerts retain offset `6` | **PASS** |
| Sustained critical drift logic | Yes | Yes (7-window unit sequence) | Partial (`0 -> 1` live) | 3-window live escalation without disagreement unit-tested only | **PASS** |
| Warning/healthy streak resets | Yes | Yes | Not tested live | Unit-tested only | **PASS** |
| Config-driven alert thresholds | Yes | Yes (monkeypatched YAML) | Default YAML verified | Live YAML changes untested manually | **PASS** |
| Immediate multi-signal retrain | Yes | Yes | Yes (report 7) | — | **PASS** |
| Human approval requirement | Yes | Yes | Yes (`v1.0.0` unchanged) | — | **PASS** |
| Non-destructive DB migration | Yes | Yes + WAL `backup()` snapshot | Yes (`scam_guard_v7e.db` `ok`) | — | **PASS** |
| Side-effect-free dependency provenance | Yes | Yes (42 unit / 55 total) | — | Relies on installed package dist-info | **PASS** |

---

## 17. Reproducibility Instructions, Commands, and Phase A Freeze

### Relevant Verification Commands
- **Unit suite (sandbox-compatible):**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests/unit -vv --tb=short -o faulthandler_timeout=30
  ```
- **Combined unit + integration suite (requires host loopback socket access on Windows):**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests/unit tests/integration -v --tb=short -o faulthandler_timeout=30
  ```
- **Single-worker backend startup:**
  ```powershell
  .\.venv\Scripts\uvicorn.exe scam_guard.api.main:app --host 127.0.0.1 --port 8000 --workers 1
  ```

### Phase A Formal Freeze Notice
Phase A is formally **accepted (`PASS WITH DOCUMENTED LIMITATIONS`) and frozen** against the current baseline (`v1.0.0`, `C_original_four_quadrant:v1.0`, inactive shadow challenger, `data/scam_guard_v7e.db`). No further Phase A code modifications are permitted unless a newly verified defect requires reopening Phase A. No Git commit or tag has been created pending explicit authorization.
