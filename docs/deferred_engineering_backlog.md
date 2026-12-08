# Deferred Engineering Backlog (Post-Phase A)

**Baseline Reference:** Accepted & Frozen Phase A (`v1.0.0`, `C_original_four_quadrant:v1.0`, single-worker SQLite runtime)  
**Purpose:** Track non-Phase-A audit findings and engineering improvements across **Phase B** and **Phase C** without altering frozen Phase A behavior or Phase 7D–7F model artifacts.

---

## Phase B — Data and Performance Reliability

1. **Placeholder input validation:**
   - Reject or flag synthetic/Swagger placeholder inputs (e.g., `transaction_id: "string"`, default swagger payloads) before polluting `transactions` and `prediction_logs` ledgers.
2. **Genuine unseen categorical value handling:**
   - Distinguish genuine novel category emergence (drift/new merchant/channel types) from malformed/corrupt strings across feature transformation and quality checks.
3. **Data quality monitoring reliability:**
   - Ensure `run_drift_analysis()` and `/v1/monitoring/quality` pass identical, complete columns into `evaluate_data_quality()` (e.g., `device_id` is currently omitted when building `cur_df` in `run_drift_analysis()` while checked in `quality.py:75`), and standardize `data_quality` status keys (`status` vs. `severity` / `quality_alert`) consumed by `drift_history`.
4. **Mature-cohort label coverage calculation:**
   - Align numerator and denominator in `evaluate_verified_performance()` (`src/scam_guard/monitoring/drift_job.py:218-266`) so `mature_cohort_coverage_rate` divides **confirmed labels belonging to mature predictions** (`scored_at <= maturity_cutoff`) by `mature_predictions`, rather than mixing immature labeled transactions into the numerator.
5. **Feedback maturity and eligibility consistency:**
   - Ensure verified-performance gating consistently accounts for `feedback_maturity_hours` (`24`h) across precision/recall metrics, `feedback_records`, and `admin` reporting endpoints.
6. **Selection bias handling:**
   - Surface stratified/weighted feedback metrics or sampling guidance separating intervened outcomes (`HARD_BLOCK`, `MANUAL_REVIEW`, `STEP_UP_AUTH`) from random-audit `APPROVE` outcomes so selection bias flags are actionable.
7. **Explicit insufficient-evidence performance gate status:**
   - Replace ambiguous `degraded = False` reporting when `sufficient_for_perf_gate = False` with an explicit status (e.g., `INSUFFICIENT_EVIDENCE` / `evaluated: False`) so dashboards and alerts do not confuse lack of labels with healthy model performance.
8. **Consistent monitoring response schemas:**
   - Standardize response schema shapes across `/v1/monitoring/drift/latest`, `/v1/monitoring/drift/run`, `/v1/monitoring/drift/history`, `/v1/monitoring/quality`, `/v1/monitoring/feedback-stats`, and `/v1/metrics`.

---

## Phase C — Engineering Consistency

1. **Direct Python batch and single-inference parity:**
   - Verify and enforce identical feature ordering, context computation, calibration, anomaly scoring, and policy output across direct Python batch scoring helpers and single-row API scoring paths.
2. **Shadow inference consistency:**
   - Ensure shadow challenger / shadow policy fields (`shadow_decision`, `shadow_model_version`) behave consistently across single `/v1/score`, batch `/v1/score/batch`, idempotent replay responses, and persisted `prediction_logs` metadata.
3. **MLflow tracking configuration consistency:**
   - Align `mlflow_tracking_uri` defaults (`config.py` HTTP vs. local file/SQLite tracking store used in offline scripts/tests) and ensure offline runs never emit misleading remote connection warnings.
4. **Administrative endpoint authorization review:**
   - Audit all `/v1/admin/*`, alert acknowledgement, and lifecycle endpoints (`X-Admin-Key`, default `local-dev-admin-key` guardrails in non-dev environments, audit event completeness).
5. **Alert cooldown and duplicate-execution audit trail:**
   - Record lightweight observability/audit telemetry for duplicate drift executions and `cooldown_until` refreshes (resolving the Phase A historical observability gap where intermediate duplicate calls and `cooldown_until` timestamps are overwritten in place), and clarify `updated_alert_ids` naming/semantics in API schemas.
6. **Legacy alert counter display clarification:**
   - Clearly annotate pre-Phase-A `consecutive_windows` offsets on existing alerts in `/v1/monitoring/alerts` and the Streamlit dashboard so operators distinguish historical pre-remediation counts from fingerprinted Phase A qualifying windows.
7. **Existing dependency and deprecation warnings:**
   - Address the 5 warnings observed in the combined pytest suite:
     - `StarletteDeprecationWarning` (`fastapi/testclient.py:1` `httpx2` notice)
     - `OptimizeWarning` (`sklearn/linear_model/_logistic.py:451` `Unknown solver options: iprint` in `test_learned_fusion_stacker_and_decision_explanation`)
     - `SADeprecationWarning` (`mlflow/.../sqlalchemy_store.py:356` `noload` mapper warning)
     - `StarletteDeprecationWarning` (`src/scam_guard/api/routes.py:357` `HTTP_422_UNPROCESSABLE_ENTITY` -> `HTTP_422_UNPROCESSABLE_CONTENT`)
8. **Multi-worker and multi-instance concurrency limitations:**
   - Replace/augment in-process `_DRIFT_RUN_LOCK` (`threading.Lock`) with database-level transactional serialization / advisory locking if Uvicorn is ever scaled beyond `--workers 1`.
9. **Deployment and operational reproducibility:**
   - Standardize environment startup documentation, Docker/compose verification, single-command runtime health/smoke verification, and clean git/artifact release tagging workflows.
