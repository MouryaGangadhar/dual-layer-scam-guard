# Technical Interview Preparation (42 Project-Specific Questions & Answers)

## Architecture & ML System Design

**1. Why combine XGBoost (supervised) with Isolation Forest (unsupervised) instead of training one larger XGBoost model?**
Historical fraud labels only cover known fraud patterns. On unseen `account_takeover` archetypes in Phase 7C/7D Leave-One-Archetype-Out tests, standalone calibrated XGBoost (`Strategy A`) achieved `0.3067` recall, whereas adding Layer 2 Isolation Forest (`Strategy D`) lifted unseen ATO intervention recall to `0.9533` while keeping false block rate at `0.00262`.

**2. What are the 4 quadrants of the risk fusion engine and why do they map to 4 actions instead of binary block/allow?**
`HIGH_XGB_HIGH_ISO` and `HIGH_XGB_LOW_ISO` map to `HARD_BLOCK`; `LOW_XGB_HIGH_ISO` (layer disagreement) maps to `MANUAL_REVIEW` when `xgb_prob >= 0.70 * xgb_threshold` and `STEP_UP_AUTH` otherwise; `LOW_XGB_LOW_ISO` maps to `APPROVE`. Multi-tiered actions avoid blocking legitimate unusual transactions (travel, festival jewelry purchases) while adding low-friction OTP verification.

**3. When did the dual-layer architecture NOT outperform standalone XGBoost?**
On the Feedzai Bank Account Fraud (`Base.csv`) benchmark (`N=205,011`), Isolation Forest achieved near-random PR-AUC (`0.01554` with PCA) and generated `5,490` disagreement interventions (`5,438` `STEP_UP_AUTH` + `52` `MANUAL_REVIEW`) to capture only `59` extra frauds (`0.24531` -> `0.26581`). Standalone XGBoost (`PR-AUC 0.19296`) is preferable for static account-opening tabular features without sequential behavioral history.

**4. How did you validate the PaySim benchmark without falling into simulator balance-quirk leakage?**
PaySim's `newbalanceOrig` / `newbalanceDest` leak post-transaction outcomes, and even pre-transaction `oldbalanceOrg` reflects a simulator quirk where `oldbalanceOrg == amount` for 97.82% of fraud vs. 0% legit. We separated **Config P1** (with pre-tx balances) from **Config P2** (balance-quirk-free causal customer/destination rolling counts & amount ratios), where hybrid intervention recall rose from `0.42427` to `0.52630` and simulated cost dropped from `965,020` to `851,565.0`.

**5. Why did you add a `v2` causal synthetic generator in Phase 7C?**
Phase 7A diagnosed that the initial generator sampled rolling features independently rather than deriving them from actual per-account transaction logs. `src/scam_guard/data/generate_v2.py` (`compute_causal_behavioral_features`) computes `avg_amount_30d`, `tx_count_10m`, `tx_count_24h`, `seconds_since_last_tx`, `is_new_device`, and `is_geo_jump` strictly from chronologically prior account events.

**6. How does `FeatureTransformer` guarantee train/serve feature parity?**
`transform_dataframe()` (training/batch) and `transform_single()` (online inference) in `src/scam_guard/features/transformer.py` emit identical 27 ordered columns (`NUMERIC_ENGINEERED_FEATURES` + `CHANNEL_CATEGORIES` + `MERCHANT_CATEGORIES`) validated at bundle load time by `load_validated_bundle`.

**7. Why calibrate XGBoost probabilities with `CalibratedClassifierCV`, and why is `raw_xgb` also saved?**
`scale_pos_weight` (~82.3) shifts XGBoost log-odds upward, inflating raw predicted probabilities. Sigmoid calibration on validation Month 5 aligns scores with true empirical fraud rates for expected-cost optimization, while `raw_xgb.joblib` is retained because `shap.TreeExplainer` cannot inspect a `CalibratedClassifierCV` wrapper directly.

**8. What are the limitations of TreeSHAP explanations in this platform?**
`ShapRiskExplainer` (`src/scam_guard/inference/explainer.py`) explains Layer 1 (`raw_xgb`) log-odds feature contributions only. It does not explain causal proof of fraud or Layer 2 Isolation Forest path lengths.

**9. How did PCA affect Isolation Forest in Layer 2?**
Standardizing 27 features and compressing via `PCA(variance=0.95)` reduced dimensionality to `21` components (`0.95847` variance retained on v1.0.0) and slightly compressed correlated one-hot indicator dimensions while preserving validation PR-AUC (`0.40981` vs `0.41126`).

**10. How are Isolation Forest scores normalized cleanly without leaking test distributions?**
`normalize_anomaly_scores` clips `(-decision_function(X) - score_low) / (score_high - score_low)` to `[0, 1]` using fixed validation quantiles (`score_quantile_low=0.05`, `score_quantile_high=0.995`) persisted in `feature_metadata.json` / bundle `manifest.json`.

---

## Decision Policies & Cost Optimization

**11. Why did `C_original_four_quadrant` create excessive legitimate interventions (`2.253%`) on causal v2 data?**
Every isolated anomaly (`LOW_XGB_HIGH_ISO`), including cold-start new accounts or legitimate festival purchases, triggered `STEP_UP_AUTH`. In Phase 7D `D_conservative_additive` (`policy_version: D_conservative_additive:p7d-frozen-v1`), escalation requires contextual corroboration (`multi_indicator_count >= 2` or extreme `iso_score >= 0.92`), cutting legitimate-only intervention rate from `0.02253` to `0.00785` across 3 fresh final seeds (`[404, 505, 606]`).

**12. How does `Strategy E (E_cost_sensitive)` make decisions?**
It computes an uplifted probability `p_eff` from Layer 1 + contextual Layer 2 signal, evaluates `BusinessCostModel.expected_action_costs(p_eff)` across `APPROVE`, `STEP_UP_AUTH`, `MANUAL_REVIEW`, and `HARD_BLOCK`, enforces `min_block_prob_floor=0.30` and manual review capacity budget (`max_manual_review_rate=0.015`), and chooses the minimum-expected-cost action.

**13. Why didn't you auto-promote Strategy E even though its simulated cost (`45,971.7`) is lower than Strategy D (`65,914.6`)?**
Strategy E's lower cost assumes zero unmodeled customer churn beyond `80 * abandonment_rate` while raising legitimate intervention rate to `4.341%` (`0.04341` vs `0.00785` in Strategy D) and manual review workload to `1.058%`. Strategy D offers a safer low-friction candidate pending stakeholder acceptance.

**14. What is the difference between `overall_intervention_rate` and `legitimate-only intervention rate` (`TotInt`)?**
`overall_intervention_rate = (total - approve) / total_rows` includes confirmed frauds in both numerator and denominator, whereas `legitimate_intervention_rate = fp_intervened / legit_count` measures friction strictly on genuine customers. On Seed 404 Strategy D, they are `0.02097` vs. `0.00433`.

**15. What does `total_intervened_recall` mean vs `strict_block_recall`?**
`strict_block_recall` counts only `HARD_BLOCK` hits (`0.7094` on 5-seed Strategy D); `total_intervened_recall` (`0.7545`) counts `HARD_BLOCK + MANUAL_REVIEW + STEP_UP_AUTH` flags, which assumes challenges actually stop fraud rather than proving 100% prevention.

---

## Durable Persistence, Idempotency & Concurrency

**16. Why was `BackgroundTasks` DB logging replaced in Phase 7E?**
If the API returned `200 OK` and queued a `BackgroundTask` write that later failed or occurred before crash/restart, the caller believed scoring persisted while the database lost the record—violating auditability and starving drift monitors. Phase 7E uses synchronous atomic SQLAlchemy sessions (`_score_and_persist_atomically`).

**17. How do you guarantee zero partial writes across `transactions`, `transaction_history`, `account_state`, and `prediction_logs`?**
All 4 operations execute inside a single `with get_session()` SQLAlchemy unit-of-work with `PRAGMA foreign_keys=ON` and `session.flush()` ordering. On any exception (`OperationalError`, `OutOfOrderEventError`), `session.rollback()` reverts everything cleanly and returns HTTP `503` (or `422`).

**18. How is idempotency enforced when clients retry `POST /v1/score`?**
`compute_payload_hash()` canonicalizes timestamps to UTC and hashes normalized fields via SHA-256. Exact retries matching `transactions.transaction_id` + `payload_hash` return cached `200` (`idempotency_replayed=True`) without re-incrementing velocity counters. Different payloads with an existing ID return `409 Conflict`.

**19. What happens if two identical concurrent `POST /v1/score` requests race simultaneously?**
The unique constraint on `transactions.transaction_id` causes the second committer to hit `IntegrityError`. Our handler rolls back, reads the committed row, and returns either `200` (`idempotency_replayed=True`) if `payload_hash` matches or `409 Conflict` if it differs.

**20. Why does `SQLiteTransactionHistoryStore` separate attempted transactions from completed payments?**
Attackers whose `HARD_BLOCK` attempts fail still retry rapidly—counting attempted transactions in `tx_count_10m` and `tx_count_24h` preserves velocity burst detection. Meanwhile, excluding `HARD_BLOCK` amounts from `avg_amount_30d` (`is_completed_payment=False`) prevents blocked fraud from inflating normal customer spend averages.

**21. How are out-of-order (late) events handled?**
If `event_timestamp < account_state.last_event_timestamp`, `late_event_policy="reject"` raises `OutOfOrderEventError` -> atomic rollback + HTTP `422`. `late_event_policy="quarantine"` logs the response without corrupting active rolling counters.

**22. How does SQLite handle concurrent writes, and how would you scale to multi-worker production?**
SQLite uses `PRAGMA journal_mode=WAL`, `synchronous=NORMAL`, `busy_timeout=5000`, and `run_with_db_retry(max_retries=4)`. Multi-worker horizontal scaling requires switching `DATABASE_URL` to PostgreSQL (supported by identical SQLAlchemy 2.0 ORM models + `psycopg`) and row-level locking per `account_id`.

---

## Evidence-Based Drift Monitoring & Feedback

**23. Why did Phase 7E replace direct `RETRAIN_REQUIRED` alerts with a 7-state state machine?**
Sending corrupted/NaN input or covariate shift directly to `RETRAIN_REQUIRED` risks poisoning models or crying wolf. Now data corruption enters `INVESTIGATION_REQUIRED`, covariate shift enters `DATA_DRIFT_DETECTED`, disagreement spikes enter `DISAGREEMENT_ALERT`, confirmed-label drops enter `PERFORMANCE_DEGRADED`, and `RETRAIN_RECOMMENDED` requires combined/sustained evidence + human approval.

**24. How do you control false positives when monitoring 9 features simultaneously?**
`evaluate_drift_dataframes` computes raw `ks_2samp` and categorical contingency p-values, adjusts all raw p-values jointly using **Benjamini-Hochberg FDR** (`benjamini_hochberg_adjust`), and requires **both** `fdr_qvalue < 0.01` AND practical effect size (`PSI >= 0.20` or `|Cohen's d| >= 0.25`; categorical shift `>= 0.10` or `TVD >= 0.10`), plus separate `missingness_shift >= 0.05` detection.

**25. How do you handle sparse categories in Chi-square drift tests?**
`_safe_categorical_test` pools rare categories (`< 1%` in reference) into `__RARE_OTHER__`; if minimum expected contingency count is still `< 5`, it falls back to `fisher_exact` for `2x2` tables or rare-tail bucketing and emits `sparse_warning=True`.

**26. Why is `PENDING_INVESTIGATION` feedback never coerced to `CONFIRMED_LEGIT`?**
Unresolved investigations are neither fraud nor legit; coercing them inflates false negative/precision metrics arbitrarily. `evaluate_verified_performance` tracks `unresolved_count` separately and restricts metrics to latest `feedback_version` rows marked `CONFIRMED_FRAUD` or `CONFIRMED_LEGIT`.

**27. What is label selection bias in fraud monitoring, and how does the platform surface it?**
Analysts mainly investigate intervened transactions (`HARD_BLOCK` / `MANUAL_REVIEW`), leaving `APPROVE` false negatives unlabeled until delayed chargebacks arrive. If `> 70%` of confirmed labels come from intervened decisions or `< 5` approved transactions are confirmed, `evaluate_verified_performance` sets `selection_bias_warning=True`.

**28. How do you prevent alert fatigue across repeated polling cycles?**
`sync_monitoring_alerts` in `src/scam_guard/monitoring/alerts.py` deduplicates active alerts by `alert_key`, increments `consecutive_windows`, suppresses repeated notifications during `alert_cooldown_minutes=15`, supports analyst acknowledgement, and auto-resolves (`RESOLVED`) when healthy conditions return.

---

## Performance, Model Lifecycle & Security

**29. What caused the apparent `61.75 ms` vs `20.38 ms` latency gap between Phase 7D in-process benchmarks and API benchmarks?**
`tracemalloc.start()` was left active during the Phase 7D in-process timed loop, instrumenting NumPy/sklearn allocations inside Isolation Forest scoring (`48.34 ms` artificial spike). Removing `tracemalloc` from timed loops and running memory profiling separately yielded clean `8.0018 ms` p50 for Isolation Forest and `10.1672 ms` full in-process scoring.

**30. Did enabling `joblib` multithreading (`n_jobs=4`) speed up single-transaction Isolation Forest scoring?**
No—it made it **3x slower** (`8.47 ms` p50 -> `25.40 ms` p50) because thread-pool dispatch overhead outweighs evaluating 200 shallow trees on a `(1, 27)` NumPy vector. Single-threaded dispatch is optimal for single-row scoring, while `score_batch_transactions` vectorizes `N=100` in `18.57 ms` (`5,386.19 rps`).

**31. What optimization cut context extraction time by ~65x?**
Replacing `pd.DataFrame([payload])` per request with pure-Python dictionary arithmetic in `extract_context_single()` cut context computation from `1.2022 ms` p50 to `0.0185 ms` p50 (matching batch DataFrame logic within `1e-4`).

**32. What prevents corrupted or schema-incompatible bundles from loading into production?**
`load_validated_bundle` (`src/scam_guard/inference/loader.py`) checks required manifest keys, rejects path traversal (`..` / absolute paths), verifies ordered `feature_names == FEATURE_NAMES` (`BundleCompatibilityError`), and verifies per-file SHA-256 checksums (`BundleIntegrityError`) **before** calling `joblib.load()`.

**33. Why are checksums alone insufficient against a compromised filesystem, and what would you use in banking?**
An attacker with write access to disk could modify both a `.joblib` pickle and `manifest.json`. Banking environments require asymmetric cryptographic bundle signing (KMS/Cosign) or pickle-free formats like ONNX / XGBoost JSON (`save_model("xgb.json")`).

**34. How does shadow challenger scoring avoid corrupting live operations or history?**
When `PUT /v1/admin/models/shadow` enables a challenger (`v2.0.0-conservative-d`), `DualLayerInferenceEngine` runs `shadow_bundle` strictly in memory after champion scoring, attaching `shadow_decision` and `shadow_model_version` to the same response and `PredictionLog` row—writing zero duplicate ledger or history records.

**35. How do promote and rollback guarantee no half-written registry states?**
`ModelLifecycleManager` serializes `registry_state.json` via temp-file write + POSIX/Windows atomic `os.replace()` (`atomic_write_json`), records `previous_champion` in `rollback_history`, logs to `admin_audit_events`, and hot-swaps the engine bundle cleanly.

**36. How does local MLflow tracking run without an external MLflow server?**
`src/scam_guard/training/mlflow_tracker.py` defaults to a local D-drive SQLite backend (`sqlite:///D:/Dev/Projects/dual-layer-scam-guard/.cache/mlflow.db`) with artifact root `.cache/mlartifacts/`, logging parameters, dataset hashes, metrics, manifests, and PNG plots directly.

**37. Why did `TestClient` hang under Windows Standard Sandbox during early Phase 7E testing, and how was it diagnosed?**
Running `pytest -o faulthandler_timeout=10` dumped thread stacks showing `asyncio.proactor_events._make_self_pipe` -> `socket._fallback_socketpair()` -> `accept()` hanging because Windows sandbox blocked local loopback socketpairs. Running `TestClient` tests with loopback permission resolved it immediately (`~6-7s`).

**38. What security improvements were applied to `compose.yaml`, CORS, and the drift worker?**
Ports bind strictly to `127.0.0.1`, `CORS_ALLOW_ORIGINS` avoids credentialed wildcard `"*"` defaults, `.env.example` uses placeholder keys, batch scoring is capped at `500` items (`422` above limit), and `monitoring/worker.py` + Dockerfiles handle `SIGTERM` graceful shutdown.

**39. Why was Docker deployment marked "Not Verified" in Phase 7F?**
Checking `docker --version` showed Docker is not installed (`DOCKER_NOT_FOUND`), and per environment constraints we did not install Docker Desktop or consume C-drive WSL2 VHDX space (~2–3 GB). Static configuration hygiene was verified via automated tests while runtime `docker compose up` stays honestly unverified.

**40. How do `PolicyRegistry` and `ModelLifecycleManager` interact if an admin swaps policy vs. promotes a bundle?**
`ModelLifecycleManager.promote_candidate` loads the target bundle's coupled thresholds and policy (`D_conservative_additive` in `v2.0.0-conservative-d`), ensuring thresholds, normalization bounds, and fusion rules remain mutually consistent; admins can also test policies live or in shadow mode via `/v1/admin/policy`.

**41. What makes this project production-aware yet clearly a portfolio system rather than banking-grade?**
It implements real ACID transactions, idempotency, schema checks, checksum validation, BH-FDR drift monitoring, label-bias auditing, and lifecycle governance—while transparently documenting gaps like shared admin keys (vs. mTLS/OIDC), SQLite single-writer locks (vs. HA PostgreSQL), pickle deserialization caveats, and synthetic data limits.

**42. If a real payment processor adopted this system tomorrow, what are the first three steps before live traffic?**
1) Replace `X-Admin-Key` + CORS with gateway mTLS/JWT RBAC and migrate `DATABASE_URL` to managed PostgreSQL with per-account locking; 2) Train and calibrate Layer 1/Layer 2 on historical production payment logs (or select Strategy A if Layer 2 underperforms on static data); 3) Run champion/challenger in shadow mode while collecting random-audit labels on approved transactions to measure unbiased precision/recall before gradual rollout.

---

## Post-Acceptance Remediation & Input/Monitoring Hardening (Phases A–B2)

**43. How did you prevent repeated `/v1/monitoring/drift/run` calls from inflating `consecutive_windows`?**
`compute_window_fingerprint()` computes a deterministic SHA-256 hash over ordered `(PredictionLog.id, PredictionLog.transaction_id)` pairs. `run_drift_analysis()` checks both duplicate fingerprints (`is_duplicate_window`) and whether at least `min_new_rows_for_independent_window` (`25` in `drift_config.yaml`) new prediction IDs have arrived since the last qualifying independent window, passing `advance_window_counter=is_independent_window` into `sync_monitoring_alerts()`.

**44. How are persisted alert cooldowns decoupled from independent window progression?**
`MonitoringAlertRecord.cooldown_until` is stored in SQLite (`15` minutes) and evaluated against UTC `datetime.now(timezone.utc)` across server restarts. `if advance_window_counter: existing.consecutive_windows += 1` executes outside the `cooldown_until` `if/else`, so duplicate checks never increment counters regardless of whether cooldown is active (`suppressed_alert_ids`) or expired (`updated_alert_ids`).

**45. How do you reject Swagger placeholder inputs without blocking genuine unseen categorical values?**
`TransactionRequest` rejects exact case-insensitive `"string"` placeholders, empty/whitespace values, control characters, non-finite floats (`allow_inf_nan=False`), invalid `ip_country` codes (requiring 2-letter `^[A-Z]{2}$`), and invalid `traffic_mode` values at both HTTP endpoints (`422`) and direct Python `DualLayerInferenceEngine` entry points (`ValueError`)—while permitting genuine unfamiliar category tokens (`"BNPL"`, `"CRYPTO_RAIL"`, `"healthcare"`, `"DEV_PIXEL_99"`) and even legitimate substrings like `"TX_STRING_001"`. Unseen categories map to zero one-hot columns in the frozen 27-feature `FeatureTransformer` without retraining or expanding features, and remain persisted verbatim for `UNKNOWN_CHANNEL_VALUES` / `UNKNOWN_MERCHANT_VALUES` monitoring.

**46. Why didn't you enforce `tx_count_10m <= tx_count_24h` as a strict schema validation rule?**
Empirical inspection of `data/processed/test.parquet` (from the Phase 1–6 synthetic generator sampled by `/v1/simulate(mode="normal")`) showed `132` existing holdout rows with `tx_count_10m > tx_count_24h`. Adding an unverified cross-field rule would have broken existing simulation waves; preserving dataset semantics avoided introducing false validation regressions.

**47. What bug existed in `mature_cohort_coverage_rate` and verified performance gating?**
`evaluate_verified_performance()` previously divided total confirmed labels (including feedback on immature `< 24h` predictions) by `mature_predictions` and returned `degraded=False` when sample thresholds (`confirmed >= 20`, `fraud >= 5`) were not met. We aligned the numerator (`mature_confirmed_count` restricted to `scored_at <= maturity_cutoff`) and added explicit `evaluation_status` (`"INSUFFICIENT_EVIDENCE"` / `"DEGRADED"` / `"HEALTHY"`) surfaced in `/v1/metrics` and Streamlit Tab 6.

**48. Why did a live Swagger `POST /v1/score` `"string"` test return `409` right after editing `schemas.py`, even though all unit/integration tests passed?**
The single-worker Uvicorn process (`PID 17076`) had started earlier without `--reload`, so it still served the pre-edit `TransactionRequest` schema (`ip_country.maxLength = 16` in `/openapi.json`), letting `"string"` collide with legacy row `id = 361` at the idempotency check. Restarting Uvicorn cleanly resolved the mismatch (`HTTP 422`).
