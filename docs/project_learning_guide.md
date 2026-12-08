# Project Learning Guide: Dual-Layer Scam & Drift Guard (Beginner to Advanced)

## 1. Big-Picture Intuition (Beginner Level)

Imagine a bank checking every payment before money leaves an account:
- A **supervised model (`XGBoost`, Layer 1)** acts like a detective holding a binder of known scam patterns. If a transaction looks like historical scams, it scores high (`0.0` to `1.0`). Weakness: brand-new scam tactics ("zero-day" patterns) aren't in the binder yet.
- An **unsupervised anomaly model (`Isolation Forest`, Layer 2)** acts like a behavioral monitor trained *only* on normal transactions (`is_fraud == 0`). It asks: *"How weird is this behavior compared to normal habits?"* Weakness: unusual events (buying wedding jewelry, travelling abroad, buying a new phone) also look weird! Blocking every unusual transaction would anger real customers.
- The **Fusion Engine** combines both signals into 4 operational actions instead of a binary block/pass decision:
  - `HARD_BLOCK`: High Layer 1 risk.
  - `MANUAL_REVIEW`: Borderline Layer 1 + anomalous Layer 2 (human analyst checks it).
  - `STEP_UP_AUTH`: Low Layer 1 + anomalous Layer 2 ("layer disagreement" -> ask the user for OTP/biometric verification instead of blocking outright).
  - `APPROVE`: Normal on both layers.

## 2. Data Engineering & Leakage Prevention (Intermediate Level)

Real fraud models fail silently when datasets leak future outcomes:
- **Chronological Splitting (`src/scam_guard/training/split.py`)**: We never use random train/test splits! Months `0–4` train models, Month `5` tunes thresholds/calibration and serves as the drift baseline (`reference.parquet`), and Months `6–7` test future unseen traffic.
- **Causal Rolling Features (`src/scam_guard/data/generate_v2.py` & `src/scam_guard/features/history_store.py`)**: Every rolling average (`avg_amount_30d`), short-term velocity counter (`tx_count_10m`, `tx_count_24h`), device novelty (`is_new_device`), and geo jump (`is_geo_jump`) is computed strictly from past transactions `<= current_timestamp`. Blocked attempts increase retry velocity counters without distorting completed-spend baselines!
- **Train/Serve Feature Parity (`src/scam_guard/features/transformer.py`)**: `transform_dataframe` (training/batch) and `transform_single` (online API) compute identical 27 engineered features (`log_amount`, cyclic hour `sin`/`cos`, velocity ratio, 5 channel one-hot columns, 8 merchant category one-hot columns).

## 3. Core Algorithms & Calibration (Intermediate-Advanced Level)

- **Layer 1 (`src/scam_guard/training/train_xgb.py`)**: Gradient-boosted decision trees with `scale_pos_weight = n_legit / n_fraud` handle ~1.2% fraud imbalance, wrapped in `CalibratedClassifierCV` (sigmoid/Platt scaling) so predicted scores correspond more closely to empirical fraud probabilities.
- **Layer 2 (`src/scam_guard/training/train_anomaly.py`)**: `StandardScaler` -> optional `PCA(variance=0.95)` -> `IsolationForest(n_estimators=200)` fitted strictly on legitimate training rows. Raw scores `-decision_function(X)` are min-max quantile-normalized into `[0, 1]` using validation bounds (`iso_score_low`, `iso_score_high`).
- **Explainability (`src/scam_guard/inference/explainer.py`)**: Preloaded `shap.TreeExplainer` computes exact local log-odds feature attributions (`top_risk_drivers`) in `~1.00 ms` per request. Note: SHAP explains Layer 1 (`raw_xgb`), not causal proof or Layer 2 anomaly distance.
- **Comparative Policies (`src/scam_guard/decision/policies.py` & `cost_model.py`)**: Implements Strategies `A_xgb_only`, `B_iso_only`, `C_original_four_quadrant`, `D_conservative_additive` (requires contextual support indicators or extreme anomaly scores before escalating), `E_cost_sensitive` (minimizes expected cost `E[Cost | p]` under capacity constraints), and `F_learned_fusion` (temporally valid out-of-fold logistic meta-learner).

## 4. Production Reliability, Persistence & API Architecture (Advanced Level)

- **Atomic DB Transactions & Idempotency (`src/scam_guard/api/routes.py`, `idempotency.py`, `monitoring/db.py`)**:
  - Scoring runs inside a single ACID SQLAlchemy session with SQLite `WAL` mode, `PRAGMA foreign_keys=ON`, `busy_timeout=5000`, and bounded lock retries (`run_with_db_retry`).
  - Canonical payload SHA-256 hashing guarantees idempotent retries return `200` (`idempotency_replayed=True`) without double-counting customer velocity, while altered payloads on the same `transaction_id` return `409 Conflict`. Failed DB writes roll back atomically and return `503`.
- **7-State Evidence-Based Monitoring (`src/scam_guard/monitoring/drift_job.py`, `quality.py`, `alerts.py`)**:
  - Distinguishes `HEALTHY`, `INSUFFICIENT_DATA`, `DATA_DRIFT_DETECTED` (Benjamini-Hochberg FDR + PSI/Cohen's d/TVD effect-size gated), `DISAGREEMENT_ALERT` (all-4-quadrant breakdown), `INVESTIGATION_REQUIRED` (data quality/corruption gate), `PERFORMANCE_DEGRADED` (append-only versioned confirmed feedback excluding unresolved labels with selection-bias warnings), and `RETRAIN_RECOMMENDED` (advisory only—never auto-retrains).
- **Immutable Registry & Champion–Challenger Lifecycle (`src/scam_guard/lifecycle/`)**:
  - Packages SHA-256 verified bundles (`manifest.json`), validates checksums and ordered feature schemas before `joblib.load()`, supports in-memory shadow challenger scoring without duplicate DB writes, and performs atomic promotions and rollbacks.
