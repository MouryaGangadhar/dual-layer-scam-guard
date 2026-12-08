# Persistent Chronological Transaction History Store

## Problem Solved

Phase 7A identified that original synthetic data lacked true causal account activity, and Phase 1–6 online serving relied on a process-local `InMemoryHistoryStore` that lost state on restarts and failed multi-worker consistency.

Phase 7E implements `SQLiteTransactionHistoryStore` (`src/scam_guard/features/history_store.py`) backed by indexed `account_state` and `transaction_history` tables.

## Causal Rolling Feature Semantics

When `use_persistent_history=True` is passed to `/v1/score` (or when calling `compute_behavioral_context_in_session` directly):
1. **Strict Causality**: Queries only rows with `event_timestamp <= current_utc_timestamp` **prior** to inserting the current transaction.
2. **Attempted Velocity vs. Completed Baseline Spend**:
   - `tx_count_10m`, `tx_count_24h`, and `seconds_since_last_tx` include **all attempted (non-quarantined) transactions** (`velocity_scope="attempted"` by default), so rapid attacker retries after `HARD_BLOCK` still escalate velocity signals.
   - `avg_amount_30d` aggregates **only `is_completed_payment=True` transactions** (`decision_outcome == "APPROVE"`), preventing large blocked scam attempts from inflating a victim's normal spend baseline.
3. **Cold-Start Handling**:
   - Accounts with no prior `transaction_history` receive `tx_count_10m=0`, `tx_count_24h=0`, `seconds_since_last_tx=604800.0` (`COLD_START_SECONDS_CAP`), `is_new_device=0`, `is_geo_jump=0`, and fallback `avg_amount_30d` (`1500.0` or request baseline).
4. **Device & Geo Signals**:
   - `is_new_device = 1` when `device_id` has not previously appeared in `transaction_history` for that account.
   - `is_geo_jump = 1` when `ip_country` differs from the account's previous event country, or when `location` changes within 6 hours (`21600` seconds) with known locations.

## Late / Out-of-Order Events & Same-Timestamp Ordering

- All timestamps are normalized to UTC via `normalize_utc_timestamp`.
- Same-timestamp events (`ts == last_event_timestamp`) are deterministically ordered by `(event_timestamp ASC, transaction_id ASC)`.
- Out-of-order events (`ts < account_state.last_event_timestamp`) support two explicit policies:
  - `late_event_policy="reject"` (default): raises `OutOfOrderEventError` -> API rolls back atomically and returns **HTTP `422`**.
  - `late_event_policy="quarantine"`: accepts scoring in audit mode (`quarantine_late_event=True`) without mutating active rolling history counters or `account_state.last_event_timestamp`.

## Single-Node SQLite vs. Multi-Worker Concurrency

- SQLite single-node concurrency relies on WAL + `busy_timeout=5000` + unique constraints on `transactions.transaction_id` and `transaction_history.transaction_id`.
- For multi-instance horizontal scaling, swap `DATABASE_URL` to PostgreSQL (preserving identical SQLAlchemy models and session boundaries) and optionally shard or acquire `SELECT ... FOR UPDATE` locks per `account_id`.
