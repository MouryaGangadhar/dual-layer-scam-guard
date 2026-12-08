# Causal Synthetic Transaction Generator v2 (Phase 7C)

**Module:** `src/scam_guard/data/generate_v2.py`  
**Output Directory:** `data/synthetic_v2/seed_{101,202,303}/transactions_v2.parquet` (original `data/raw/transactions.parquet` preserved untouched).

---

## 1. Architectural Corrections Over v1

Phase 7A identified that the original generator (`generate_data.py`) sampled rolling behavioral fields independently per row (`100%` timestamp-delta mismatch on active accounts) and produced unrealistic univariate shortcuts (`amount_to_avg_ratio` AUC `0.9648`, `tx_count_10m` AUC `0.9573`).

Generator v2 fixes both flaws through a **causal chronological event simulator**:
1. **Persistent Accounts (`n_accounts = 2,400` per seed):** Each account carries a static home city, primary device, secondary upgrade device, spending distribution (`lognormal(7.15, 0.72)` clipped to `[250, 40000]`), preferred channels, and onboarding timestamp (`85%` pre-existing, `15%` onboarding gradually across Months 0–7 as true cold-start accounts).
2. **Raw-Event Injection Before Feature Aggregation:** Both legitimate transactions (including `2.5%` natural quick split/retry bursts, `1.5%` legitimate high-value splurges, `1.3%` travel/geo events, and `1.2%` device upgrades) and the 5 fraud archetypes are emitted as raw transaction events first.
3. **Strictly Causal Rolling Computation (`compute_causal_behavioral_features`):** Events are sorted stably by `(timestamp, transaction_id)`. For event $i$, rolling features are computed using **only** prior events $j < i$ for that `account_id`:
   - `avg_amount_30d`: rolling mean over `[t_i - 30d, t_i)` (cold-start prior fixed at `1500.0` when `prior_tx_count_30d == 0`).
   - `tx_count_10m` / `tx_count_24h`: exact prior event counts in `[t_i - 10m, t_i)` and `[t_i - 24h, t_i)`.
   - `seconds_since_last_tx`: actual `(t_i - t_{last}).total_seconds()` capped at `604800.0` for cold-start.
   - `is_new_device`: `1` iff `device_id` has not appeared in prior account events (`0` on cold-start onboarding event).
   - `is_geo_jump`: `1` iff `ip_country != last_country` or (`location != last_location` and `delta < 6h`).
   - `fraud_archetype` and `is_fraud` are **never** accessed during rolling aggregation; they remain evaluation metadata only.

---

## 2. Historical Feature Validation & Realism Comparison

| Verification Check | Original Generator (v1) | Causal Generator (v2, Seed 101) |
|---|---|---|
| Timestamp delta vs. `seconds_since_last_tx` mismatch (top active accounts) | `100.0%` | **`0 / 522` (`0.00%`)** |
| Future-mutation invariance (`tests/unit/test_generator_v2.py`) | Not tested | **Verified (`PASS`)** |
| Top univariate ROC-AUC (`amount_to_avg_ratio`) | `0.9648` | **`0.6994`** |
| Top univariate ROC-AUC (`tx_count_10m`) | `0.9573` | **`0.7039`** |
| Top univariate ROC-AUC (`velocity_burst_ratio`) | `0.9123` | **`0.7041`** |
| Full XGBoost Test PR-AUC | `0.9781` | **`0.8321`** (Seed 101) |

---

## 3. Dataset Partitions & Fraud Archetypes (`Seeds 101, 202, 303`)

Each seed spans 8 chronological months (`Months 0–3` Train, `Month 4` Calibration `val_cal`, `Month 5` Threshold Optimization `val_thr`, `Months 6–7` untouched Holdout Test):

| Seed | Total Rows | Accounts | Total Fraud (`Rate`) | Train (`M0–3`) | Cal (`M4`) | Thr (`M5`) | Holdout (`M6–7`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `101` | 77,408 | 2,400 | 1,804 (`2.331%`) | 38,648 (`911` fraud) | 9,646 (`219` fraud) | 9,709 (`224` fraud) | 19,405 (`450` fraud) |
| `202` | 77,392 | 2,400 | 1,784 (`2.305%`) | 38,681 (`886` fraud) | 9,616 (`229` fraud) | 9,691 (`219` fraud) | 19,404 (`450` fraud) |
| `303` | 77,304 | 2,400 | 1,799 (`2.327%`) | 38,628 (`901` fraud) | 9,696 (`220` fraud) | 9,642 (`227` fraud) | 19,338 (`451` fraud) |

**Five Simulated Fraud Archetypes (Evaluation Metadata Only):**
1. `account_takeover` (`200` rows/seed): Unfamiliar device + city/country shift + `1.8x–5.2x` baseline spend.
2. `velocity_burst` (`784–804` rows/seed across multi-tx bursts): `3–5` rapid transactions spaced `25s–160s` apart (`0.8x–2.3x` spend).
3. `unfamiliar_device_stealth` (`200` rows/seed): Late-night (`00:00–04:59`) domestic transaction from a new device, no burst (`1.3x–2.9x`).
4. `payment_sequence_escalation` (`400` rows/seed across 2-step sequences): Low-value probe (`50–260`) followed `75s–420s` later by escalated cashout (`2.0x–4.6x`).
5. `abnormal_spending_pattern` (`200` rows/seed): Known device, domestic location, daytime `jewelry`/`electronics`/`gaming` spend (`2.4x–5.6x` baseline).

---

## 4. Synthetic Assumptions & Limitations
- Simulated behaviors represent plausible rule-free statistical archetypes rather than live bank scam topologies.
- Controlled simulated unseen-archetype experiments **do not establish genuine real-world zero-day fraud detection capability**.
- Fraud rate (`~2.3%`) is intentionally higher than typical `0.1%–1.0%` retail banking rates to ensure sufficient per-archetype statistical power (`50–200` holdout frauds per excluded archetype) for confidence intervals.
