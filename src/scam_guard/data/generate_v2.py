"""Causal chronological synthetic transaction generator v2 (Phase 7C).

Fixes all Phase 7A realism and history-consistency issues without modifying the original
Phase 1 generator or data/raw/transactions.parquet:
- Persistent accounts with evolving activity and cold-start onboarding across Months 0-7.
- Behavioral features (tx_count_10m, tx_count_24h, seconds_since_last_tx, avg_amount_30d,
  is_new_device, is_geo_jump) computed strictly causally from prior chronological events.
- Fraud scenarios are injected as raw events BEFORE causal rolling aggregation, ensuring
  zero target/future leakage and natural behavioral overlap with legitimate traffic.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from scam_guard.data.adapters import CHANNEL_CATEGORIES, MERCHANT_CATEGORIES

FRAUD_ARCHETYPES: tuple[str, ...] = (
    "account_takeover",
    "velocity_burst",
    "unfamiliar_device_stealth",
    "payment_sequence_escalation",
    "abnormal_spending_pattern",
)

COLD_START_DEFAULT_AVG_AMOUNT = 1500.0
COLD_START_SECONDS_CAP = 604800.0


@dataclass
class _AccountRollingState:
    history_30d: deque[tuple[pd.Timestamp, float]] = field(default_factory=deque)
    sum_30d: float = 0.0
    timestamps_24h: deque[pd.Timestamp] = field(default_factory=deque)
    seen_devices: set[str] = field(default_factory=set)
    last_ts: pd.Timestamp | None = None
    last_country: str | None = None
    last_location: str | None = None


def compute_causal_behavioral_features(events_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly pre-transaction causal behavioral features on sorted raw events.

    Required input columns:
      transaction_id, account_id, timestamp, amount, channel, merchant_category,
      device_id, ip_country, location, account_open_ts
    Optional metadata columns preserved if present:
      month, is_fraud, fraud_archetype, scenario
    """
    ordered = events_df.copy()
    ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], utc=False)
    ordered["account_open_ts"] = pd.to_datetime(ordered["account_open_ts"], utc=False)
    ordered = ordered.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)

    n = len(ordered)
    avg_amt_30d = np.empty(n, dtype=np.float64)
    tx_count_10m = np.empty(n, dtype=np.int64)
    tx_count_24h = np.empty(n, dtype=np.int64)
    sec_since_last = np.empty(n, dtype=np.float64)
    acct_age_days = np.empty(n, dtype=np.float64)
    is_new_dev = np.empty(n, dtype=np.int64)
    is_geo_jump = np.empty(n, dtype=np.int64)
    prior_tx_cnt = np.empty(n, dtype=np.int64)

    states: dict[str, _AccountRollingState] = {}

    accts = ordered["account_id"].astype(str).to_numpy()
    tss = ordered["timestamp"].tolist()
    open_tss = ordered["account_open_ts"].tolist()
    amts = ordered["amount"].to_numpy(dtype=np.float64)
    devs = ordered["device_id"].astype(str).to_numpy()
    countries = ordered["ip_country"].astype(str).str.upper().to_numpy()
    locs = ordered["location"].astype(str).to_numpy()

    ten_min = pd.Timedelta(minutes=10)
    one_day = pd.Timedelta(hours=24)
    thirty_days = pd.Timedelta(days=30)
    six_hours_sec = 21600.0

    for i in range(n):
        acct = accts[i]
        ts = tss[i]
        amt = float(amts[i])
        dev = devs[i]
        ctry = countries[i]
        loc = locs[i]

        st = states.get(acct)
        if st is None:
            st = _AccountRollingState()
            states[acct] = st

        # Prune expired events strictly relative to current timestamp
        cutoff_30d = ts - thirty_days
        while st.history_30d and st.history_30d[0][0] < cutoff_30d:
            _, old_amt = st.history_30d.popleft()
            st.sum_30d -= old_amt

        cutoff_24h = ts - one_day
        while st.timestamps_24h and st.timestamps_24h[0] < cutoff_24h:
            st.timestamps_24h.popleft()

        # Compute pre-transaction features using ONLY prior events (j < i)
        n_30d = len(st.history_30d)
        prior_tx_cnt[i] = n_30d
        avg_amt_30d[i] = round(st.sum_30d / n_30d, 2) if n_30d > 0 else COLD_START_DEFAULT_AVG_AMOUNT

        cutoff_10m = ts - ten_min
        cnt_10m = 0
        for prev_ts in reversed(st.timestamps_24h):
            if prev_ts >= cutoff_10m:
                cnt_10m += 1
            else:
                break
        tx_count_10m[i] = cnt_10m
        tx_count_24h[i] = len(st.timestamps_24h)

        if st.last_ts is None:
            sec_since_last[i] = COLD_START_SECONDS_CAP
            is_new_dev[i] = 0
            is_geo_jump[i] = 0
        else:
            delta = max(0.0, (ts - st.last_ts).total_seconds())
            sec_since_last[i] = round(min(delta, COLD_START_SECONDS_CAP), 1)
            is_new_dev[i] = 0 if dev in st.seen_devices else 1
            if ctry != st.last_country or (loc != st.last_location and delta < six_hours_sec):
                is_geo_jump[i] = 1
            else:
                is_geo_jump[i] = 0

        age_d = max(0.0, (ts - open_tss[i]).total_seconds() / 86400.0)
        acct_age_days[i] = round(age_d, 2)

        # Update causal history AFTER computing row i's features
        st.history_30d.append((ts, amt))
        st.sum_30d += amt
        st.timestamps_24h.append(ts)
        st.seen_devices.add(dev)
        st.last_ts = ts
        st.last_country = ctry
        st.last_location = loc

    ordered["avg_amount_30d"] = avg_amt_30d
    ordered["tx_count_10m"] = tx_count_10m
    ordered["tx_count_24h"] = tx_count_24h
    ordered["seconds_since_last_tx"] = sec_since_last
    ordered["account_age_days"] = acct_age_days
    ordered["is_new_device"] = is_new_dev
    ordered["is_geo_jump"] = is_geo_jump
    ordered["prior_tx_count_30d"] = prior_tx_cnt
    return ordered


def generate_causal_v2_dataset(
    n_months: int = 8,
    base_events_per_month: int = 9500,
    n_accounts: int = 2400,
    fraud_incidents_per_month: int = 125,
    seed: int = 101,
    start_date: str = "2025-01-01 00:00:00",
    month_offset: int = 0,
) -> pd.DataFrame:
    """Generate a realistic causal 8-month transaction stream with 5 distinct fraud archetypes."""
    rng = np.random.default_rng(seed)
    base_start = pd.Timestamp(start_date)
    cities = ["BLR", "MUM", "DEL", "HYD", "CHN", "PUN", "KOL", "AMD"]

    # Persistent account profiles
    account_ids = [f"ACCT_V2_{seed}_{i:05d}" for i in range(n_accounts)]
    acct_base_amt = rng.lognormal(mean=7.15, sigma=0.72, size=n_accounts).clip(250.0, 40000.0)
    acct_home_city = rng.choice(cities, size=n_accounts)
    acct_primary_ch = rng.choice(CHANNEL_CATEGORIES, size=n_accounts, p=[0.52, 0.20, 0.12, 0.08, 0.08])
    acct_primary_dev = [f"DEV_P_{seed}_{i:05d}" for i in range(n_accounts)]
    # 15% of accounts onboard gradually during the 8-month window (genuine cold-start accounts)
    acct_open_ts: list[pd.Timestamp] = []
    for i in range(n_accounts):
        if rng.random() < 0.85:
            age_before = int(rng.integers(30, 1500))
            acct_open_ts.append(base_start - pd.Timedelta(days=age_before))
        else:
            onboard_sec = int(rng.integers(0, max(1, n_months - 1) * 30 * 86400))
            acct_open_ts.append(base_start + pd.Timedelta(seconds=onboard_sec))

    # Track whether an account upgraded its phone legitimately at some point
    acct_secondary_dev = [f"DEV_S_{seed}_{i:05d}" for i in range(n_accounts)]

    raw_rows: list[dict[str, Any]] = []
    tx_seq = 0

    def _next_tx_id() -> str:
        nonlocal tx_seq
        tx_seq += 1
        return f"TX2_{seed}_{tx_seq:07d}"

    for m_idx in range(n_months):
        month_val = m_idx + month_offset
        m_start = base_start + pd.Timedelta(days=m_idx * 30)
        # Subtle realistic macro growth across later months
        macro_mult = 1.0 + 0.025 * m_idx

        # 1. Legitimate baseline transactions (with natural bursts, splurges, travel, device upgrades)
        eligible = [i for i in range(n_accounts) if acct_open_ts[i] <= m_start + pd.Timedelta(days=29)]
        chosen_accts = rng.choice(eligible, size=base_events_per_month, replace=True)

        for a_idx in chosen_accts:
            open_t = acct_open_ts[a_idx]
            min_t = max(m_start, open_t + pd.Timedelta(minutes=5))
            max_t = m_start + pd.Timedelta(days=30) - pd.Timedelta(minutes=1)
            if min_t >= max_t:
                ts = max_t
            else:
                span_sec = int((max_t - min_t).total_seconds())
                ts = min_t + pd.Timedelta(seconds=int(rng.integers(0, span_sec)))
                # Daytime bias for normal human activity
                if rng.random() < 0.82:
                    ts = ts.replace(hour=int(rng.integers(8, 23)))

            base = acct_base_amt[a_idx] * macro_mult
            amt = float(np.round(base * rng.lognormal(-0.08, 0.55), 2))
            amt = float(np.clip(amt, 25.0, 220000.0))

            ch = acct_primary_ch[a_idx] if rng.random() < 0.78 else str(rng.choice(CHANNEL_CATEGORIES))
            mc = str(rng.choice(MERCHANT_CATEGORIES, p=[0.28, 0.12, 0.10, 0.16, 0.04, 0.06, 0.10, 0.14]))
            dev = acct_primary_dev[a_idx]
            ctry = "IN"
            loc = str(acct_home_city[a_idx])

            # Legitimate occasional unusual behaviors (creating genuine overlap)
            r_unusual = rng.random()
            if r_unusual < 0.015:
                # Legitimate splurge (electronics/jewelry/festival)
                amt = float(np.round(base * rng.uniform(2.5, 5.5), 2))
                mc = str(rng.choice(["electronics", "jewelry", "travel"]))
            elif r_unusual < 0.028:
                # Legitimate interstate or international travel
                ctry = str(rng.choice(["IN", "SG", "AE", "US"], p=[0.55, 0.15, 0.15, 0.15]))
                loc = str(rng.choice(cities))
                mc = str(rng.choice(["travel", "dining", "utilities"]))
            elif r_unusual < 0.040:
                # Legitimate new phone upgrade
                dev = acct_secondary_dev[a_idx]

            raw_rows.append(
                {
                    "transaction_id": _next_tx_id(),
                    "account_id": account_ids[a_idx],
                    "timestamp": ts,
                    "month": month_val,
                    "amount": amt,
                    "channel": ch,
                    "merchant_category": mc,
                    "device_id": dev,
                    "ip_country": ctry,
                    "location": loc,
                    "account_open_ts": open_t,
                    "is_fraud": 0,
                    "fraud_archetype": "legit",
                }
            )

            # 2.5% chance of a genuine legitimate quick follow-up burst (split bills / retries)
            if rng.random() < 0.025:
                burst_n = int(rng.integers(1, 4))
                cur_ts = ts
                for _ in range(burst_n):
                    cur_ts = cur_ts + pd.Timedelta(seconds=int(rng.integers(25, 240)))
                    if cur_ts <= max_t:
                        raw_rows.append(
                            {
                                "transaction_id": _next_tx_id(),
                                "account_id": account_ids[a_idx],
                                "timestamp": cur_ts,
                                "month": month_val,
                                "amount": float(np.round(np.clip(base * rng.lognormal(-0.2, 0.45), 30.0, 80000.0), 2)),
                                "channel": ch,
                                "merchant_category": str(rng.choice(["groceries", "dining", "utilities", "transfers"])),
                                "device_id": dev,
                                "ip_country": ctry,
                                "location": loc,
                                "account_open_ts": open_t,
                                "is_fraud": 0,
                                "fraud_archetype": "legit",
                            }
                        )

        # 2. Inject balanced occurrences of the 5 fraud archetypes as raw events
        per_arch = max(1, fraud_incidents_per_month // len(FRAUD_ARCHETYPES))
        mature_eligible = [i for i in eligible if acct_open_ts[i] <= m_start]
        if not mature_eligible:
            mature_eligible = eligible

        for arch in FRAUD_ARCHETYPES:
            victims = rng.choice(mature_eligible, size=per_arch, replace=True)
            for v_idx in victims:
                open_t = acct_open_ts[v_idx]
                base = acct_base_amt[v_idx] * macro_mult
                span_sec = 29 * 86400
                ts = m_start + pd.Timedelta(seconds=int(rng.integers(3600, span_sec)))

                if arch == "account_takeover":
                    # New device + location/IP shift + elevated transfer/electronics spend
                    ctry = str(rng.choice(["IN", "SG", "AE", "US", "GB"], p=[0.30, 0.20, 0.20, 0.15, 0.15]))
                    other_cities = [c for c in cities if c != acct_home_city[v_idx]]
                    raw_rows.append(
                        {
                            "transaction_id": _next_tx_id(),
                            "account_id": account_ids[v_idx],
                            "timestamp": ts,
                            "month": month_val,
                            "amount": float(np.round(base * rng.uniform(1.8, 5.2), 2)),
                            "channel": str(rng.choice(["NETBANKING", "CARD_ECOM", "UPI"])),
                            "merchant_category": str(rng.choice(["transfers", "electronics", "travel"])),
                            "device_id": f"DEV_ATO_{seed}_{rng.integers(10000, 99999)}",
                            "ip_country": ctry,
                            "location": str(rng.choice(other_cities)),
                            "account_open_ts": open_t,
                            "is_fraud": 1,
                            "fraud_archetype": arch,
                        }
                    )

                elif arch == "velocity_burst":
                    # 3-5 rapid moderate transactions on same account over ~3-8 minutes
                    k = int(rng.integers(3, 6))
                    cur_ts = ts
                    for step_k in range(k):
                        raw_rows.append(
                            {
                                "transaction_id": _next_tx_id(),
                                "account_id": account_ids[v_idx],
                                "timestamp": cur_ts,
                                "month": month_val,
                                "amount": float(np.round(base * rng.uniform(0.8, 2.3), 2)),
                                "channel": str(rng.choice(["UPI", "WALLET", "CARD_ECOM"])),
                                "merchant_category": str(rng.choice(["gaming", "transfers", "electronics", "utilities"])),
                                "device_id": acct_primary_dev[v_idx] if rng.random() < 0.65 else f"DEV_VB_{rng.integers(1000, 9999)}",
                                "ip_country": "IN",
                                "location": str(acct_home_city[v_idx]),
                                "account_open_ts": open_t,
                                "is_fraud": 1,
                                "fraud_archetype": arch,
                            }
                        )
                        cur_ts = cur_ts + pd.Timedelta(seconds=int(rng.integers(25, 160)))

                elif arch == "unfamiliar_device_stealth":
                    # Stealthy late-night transaction from an unrecognized domestic device, no burst
                    ts_night = ts.replace(hour=int(rng.choice([0, 1, 2, 3, 4])))
                    raw_rows.append(
                        {
                            "transaction_id": _next_tx_id(),
                            "account_id": account_ids[v_idx],
                            "timestamp": ts_night,
                            "month": month_val,
                            "amount": float(np.round(base * rng.uniform(1.3, 2.9), 2)),
                            "channel": str(rng.choice(["UPI", "CARD_ECOM", "NETBANKING"])),
                            "merchant_category": str(rng.choice(["gaming", "transfers", "utilities", "dining"])),
                            "device_id": f"DEV_ST_{seed}_{rng.integers(10000, 99999)}",
                            "ip_country": "IN",
                            "location": str(acct_home_city[v_idx]),
                            "account_open_ts": open_t,
                            "is_fraud": 1,
                            "fraud_archetype": arch,
                        }
                    )

                elif arch == "payment_sequence_escalation":
                    # Small probe followed shortly by escalated cashout
                    raw_rows.append(
                        {
                            "transaction_id": _next_tx_id(),
                            "account_id": account_ids[v_idx],
                            "timestamp": ts,
                            "month": month_val,
                            "amount": float(np.round(rng.uniform(50.0, 260.0), 2)),
                            "channel": "UPI",
                            "merchant_category": str(rng.choice(["utilities", "groceries"])),
                            "device_id": acct_primary_dev[v_idx],
                            "ip_country": "IN",
                            "location": str(acct_home_city[v_idx]),
                            "account_open_ts": open_t,
                            "is_fraud": 1,
                            "fraud_archetype": arch,
                        }
                    )
                    esc_ts = ts + pd.Timedelta(seconds=int(rng.integers(75, 420)))
                    raw_rows.append(
                        {
                            "transaction_id": _next_tx_id(),
                            "account_id": account_ids[v_idx],
                            "timestamp": esc_ts,
                            "month": month_val,
                            "amount": float(np.round(base * rng.uniform(2.0, 4.6), 2)),
                            "channel": str(rng.choice(["UPI", "NETBANKING"])),
                            "merchant_category": str(rng.choice(["transfers", "gaming", "electronics"])),
                            "device_id": acct_primary_dev[v_idx],
                            "ip_country": "IN",
                            "location": str(acct_home_city[v_idx]),
                            "account_open_ts": open_t,
                            "is_fraud": 1,
                            "fraud_archetype": arch,
                        }
                    )

                elif arch == "abnormal_spending_pattern":
                    # Same known device & domestic location, daytime, sharp category/amount deviation
                    ts_day = ts.replace(hour=int(rng.integers(10, 22)))
                    raw_rows.append(
                        {
                            "transaction_id": _next_tx_id(),
                            "account_id": account_ids[v_idx],
                            "timestamp": ts_day,
                            "month": month_val,
                            "amount": float(np.round(base * rng.uniform(2.4, 5.6), 2)),
                            "channel": str(rng.choice(["CARD_ECOM", "CARD_POS", "NETBANKING"])),
                            "merchant_category": str(rng.choice(["jewelry", "electronics", "gaming"])),
                            "device_id": acct_primary_dev[v_idx],
                            "ip_country": "IN",
                            "location": str(acct_home_city[v_idx]),
                            "account_open_ts": open_t,
                            "is_fraud": 1,
                            "fraud_archetype": arch,
                        }
                    )

    raw_df = pd.DataFrame(raw_rows)
    causal_df = compute_causal_behavioral_features(raw_df)
    return causal_df
