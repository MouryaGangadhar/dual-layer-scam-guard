"""Independent Legitimate Anomaly Challenge Dataset Generator (Phase 7C — Task 5).

Generates 10 genuine unusual customer scenarios plus an ordinary legitimate control group
independently of any model predictions, using causal rolling behavioral computation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from scam_guard.data.adapters import CHANNEL_CATEGORIES, MERCHANT_CATEGORIES
from scam_guard.data.generate_v2 import compute_causal_behavioral_features

CHALLENGE_SCENARIOS: tuple[str, ...] = (
    "ordinary_control",
    "expensive_electronics",
    "wedding_spending",
    "festival_shopping",
    "international_or_interstate_travel",
    "new_mobile_device",
    "unusual_transaction_time",
    "short_period_burst",
    "large_legitimate_transfer",
    "cold_start_new_customer",
    "gradual_habit_shift",
)


def generate_legitimate_challenge_dataset(
    events_per_scenario: int = 350,
    control_events: int = 1500,
    seed: int = 101,
) -> pd.DataFrame:
    """Generate genuine unusual legitimate behavior preceded by realistic account histories."""
    rng = np.random.default_rng(seed + 5000)
    cities = ["BLR", "MUM", "DEL", "HYD", "CHN", "PUN"]
    hist_start = pd.Timestamp("2025-07-01 00:00:00")
    challenge_start = pd.Timestamp("2025-08-05 00:00:00")

    rows: list[dict[str, Any]] = []
    tx_seq = 0
    acct_seq = 0

    def _next_tx() -> str:
        nonlocal tx_seq
        tx_seq += 1
        return f"TX_CHG_{seed}_{tx_seq:07d}"

    def _add_prior_history(
        acct_id: str,
        open_ts: pd.Timestamp,
        base_amt: float,
        primary_ch: str,
        primary_dev: str,
        home_city: str,
        n_hist: int,
        end_ts: pd.Timestamp,
        amt_mult: float = 1.0,
    ) -> None:
        for _ in range(n_hist):
            offset_sec = int(rng.integers(3600, 34 * 86400))
            ts = end_ts - pd.Timedelta(seconds=offset_sec)
            if ts <= open_ts:
                ts = open_ts + pd.Timedelta(minutes=10)
            rows.append(
                {
                    "transaction_id": _next_tx(),
                    "account_id": acct_id,
                    "timestamp": ts,
                    "month": 6,
                    "amount": float(np.round(np.clip(base_amt * amt_mult * rng.lognormal(-0.08, 0.45), 40.0, 120000.0), 2)),
                    "channel": primary_ch if rng.random() < 0.8 else str(rng.choice(CHANNEL_CATEGORIES)),
                    "merchant_category": str(rng.choice(["groceries", "utilities", "dining", "travel"])),
                    "device_id": primary_dev,
                    "ip_country": "IN",
                    "location": home_city,
                    "account_open_ts": open_ts,
                    "is_fraud": 0,
                    "fraud_archetype": "legit",
                    "scenario": "_warmup_history",
                }
            )

    for scen in CHALLENGE_SCENARIOS:
        n_target = control_events if scen == "ordinary_control" else events_per_scenario
        i = 0
        while i < n_target:
            acct_seq += 1
            acct_id = f"ACCT_CHG_{seed}_{acct_seq:05d}"
            base_amt = float(np.clip(rng.lognormal(7.15, 0.65), 300.0, 25000.0))
            primary_ch = str(rng.choice(CHANNEL_CATEGORIES, p=[0.52, 0.20, 0.12, 0.08, 0.08]))
            primary_dev = f"DEV_CHG_{seed}_{acct_seq:05d}"
            home_city = str(rng.choice(cities))
            eval_ts = challenge_start + pd.Timedelta(seconds=int(rng.integers(0, 25 * 86400)))
            open_ts = hist_start - pd.Timedelta(days=int(rng.integers(90, 1200)))

            if scen == "cold_start_new_customer":
                open_ts = eval_ts - pd.Timedelta(hours=int(rng.integers(1, 72)))
                n_hist = int(rng.choice([0, 1], p=[0.7, 0.3]))
                if n_hist == 1:
                    _add_prior_history(acct_id, open_ts, base_amt, primary_ch, primary_dev, home_city, 1, eval_ts)
                rows.append(
                    {
                        "transaction_id": _next_tx(),
                        "account_id": acct_id,
                        "timestamp": eval_ts,
                        "month": 7,
                        "amount": float(np.round(rng.uniform(400.0, 8500.0), 2)),
                        "channel": primary_ch,
                        "merchant_category": str(rng.choice(MERCHANT_CATEGORIES)),
                        "device_id": primary_dev,
                        "ip_country": "IN",
                        "location": home_city,
                        "account_open_ts": open_ts,
                        "is_fraud": 0,
                        "fraud_archetype": "legit",
                        "scenario": scen,
                    }
                )
                i += 1
                continue

            # Warm up 10-20 prior transactions so rolling baseline is realistic
            n_hist = int(rng.integers(10, 21))
            if scen == "gradual_habit_shift":
                # Earlier history at 1x, last 5 prior transactions stepped up 2.4x before eval_ts
                _add_prior_history(acct_id, open_ts, base_amt, primary_ch, primary_dev, home_city, 10, eval_ts - pd.Timedelta(days=10), amt_mult=1.0)
                _add_prior_history(acct_id, open_ts, base_amt, primary_ch, primary_dev, home_city, 5, eval_ts - pd.Timedelta(hours=2), amt_mult=2.4)
                shift_amt = float(np.round(base_amt * rng.uniform(2.0, 3.2), 2))
                rows.append(
                    {
                        "transaction_id": _next_tx(),
                        "account_id": acct_id,
                        "timestamp": eval_ts.replace(hour=int(rng.integers(10, 21))),
                        "month": 7,
                        "amount": shift_amt,
                        "channel": primary_ch,
                        "merchant_category": str(rng.choice(["groceries", "dining", "electronics", "travel"])),
                        "device_id": primary_dev,
                        "ip_country": "IN",
                        "location": home_city,
                        "account_open_ts": open_ts,
                        "is_fraud": 0,
                        "fraud_archetype": "legit",
                        "scenario": scen,
                    }
                )
                i += 1
                continue

            _add_prior_history(acct_id, open_ts, base_amt, primary_ch, primary_dev, home_city, n_hist, eval_ts - pd.Timedelta(hours=12))

            if scen == "ordinary_control":
                rows.append(
                    {
                        "transaction_id": _next_tx(),
                        "account_id": acct_id,
                        "timestamp": eval_ts.replace(hour=int(rng.integers(9, 22))),
                        "month": 7,
                        "amount": float(np.round(np.clip(base_amt * rng.lognormal(-0.08, 0.5), 40.0, 120000.0), 2)),
                        "channel": primary_ch,
                        "merchant_category": str(rng.choice(["groceries", "utilities", "dining", "travel"])),
                        "device_id": primary_dev,
                        "ip_country": "IN",
                        "location": home_city,
                        "account_open_ts": open_ts,
                        "is_fraud": 0,
                        "fraud_archetype": "legit",
                        "scenario": scen,
                    }
                )
                i += 1

            elif scen == "expensive_electronics":
                rows.append(
                    {
                        "transaction_id": _next_tx(),
                        "account_id": acct_id,
                        "timestamp": eval_ts.replace(hour=int(rng.integers(10, 21))),
                        "month": 7,
                        "amount": float(np.round(base_amt * rng.uniform(3.5, 7.5), 2)),
                        "channel": str(rng.choice(["CARD_ECOM", "CARD_POS", "NETBANKING"])),
                        "merchant_category": "electronics",
                        "device_id": primary_dev,
                        "ip_country": "IN",
                        "location": home_city,
                        "account_open_ts": open_ts,
                        "is_fraud": 0,
                        "fraud_archetype": "legit",
                        "scenario": scen,
                    }
                )
                i += 1

            elif scen in {"wedding_spending", "festival_shopping"}:
                k = min(3, n_target - i)
                cur_ts = eval_ts.replace(hour=int(rng.integers(11, 21)))
                cats = ["jewelry", "travel", "dining"] if scen == "wedding_spending" else ["jewelry", "electronics", "groceries", "dining"]
                mult_hi = 6.5 if scen == "wedding_spending" else 4.5
                for _ in range(k):
                    rows.append(
                        {
                            "transaction_id": _next_tx(),
                            "account_id": acct_id,
                            "timestamp": cur_ts,
                            "month": 7,
                            "amount": float(np.round(base_amt * rng.uniform(2.2, mult_hi), 2)),
                            "channel": str(rng.choice(["CARD_POS", "CARD_ECOM", "UPI"])),
                            "merchant_category": str(rng.choice(cats)),
                            "device_id": primary_dev,
                            "ip_country": "IN",
                            "location": home_city,
                            "account_open_ts": open_ts,
                            "is_fraud": 0,
                            "fraud_archetype": "legit",
                            "scenario": scen,
                        }
                    )
                    cur_ts = cur_ts + pd.Timedelta(minutes=int(rng.integers(20, 180)))
                    i += 1

            elif scen == "international_or_interstate_travel":
                other_cities = [c for c in cities if c != home_city]
                is_intl = rng.random() < 0.50
                ctry = str(rng.choice(["SG", "AE", "US", "GB"])) if is_intl else "IN"
                loc = "INTL" if is_intl else str(rng.choice(other_cities))
                # Recent transaction in home_city 2h ago, now transacting from travel destination
                rows.append(
                    {
                        "transaction_id": _next_tx(),
                        "account_id": acct_id,
                        "timestamp": eval_ts - pd.Timedelta(hours=2),
                        "month": 7,
                        "amount": float(np.round(base_amt * rng.uniform(0.7, 1.4), 2)),
                        "channel": primary_ch,
                        "merchant_category": "travel",
                        "device_id": primary_dev,
                        "ip_country": "IN",
                        "location": home_city,
                        "account_open_ts": open_ts,
                        "is_fraud": 0,
                        "fraud_archetype": "legit",
                        "scenario": "_warmup_history",
                    }
                )
                rows.append(
                    {
                        "transaction_id": _next_tx(),
                        "account_id": acct_id,
                        "timestamp": eval_ts,
                        "month": 7,
                        "amount": float(np.round(base_amt * rng.uniform(1.5, 4.2), 2)),
                        "channel": str(rng.choice(["CARD_POS", "CARD_ECOM"])),
                        "merchant_category": str(rng.choice(["travel", "dining"])),
                        "device_id": primary_dev,
                        "ip_country": ctry,
                        "location": loc,
                        "account_open_ts": open_ts,
                        "is_fraud": 0,
                        "fraud_archetype": "legit",
                        "scenario": scen,
                    }
                )
                i += 1

            elif scen == "new_mobile_device":
                rows.append(
                    {
                        "transaction_id": _next_tx(),
                        "account_id": acct_id,
                        "timestamp": eval_ts.replace(hour=int(rng.integers(10, 21))),
                        "month": 7,
                        "amount": float(np.round(base_amt * rng.uniform(0.8, 2.2), 2)),
                        "channel": "UPI",
                        "merchant_category": str(rng.choice(["groceries", "utilities", "dining", "electronics"])),
                        "device_id": f"DEV_NEWPHONE_{acct_seq:05d}",
                        "ip_country": "IN",
                        "location": home_city,
                        "account_open_ts": open_ts,
                        "is_fraud": 0,
                        "fraud_archetype": "legit",
                        "scenario": scen,
                    }
                )
                i += 1

            elif scen == "unusual_transaction_time":
                rows.append(
                    {
                        "transaction_id": _next_tx(),
                        "account_id": acct_id,
                        "timestamp": eval_ts.replace(hour=int(rng.choice([1, 2, 3, 4]))),
                        "month": 7,
                        "amount": float(np.round(base_amt * rng.uniform(0.8, 2.5), 2)),
                        "channel": primary_ch,
                        "merchant_category": str(rng.choice(["travel", "utilities", "dining", "groceries"])),
                        "device_id": primary_dev,
                        "ip_country": "IN",
                        "location": home_city,
                        "account_open_ts": open_ts,
                        "is_fraud": 0,
                        "fraud_archetype": "legit",
                        "scenario": scen,
                    }
                )
                i += 1

            elif scen == "short_period_burst":
                burst_k = min(4, n_target - i)
                cur_ts = eval_ts.replace(hour=int(rng.integers(11, 21)))
                for _ in range(burst_k):
                    rows.append(
                        {
                            "transaction_id": _next_tx(),
                            "account_id": acct_id,
                            "timestamp": cur_ts,
                            "month": 7,
                            "amount": float(np.round(base_amt * rng.uniform(0.4, 1.3), 2)),
                            "channel": "UPI",
                            "merchant_category": str(rng.choice(["groceries", "dining", "utilities"])),
                            "device_id": primary_dev,
                            "ip_country": "IN",
                            "location": home_city,
                            "account_open_ts": open_ts,
                            "is_fraud": 0,
                            "fraud_archetype": "legit",
                            "scenario": scen,
                        }
                    )
                    cur_ts = cur_ts + pd.Timedelta(seconds=int(rng.integers(35, 140)))
                    i += 1

            elif scen == "large_legitimate_transfer":
                rows.append(
                    {
                        "transaction_id": _next_tx(),
                        "account_id": acct_id,
                        "timestamp": eval_ts.replace(hour=int(rng.integers(10, 18))),
                        "month": 7,
                        "amount": float(np.round(base_amt * rng.uniform(4.0, 9.0), 2)),
                        "channel": "NETBANKING",
                        "merchant_category": "transfers",
                        "device_id": primary_dev,
                        "ip_country": "IN",
                        "location": home_city,
                        "account_open_ts": open_ts,
                        "is_fraud": 0,
                        "fraud_archetype": "legit",
                        "scenario": scen,
                    }
                )
                i += 1

    raw_df = pd.DataFrame(rows)
    causal_df = compute_causal_behavioral_features(raw_df)
    # Return ONLY the tagged evaluation rows (keep _warmup_history excluded from challenge evaluation)
    eval_df = causal_df[causal_df["scenario"] != "_warmup_history"].reset_index(drop=True)
    return eval_df
