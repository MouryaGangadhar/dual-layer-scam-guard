"""Traffic simulator generators for normal, zero_day evasion, and macro distribution shift waves."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scam_guard.config import get_settings, load_model_config
from scam_guard.data.adapters import CHANNEL_CATEGORIES, MERCHANT_CATEGORIES


def _make_tx_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12].upper()}"


def generate_simulation_batch(
    mode: str,
    count: int = 60,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Generate realistic transaction payloads for 'normal', 'zero_day', or 'drift' scenarios.

    - normal: Samples real holdout Months 6-7 rows (with fresh transaction_ids & timestamps).
    - zero_day: Generates subtle novel evasion combinations designed to slip past Layer 1
      (established account, moderate amount, low 10m burst) while tripping Layer 2
      (unusual combination of odd hours, high 24h spread, foreign IP / new device, rare category).
    - drift: Simulates a sudden macro festival shopping surge (3.5x amount, 3x tx_count_24h,
      heavy shift to CARD_ECOM & WALLET) triggering covariate drift alerts.
    """
    mode = mode.lower().strip()
    if mode not in {"normal", "zero_day", "drift"}:
        raise ValueError(f"Unsupported simulation mode '{mode}'. Choose normal, zero_day, or drift.")

    rng = np.random.default_rng(seed)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    settings = get_settings()
    model_cfg = load_model_config()
    test_path: Path = settings.resolve_path(model_cfg["data"]["processed_dir"]) / "test.parquet"

    if mode == "normal":
        if test_path.exists():
            test_df = pd.read_parquet(test_path)
            sample = test_df.sample(n=min(count, len(test_df)), replace=count > len(test_df), random_state=seed)
            records: list[dict[str, Any]] = []
            for idx, row in enumerate(sample.itertuples(index=False)):
                records.append(
                    {
                        "transaction_id": _make_tx_id("SIM_NORM"),
                        "account_id": str(row.account_id),
                        "timestamp": (now - timedelta(seconds=(count - idx) * 2)).isoformat(),
                        "amount": float(row.amount),
                        "channel": str(row.channel),
                        "merchant_category": str(row.merchant_category),
                        "device_id": str(row.device_id),
                        "ip_country": str(row.ip_country),
                        "avg_amount_30d": float(row.avg_amount_30d),
                        "tx_count_10m": int(row.tx_count_10m),
                        "tx_count_24h": int(row.tx_count_24h),
                        "seconds_since_last_tx": float(row.seconds_since_last_tx),
                        "account_age_days": float(row.account_age_days),
                        "is_new_device": int(row.is_new_device),
                        "is_geo_jump": int(row.is_geo_jump),
                        "traffic_mode": "sim_normal",
                    }
                )
            return records

        # Fallback if test.parquet is absent
        records = []
        for idx in range(count):
            avg_amt = float(np.round(rng.lognormal(7.2, 0.5), 2))
            amt = float(np.round(avg_amt * rng.lognormal(-0.05, 0.35), 2))
            records.append(
                {
                    "transaction_id": _make_tx_id("SIM_NORM"),
                    "account_id": f"SIM_ACCT_{rng.integers(100, 999)}",
                    "timestamp": (now - timedelta(seconds=(count - idx) * 2)).isoformat(),
                    "amount": max(50.0, amt),
                    "channel": str(rng.choice(CHANNEL_CATEGORIES, p=[0.50, 0.22, 0.11, 0.08, 0.09])),
                    "merchant_category": str(rng.choice(MERCHANT_CATEGORIES)),
                    "device_id": f"DEV_{rng.integers(100, 999)}",
                    "ip_country": "IN",
                    "avg_amount_30d": avg_amt,
                    "tx_count_10m": int(rng.poisson(0.3)),
                    "tx_count_24h": int(max(1, rng.poisson(2.5))),
                    "seconds_since_last_tx": float(np.round(rng.uniform(1800.0, 40000.0), 1)),
                    "account_age_days": float(rng.integers(120, 1500)),
                    "is_new_device": 0,
                    "is_geo_jump": 0,
                    "traffic_mode": "sim_normal",
                }
            )
        return records

    if mode == "zero_day":
        # Tuned evasion: established accounts, zero 10m burst, normal-looking ratio (~1.6-2.4x),
        # but unusual out-of-distribution combinations (odd hour + high 24h count + rare channel/merchant + foreign IP/geo jump)
        # so Layer 1 stays below xgb_threshold while Layer 2 flags anomaly -> STEP_UP_AUTH + layer_disagreement!
        records = []
        for idx in range(count):
            avg_amt = float(np.round(rng.uniform(2200.0, 6500.0), 2))
            amt = float(np.round(avg_amt * rng.uniform(1.5, 2.3), 2))
            odd_hour = int(rng.choice([2, 3, 4]))
            ts = now.replace(hour=odd_hour, minute=int(rng.integers(0, 59)), second=int(rng.integers(0, 59)))
            records.append(
                {
                    "transaction_id": _make_tx_id("SIM_ZD"),
                    "account_id": f"SIM_ZD_ACCT_{rng.integers(1000, 9999)}",
                    "timestamp": ts.isoformat(),
                    "amount": amt,
                    "channel": str(rng.choice(["CARD_POS", "WALLET", "NETBANKING"])),
                    "merchant_category": str(rng.choice(["jewelry", "gaming", "travel"])),
                    "device_id": f"DEV_ZD_{rng.integers(1000, 9999)}",
                    "ip_country": str(rng.choice(["SG", "AE", "GB"])),
                    "avg_amount_30d": avg_amt,
                    "tx_count_10m": 0,
                    "tx_count_24h": int(rng.integers(12, 22)),
                    "seconds_since_last_tx": float(np.round(rng.uniform(1800.0, 7200.0), 1)),
                    "account_age_days": float(rng.integers(450, 1600)),
                    "is_new_device": 0,
                    "is_geo_jump": 1,
                    "traffic_mode": "sim_zero_day",
                }
            )
        return records

    # mode == "drift": Diwali / Mega-sale distribution shift
    records = []
    for idx in range(count):
        base_avg = float(np.round(rng.uniform(3500.0, 9500.0), 2))
        amt = float(np.round(base_avg * rng.uniform(1.1, 2.1) * 2.4, 2))
        records.append(
            {
                "transaction_id": _make_tx_id("SIM_DRIFT"),
                "account_id": f"SIM_DR_ACCT_{rng.integers(1000, 9999)}",
                "timestamp": (now - timedelta(seconds=(count - idx) * 2)).isoformat(),
                "amount": amt,
                "channel": str(rng.choice(["CARD_ECOM", "WALLET", "UPI"], p=[0.50, 0.38, 0.12])),
                "merchant_category": str(rng.choice(["electronics", "jewelry", "travel"], p=[0.45, 0.35, 0.20])),
                "device_id": f"DEV_DR_{rng.integers(100, 999)}",
                "ip_country": "IN",
                "avg_amount_30d": float(np.round(base_avg * 2.2, 2)),
                "tx_count_10m": int(rng.integers(0, 2)),
                "tx_count_24h": int(rng.integers(7, 16)),
                "seconds_since_last_tx": float(np.round(rng.uniform(1200.0, 9000.0), 1)),
                "account_age_days": float(rng.integers(180, 1400)),
                "is_new_device": 0,
                "is_geo_jump": 0,
                "traffic_mode": "sim_drift",
            }
        )
    return records
