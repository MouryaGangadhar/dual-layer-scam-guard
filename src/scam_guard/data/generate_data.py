"""Realistic 50,000-row chronological Indian digital-payment dataset generator."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scam_guard.config import get_settings, load_model_config
from scam_guard.data.adapters import CHANNEL_CATEGORIES, MERCHANT_CATEGORIES
from scam_guard.data.validate import validate_transactions


def generate_chronological_transactions(
    n_rows: int = 50_000,
    target_fraud_rate: float = 0.012,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate realistic 8-month chronological transactions (Months 0-7) with realistic overlap.

    - Months 0-4: Training window
    - Month 5: Validation & drift reference baseline
    - Months 6-7: Holdout test window (with subtle organic basket-size & channel drift)
    """
    rng = np.random.default_rng(random_state)

    n_accounts = max(2500, n_rows // 15)
    account_ids = np.array([f"ACCT_{i:05d}" for i in range(n_accounts)])
    acct_base_amount = rng.lognormal(mean=7.2, sigma=0.80, size=n_accounts).clip(200.0, 50000.0)
    acct_age_start = rng.integers(2, 1800, size=n_accounts)
    acct_primary_channel = rng.choice(
        CHANNEL_CATEGORIES,
        size=n_accounts,
        p=[0.52, 0.20, 0.12, 0.08, 0.08],
    )

    rows_per_month = np.full(8, n_rows // 8, dtype=int)
    rows_per_month[-1] += n_rows - int(rows_per_month.sum())

    base_start = pd.Timestamp("2025-01-01 00:00:00")
    frames: list[pd.DataFrame] = []
    tx_counter = 0

    for month in range(8):
        m_n = int(rows_per_month[month])
        acct_idx = rng.integers(0, n_accounts, size=m_n)

        # Subtle organic drift in holdout Months 6-7 (basket size + ecom/wallet shift)
        drift_mult = 1.0 if month < 6 else (1.18 if month == 6 else 1.24)

        month_start = base_start + pd.Timedelta(days=month * 30)
        sec_offsets = np.sort(rng.integers(0, 30 * 86400, size=m_n))
        timestamps = month_start + pd.to_timedelta(sec_offsets, unit="s")

        avg_amt_30d = np.round(
            acct_base_amount[acct_idx] * drift_mult * rng.normal(1.0, 0.08, m_n), 2
        ).clip(100.0)
        amount = np.round(
            avg_amt_30d * rng.lognormal(mean=-0.08, sigma=0.58, size=m_n), 2
        ).clip(20.0, 280000.0)

        use_primary = rng.random(m_n) < 0.78
        random_channels = rng.choice(
            CHANNEL_CATEGORIES,
            size=m_n,
            p=[0.50, 0.22, 0.11, 0.08, 0.09] if month < 6 else [0.44, 0.27, 0.09, 0.07, 0.13],
        )
        channel = np.where(use_primary, acct_primary_channel[acct_idx], random_channels)
        merchant_category = rng.choice(
            MERCHANT_CATEGORIES,
            size=m_n,
            p=[0.27, 0.12, 0.10, 0.16, 0.04, 0.07, 0.10, 0.14],
        )

        tx_count_10m = rng.poisson(lam=0.35, size=m_n).clip(0, 7)
        tx_count_24h = (tx_count_10m + rng.poisson(lam=2.6, size=m_n)).clip(1, 30)
        seconds_since_last_tx = np.round(rng.exponential(scale=12000.0, size=m_n), 1).clip(
            12.0, 604800.0
        )
        account_age_days = (acct_age_start[acct_idx] + month * 30).astype(float)

        is_new_device = (rng.random(m_n) < 0.035).astype(int)
        is_geo_jump = (rng.random(m_n) < 0.025).astype(int)
        ip_country = np.where(
            rng.random(m_n) < 0.020,
            rng.choice(["SG", "AE", "US", "GB"], size=m_n),
            "IN",
        )
        device_id = np.array(
            [
                f"DEV_{idx % 4000:04d}" if nd == 0 else f"DEV_NEW_{rng.integers(10000, 99999)}"
                for idx, nd in zip(acct_idx, is_new_device)
            ]
        )

        # Realistic benign anomalies (~2.2%): festival shopping, travel abroad, new phone, flash sales
        benign_anomaly_mask = rng.random(m_n) < 0.022
        n_ba = int(benign_anomaly_mask.sum())
        if n_ba > 0:
            amount[benign_anomaly_mask] = np.round(
                avg_amt_30d[benign_anomaly_mask] * rng.uniform(2.2, 6.8, size=n_ba), 2
            )
            merchant_category[benign_anomaly_mask] = rng.choice(
                ["jewelry", "electronics", "travel", "transfers", "gaming"], size=n_ba
            )
            is_geo_jump[benign_anomaly_mask] = (rng.random(n_ba) < 0.55).astype(int)
            is_new_device[benign_anomaly_mask] = (rng.random(n_ba) < 0.45).astype(int)
            tx_count_10m[benign_anomaly_mask] = rng.integers(1, 7, size=n_ba)
            seconds_since_last_tx[benign_anomaly_mask] = np.round(
                rng.uniform(15.0, 600.0, size=n_ba), 1
            )

        # Inject fraud cases with realistic feature overlap + non-linear patterns
        is_fraud = np.zeros(m_n, dtype=int)
        n_fraud = max(1, int(round(m_n * target_fraud_rate)))
        fraud_indices = rng.choice(m_n, size=n_fraud, replace=False)
        is_fraud[fraud_indices] = 1

        archetypes = rng.choice([0, 1, 2, 3], size=n_fraud, p=[0.32, 0.28, 0.20, 0.20])
        for pos, arch in zip(fraud_indices, archetypes):
            if arch == 0:
                # Archetype A: High-velocity burst + moderate-to-high spike over avg_amount_30d
                tx_count_10m[pos] = int(rng.integers(3, 10))
                tx_count_24h[pos] = int(tx_count_10m[pos] + rng.integers(2, 12))
                seconds_since_last_tx[pos] = float(np.round(rng.uniform(8.0, 220.0), 1))
                amount[pos] = float(np.round(avg_amt_30d[pos] * rng.uniform(2.0, 7.5), 2))
                merchant_category[pos] = str(rng.choice(["transfers", "electronics", "gaming"]))
            elif arch == 1:
                # Archetype B: Account takeover (new device + geo jump + foreign/domestic IP + short gap)
                is_new_device[pos] = 1
                is_geo_jump[pos] = int(rng.random() < 0.85)
                ip_country[pos] = str(rng.choice(["NG", "RU", "US", "GB", "SG", "IN"], p=[0.18, 0.18, 0.18, 0.14, 0.14, 0.18]))
                seconds_since_last_tx[pos] = float(np.round(rng.uniform(15.0, 420.0), 1))
                tx_count_10m[pos] = int(rng.integers(1, 6))
                tx_count_24h[pos] = int(tx_count_10m[pos] + rng.integers(1, 8))
                amount[pos] = float(np.round(avg_amt_30d[pos] * rng.uniform(1.8, 6.5), 2))
                channel[pos] = str(rng.choice(["NETBANKING", "CARD_ECOM", "UPI"]))
                device_id[pos] = f"DEV_FRAUD_{rng.integers(10000, 99999)}"
            elif arch == 2:
                # Archetype C: Young/mule account high-value transfers/electronics at late hours
                account_age_days[pos] = float(rng.integers(2, 60))
                avg_amt_30d[pos] = float(np.round(rng.uniform(800.0, 4200.0), 2))
                amount[pos] = float(np.round(avg_amt_30d[pos] * rng.uniform(2.8, 10.5), 2))
                merchant_category[pos] = str(rng.choice(["transfers", "electronics", "jewelry"]))
                tx_count_10m[pos] = int(rng.integers(1, 5))
                tx_count_24h[pos] = int(tx_count_10m[pos] + rng.integers(1, 8))
                late_hour = int(rng.choice([0, 1, 2, 3, 4, 23]))
                timestamps_val = timestamps[pos].replace(hour=late_hour)
                timestamps.values[pos] = timestamps_val.to_datetime64()
                is_new_device[pos] = int(rng.random() < 0.65)
            else:
                # Archetype D: Stealthy social-engineering/UPI scam overlapping with legitimate traffic
                amount[pos] = float(np.round(avg_amt_30d[pos] * rng.uniform(1.4, 3.2), 2))
                tx_count_10m[pos] = int(rng.integers(1, 4))
                tx_count_24h[pos] = int(tx_count_10m[pos] + rng.integers(1, 5))
                seconds_since_last_tx[pos] = float(np.round(rng.uniform(45.0, 900.0), 1))
                channel[pos] = str(rng.choice(["UPI", "WALLET"]))
                merchant_category[pos] = str(rng.choice(["transfers", "gaming", "utilities"]))
                is_new_device[pos] = int(rng.random() < 0.35)

        tx_ids = [f"TX_{tx_counter + i:07d}" for i in range(m_n)]
        tx_counter += m_n

        month_df = pd.DataFrame(
            {
                "transaction_id": tx_ids,
                "account_id": account_ids[acct_idx],
                "timestamp": timestamps,
                "month": np.full(m_n, month, dtype=int),
                "amount": amount,
                "channel": channel,
                "merchant_category": merchant_category,
                "device_id": device_id,
                "ip_country": ip_country,
                "avg_amount_30d": avg_amt_30d,
                "tx_count_10m": tx_count_10m,
                "tx_count_24h": tx_count_24h,
                "seconds_since_last_tx": seconds_since_last_tx,
                "account_age_days": account_age_days,
                "is_new_device": is_new_device,
                "is_geo_jump": is_geo_jump,
                "is_fraud": is_fraud,
            }
        )
        frames.append(month_df)

    full_df = pd.concat(frames, ignore_index=True)
    full_df = full_df.sort_values(["month", "timestamp", "transaction_id"]).reset_index(drop=True)
    return full_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate chronological synthetic transaction dataset.")
    parser.add_argument("--rows", type=int, default=None, help="Total number of transactions to generate.")
    parser.add_argument("--output", type=str, default=None, help="Output parquet path.")
    args = parser.parse_args()

    settings = get_settings()
    model_cfg = load_model_config()

    n_rows = args.rows or int(model_cfg["data"]["n_rows"])
    fraud_rate = float(model_cfg["data"]["target_fraud_rate"])
    seed = int(model_cfg["project"]["random_state"])
    out_path = Path(args.output) if args.output else settings.resolve_path(model_cfg["data"]["raw_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_chronological_transactions(
        n_rows=n_rows,
        target_fraud_rate=fraud_rate,
        random_state=seed,
    )
    report = validate_transactions(df)
    if not report.passed:
        raise RuntimeError(f"Generated dataset failed validation: {report.errors}")

    df.to_parquet(out_path, index=False)
    print(f"Saved dataset to: {out_path}")
    print(f"Shape: {df.shape} | Fraud count: {report.fraud_count} ({report.fraud_rate:.4%})")
    print("Monthly breakdown:")
    for item in report.monthly_summary:
        print(
            f"  Month {item['month']}: rows={item['count']}, "
            f"fraud={item['fraud_count']} ({item['fraud_rate']:.3%}), "
            f"mean_amount=INR {item['mean_amount']:.2f}"
        )


if __name__ == "__main__":
    main()
