"""Context-aware pre-transaction risk indicator extraction across supported schemas."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def extract_context_indicators(
    df: pd.DataFrame,
    domain: str = "upi",
) -> pd.DataFrame:
    """Compute pre-transaction contextual risk & history reliability indicators.

    Strictly avoids evaluation labels, archetype identifiers, or unavailable domain fields.
    """
    n = len(df)
    dom = domain.lower().strip()

    if dom == "upi":
        if "prior_tx_count_30d" in df.columns:
            prior_cnt = df["prior_tx_count_30d"].to_numpy(dtype=float)
            is_cold = ((prior_cnt <= 1) | (df["account_age_days"].to_numpy(dtype=float) < 7.0)).astype(float)
        else:
            is_cold = (
                (df["seconds_since_last_tx"].to_numpy(dtype=float) >= 600000.0)
                & (df["account_age_days"].to_numpy(dtype=float) < 7.0)
            ).astype(float)

        age_days = np.maximum(df["account_age_days"].to_numpy(dtype=float), 0.0)
        hist_rel = np.where(
            is_cold > 0.5,
            0.25,
            np.minimum(1.0, np.log1p(age_days) / math.log1p(180.0)),
        )

        tx_10m = df["tx_count_10m"].to_numpy(dtype=float)
        tx_24h = df["tx_count_24h"].to_numpy(dtype=float)
        sec_last = df["seconds_since_last_tx"].to_numpy(dtype=float)
        amt = df["amount"].to_numpy(dtype=float)
        avg_amt = df["avg_amount_30d"].to_numpy(dtype=float)
        ratio = amt / (avg_amt + 1.0)

        ts = pd.to_datetime(df["timestamp"], utc=False)
        hours = ts.dt.hour.to_numpy(dtype=int)

        ind_velocity = ((tx_10m >= 2.0) | ((tx_24h >= 8.0) & (sec_last < 300.0))).astype(float)
        ind_ratio_spike = (ratio >= 2.5).astype(float)
        ind_device = (df["is_new_device"].to_numpy(dtype=float) > 0.5).astype(float)
        ind_geo = (
            (df["is_geo_jump"].to_numpy(dtype=float) > 0.5)
            | (df["ip_country"].astype(str).str.upper() != "IN").to_numpy()
        ).astype(float)
        ind_odd_hour = np.isin(hours, [0, 1, 2, 3, 4]).astype(float)
        multi_cnt = ind_velocity + ind_ratio_spike + ind_device + ind_geo + ind_odd_hour

        return pd.DataFrame(
            {
                "is_cold_start": is_cold,
                "history_reliability": np.round(hist_rel, 4),
                "ind_velocity": ind_velocity,
                "ind_ratio_spike": ind_ratio_spike,
                "ind_device_change": ind_device,
                "ind_geo_or_foreign": ind_geo,
                "ind_odd_hour": ind_odd_hour,
                "multi_indicator_count": multi_cnt,
            }
        )

    if dom == "paysim":
        # Only use PaySim pre-tx causal fields (no invented device/geo fields)
        orig_cnt = df["orig_prev_cnt"].to_numpy(dtype=float) if "orig_prev_cnt" in df.columns else np.zeros(n)
        is_cold = (orig_cnt <= 0).astype(float)
        hist_rel = np.where(is_cold > 0.5, 0.25, np.minimum(1.0, np.log1p(orig_cnt) / math.log1p(5.0)))
        amt_ratio = df["log_amt_to_orig_prev_ratio"].to_numpy(dtype=float) if "log_amt_to_orig_prev_ratio" in df.columns else np.zeros(n)
        dest_merch = df["dest_is_merchant"].to_numpy(dtype=float) if "dest_is_merchant" in df.columns else np.zeros(n)
        ind_high_amt = (df["log_amount"].to_numpy(dtype=float) >= math.log1p(150000.0)).astype(float) if "log_amount" in df.columns else np.zeros(n)
        ind_ratio = (amt_ratio >= math.log1p(2.5)).astype(float)
        ind_non_merch = (1.0 - dest_merch).astype(float)
        multi_cnt = ind_high_amt + ind_ratio + ind_non_merch
        return pd.DataFrame(
            {
                "is_cold_start": is_cold,
                "history_reliability": np.round(hist_rel, 4),
                "multi_indicator_count": multi_cnt,
            }
        )

    if dom == "baf":
        # Only use BAF pre-application fields (never pretend payment history exists)
        miss_cols = [c for c in df.columns if c.endswith("_is_missing")]
        miss_cnt = df[miss_cols].to_numpy(dtype=float).sum(axis=1) if miss_cols else np.zeros(n)
        hist_rel = np.maximum(0.25, 1.0 - 0.15 * miss_cnt)
        foreign = df["foreign_request"].to_numpy(dtype=float) if "foreign_request" in df.columns else np.zeros(n)
        multi_email = (df["device_distinct_emails_8w"].to_numpy(dtype=float) > 1).astype(float) if "device_distinct_emails_8w" in df.columns else np.zeros(n)
        high_vel = (df["velocity_6h"].to_numpy(dtype=float) > 8000.0).astype(float) if "velocity_6h" in df.columns else np.zeros(n)
        multi_cnt = foreign + multi_email + high_vel + (miss_cnt >= 2).astype(float)
        return pd.DataFrame(
            {
                "is_cold_start": (miss_cnt >= 2).astype(float),
                "history_reliability": np.round(hist_rel, 4),
                "multi_indicator_count": multi_cnt,
            }
        )

    raise ValueError(f"Unsupported context domain '{domain}'.")


def extract_context_single(payload: dict[str, Any], domain: str = "upi") -> dict[str, float]:
    """Single-transaction context extractor sharing identical logic without DataFrame overhead."""
    if domain.lower().strip() == "upi":
        prior_cnt = payload.get("prior_tx_count_30d")
        age_days = max(float(payload.get("account_age_days", 0.0)), 0.0)
        sec_last = float(payload.get("seconds_since_last_tx", 0.0))
        if prior_cnt is not None:
            is_cold = 1.0 if (float(prior_cnt) <= 1.0 or age_days < 7.0) else 0.0
        else:
            is_cold = 1.0 if (sec_last >= 600000.0 and age_days < 7.0) else 0.0

        hist_rel = 0.25 if is_cold > 0.5 else min(1.0, math.log1p(age_days) / math.log1p(180.0))
        tx_10m = float(payload.get("tx_count_10m", 0.0))
        tx_24h = float(payload.get("tx_count_24h", 0.0))
        amt = float(payload.get("amount", 0.0))
        avg_amt = float(payload.get("avg_amount_30d", 0.0))
        ratio = amt / (avg_amt + 1.0)

        ts_val = payload["timestamp"]
        if isinstance(ts_val, str):
            hour = pd.Timestamp(ts_val).hour
        else:
            hour = int(ts_val.hour)

        ind_vel = 1.0 if (tx_10m >= 2.0 or (tx_24h >= 8.0 and sec_last < 300.0)) else 0.0
        ind_ratio = 1.0 if ratio >= 2.5 else 0.0
        ind_dev = 1.0 if float(payload.get("is_new_device", 0.0)) > 0.5 else 0.0
        ind_geo = 1.0 if (
            float(payload.get("is_geo_jump", 0.0)) > 0.5
            or str(payload.get("ip_country", "IN")).strip().upper() != "IN"
        ) else 0.0
        ind_hour = 1.0 if hour in {0, 1, 2, 3, 4} else 0.0
        multi_cnt = ind_vel + ind_ratio + ind_dev + ind_geo + ind_hour

        return {
            "is_cold_start": is_cold,
            "history_reliability": round(hist_rel, 4),
            "ind_velocity": ind_vel,
            "ind_ratio_spike": ind_ratio,
            "ind_device_change": ind_dev,
            "ind_geo_or_foreign": ind_geo,
            "ind_odd_hour": ind_hour,
            "multi_indicator_count": multi_cnt,
        }

    df = pd.DataFrame([payload])
    ctx = extract_context_indicators(df, domain=domain)
    return {k: float(v) for k, v in ctx.iloc[0].to_dict().items()}
