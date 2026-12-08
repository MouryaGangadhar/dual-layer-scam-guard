"""Stateless deterministic feature engineering ensuring batch and single-row parity."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scam_guard.data.adapters import CHANNEL_CATEGORIES, MERCHANT_CATEGORIES

NUMERIC_ENGINEERED_FEATURES: tuple[str, ...] = (
    "log_amount",
    "amount_to_avg_ratio",
    "log_amount_ratio",
    "velocity_burst_ratio",
    "log_seconds_since_last",
    "log_account_age",
    "hour_sin",
    "hour_cos",
    "is_foreign_ip",
    "is_new_device",
    "is_geo_jump",
    "risk_interaction",
    "tx_count_10m",
    "tx_count_24h",
)

CHANNEL_OHE_FEATURES: tuple[str, ...] = tuple(f"channel_{c}" for c in CHANNEL_CATEGORIES)
MERCHANT_OHE_FEATURES: tuple[str, ...] = tuple(f"merchant_{m}" for m in MERCHANT_CATEGORIES)

FEATURE_NAMES: list[str] = [
    *NUMERIC_ENGINEERED_FEATURES,
    *CHANNEL_OHE_FEATURES,
    *MERCHANT_OHE_FEATURES,
]


def _extract_hour(ts_value: Any) -> int:
    if isinstance(ts_value, pd.Timestamp):
        return int(ts_value.hour)
    if isinstance(ts_value, datetime):
        return int(ts_value.hour)
    if isinstance(ts_value, str):
        return int(pd.Timestamp(ts_value).hour)
    raise ValueError(f"Unsupported timestamp value for hour extraction: {ts_value!r}")


class FeatureTransformer:
    """Deterministic feature transformer shared across training and online inference."""

    def __init__(self) -> None:
        self.feature_names: list[str] = list(FEATURE_NAMES)
        self._channel_index = {c: i for i, c in enumerate(CHANNEL_CATEGORIES)}
        self._merchant_index = {m: i for i, m in enumerate(MERCHANT_CATEGORIES)}

    def transform_dataframe(self, df: pd.DataFrame) -> np.ndarray:
        """Transform a DataFrame of canonical transactions into a float64 feature matrix."""
        n = len(df)
        out = np.zeros((n, len(self.feature_names)), dtype=np.float64)
        if n == 0:
            return out

        amount = np.maximum(df["amount"].to_numpy(dtype=np.float64), 0.0)
        avg_amt = np.maximum(df["avg_amount_30d"].to_numpy(dtype=np.float64), 0.0)
        tx_10m = np.maximum(df["tx_count_10m"].to_numpy(dtype=np.float64), 0.0)
        tx_24h = np.maximum(df["tx_count_24h"].to_numpy(dtype=np.float64), 0.0)
        sec_last = np.maximum(df["seconds_since_last_tx"].to_numpy(dtype=np.float64), 0.0)
        acct_age = np.maximum(df["account_age_days"].to_numpy(dtype=np.float64), 0.0)
        new_dev = df["is_new_device"].to_numpy(dtype=np.float64)
        geo_jump = df["is_geo_jump"].to_numpy(dtype=np.float64)

        ts = pd.to_datetime(df["timestamp"], utc=False)
        hours = ts.dt.hour.to_numpy(dtype=np.float64)
        angle = 2.0 * math.pi * (hours / 24.0)

        amt_ratio = amount / (avg_amt + 1.0)
        is_foreign = (df["ip_country"].astype(str).str.upper() != "IN").to_numpy(dtype=np.float64)

        out[:, 0] = np.log1p(amount)
        out[:, 1] = amt_ratio
        out[:, 2] = np.log1p(np.maximum(amt_ratio, 0.0))
        out[:, 3] = tx_10m / (tx_24h + 1.0)
        out[:, 4] = np.log1p(sec_last)
        out[:, 5] = np.log1p(acct_age)
        out[:, 6] = np.sin(angle)
        out[:, 7] = np.cos(angle)
        out[:, 8] = is_foreign
        out[:, 9] = new_dev
        out[:, 10] = geo_jump
        out[:, 11] = new_dev * geo_jump
        out[:, 12] = tx_10m
        out[:, 13] = tx_24h

        base_ch = len(NUMERIC_ENGINEERED_FEATURES)
        channels = df["channel"].astype(str).to_numpy()
        for idx, ch in enumerate(channels):
            col_offset = self._channel_index.get(ch)
            if col_offset is not None:
                out[idx, base_ch + col_offset] = 1.0

        base_mc = base_ch + len(CHANNEL_CATEGORIES)
        merchants = df["merchant_category"].astype(str).to_numpy()
        for idx, mc in enumerate(merchants):
            col_offset = self._merchant_index.get(mc)
            if col_offset is not None:
                out[idx, base_mc + col_offset] = 1.0

        return out

    def transform_single(self, payload: dict[str, Any]) -> np.ndarray:
        """Transform a single transaction payload dict into a (1, n_features) float64 array."""
        out = np.zeros((1, len(self.feature_names)), dtype=np.float64)

        amount = max(float(payload["amount"]), 0.0)
        avg_amt = max(float(payload["avg_amount_30d"]), 0.0)
        tx_10m = max(float(payload["tx_count_10m"]), 0.0)
        tx_24h = max(float(payload["tx_count_24h"]), 0.0)
        sec_last = max(float(payload["seconds_since_last_tx"]), 0.0)
        acct_age = max(float(payload["account_age_days"]), 0.0)
        new_dev = float(int(bool(payload["is_new_device"])))
        geo_jump = float(int(bool(payload["is_geo_jump"])))

        hour = float(_extract_hour(payload["timestamp"]))
        angle = 2.0 * math.pi * (hour / 24.0)

        amt_ratio = amount / (avg_amt + 1.0)
        ip_country = str(payload.get("ip_country", "IN")).strip().upper()
        is_foreign = 1.0 if ip_country != "IN" else 0.0

        out[0, 0] = math.log1p(amount)
        out[0, 1] = amt_ratio
        out[0, 2] = math.log1p(max(amt_ratio, 0.0))
        out[0, 3] = tx_10m / (tx_24h + 1.0)
        out[0, 4] = math.log1p(sec_last)
        out[0, 5] = math.log1p(acct_age)
        out[0, 6] = math.sin(angle)
        out[0, 7] = math.cos(angle)
        out[0, 8] = is_foreign
        out[0, 9] = new_dev
        out[0, 10] = geo_jump
        out[0, 11] = new_dev * geo_jump
        out[0, 12] = tx_10m
        out[0, 13] = tx_24h

        base_ch = len(NUMERIC_ENGINEERED_FEATURES)
        ch = str(payload.get("channel", "")).strip()
        if ch in self._channel_index:
            out[0, base_ch + self._channel_index[ch]] = 1.0

        base_mc = base_ch + len(CHANNEL_CATEGORIES)
        mc = str(payload.get("merchant_category", "")).strip()
        if mc in self._merchant_index:
            out[0, base_mc + self._merchant_index[mc]] = 1.0

        return out

    def to_dataframe(self, matrix: np.ndarray) -> pd.DataFrame:
        """Wrap transformed numpy array with exact feature names."""
        return pd.DataFrame(matrix, columns=self.feature_names)


def save_feature_metadata(metadata: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)


def load_feature_metadata(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
