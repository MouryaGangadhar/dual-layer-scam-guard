"""Dataset adapters translating supported schemas into the canonical transaction interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

CHANNEL_CATEGORIES: tuple[str, ...] = (
    "UPI",
    "CARD_ECOM",
    "CARD_POS",
    "NETBANKING",
    "WALLET",
)

MERCHANT_CATEGORIES: tuple[str, ...] = (
    "groceries",
    "electronics",
    "travel",
    "utilities",
    "jewelry",
    "gaming",
    "transfers",
    "dining",
)

CANONICAL_COLUMNS: tuple[str, ...] = (
    "transaction_id",
    "account_id",
    "timestamp",
    "month",
    "amount",
    "channel",
    "merchant_category",
    "device_id",
    "ip_country",
    "avg_amount_30d",
    "tx_count_10m",
    "tx_count_24h",
    "seconds_since_last_tx",
    "account_age_days",
    "is_new_device",
    "is_geo_jump",
    "is_fraud",
)


def _read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file format '{suffix}'. Expected .parquet or .csv.")


class DatasetAdapter(ABC):
    """Base interface for dataset-specific adapters."""

    name: str

    @abstractmethod
    def load(self, path: Path) -> pd.DataFrame:
        """Load dataset from path and map to canonical columns."""

    @abstractmethod
    def get_limitations(self) -> list[str]:
        """Document known dataset schema limitations and proxy mappings."""


class SyntheticUPIAdapter(DatasetAdapter):
    """Adapter for the native 50k chronological Indian digital-payment dataset."""

    name = "synthetic_upi"

    def load(self, path: Path) -> pd.DataFrame:
        df = _read_table(path)
        missing = [col for col in CANONICAL_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Dataset missing required canonical columns: {missing}")
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=False)
        return df[list(CANONICAL_COLUMNS)]

    def get_limitations(self) -> list[str]:
        return [
            "Synthetic benchmark dataset calibrated to Indian digital-payment patterns.",
            "Useful for reproducible testing, drift simulation, and pipeline validation; not real bank PII.",
        ]


class BAFDatasetAdapter(DatasetAdapter):
    """Adapter for Feedzai's Bank Account Fraud (NeurIPS 2022) CSV/Parquet variants.

    Note: BAF contains anonymized bank-account opening records rather than live card/UPI
    merchant streams. Fields without a direct BAF equivalent are mapped transparently
    to safe defaults rather than fabricating unrelated correlations.
    """

    name = "baf"

    def load(self, path: Path) -> pd.DataFrame:
        raw = _read_table(path)
        if "fraud_bool" not in raw.columns or "month" not in raw.columns:
            raise ValueError(
                "BAF dataset must include 'fraud_bool' and 'month' columns "
                "(e.g., Base.csv or Variant*.csv from Feedzai BAF)."
            )

        n = len(raw)
        base_ts = pd.Timestamp("2025-01-01 00:00:00")
        timestamps = base_ts + pd.to_timedelta(raw["month"].astype(int) * 30, unit="D")

        amount = raw.get("intended_balcon_amount", pd.Series(0.0, index=raw.index)).clip(lower=0.0)
        # BAF uses -1 as missing sentinel in several numeric fields
        amount = amount.replace(-1, 0.0).astype(float) * 100.0
        vel_6h = raw.get("velocity_6h", pd.Series(0.0, index=raw.index)).clip(lower=0.0).astype(float)
        vel_24h = raw.get("velocity_24h", pd.Series(0.0, index=raw.index)).clip(lower=0.0).astype(float)

        source_col = raw.get("source", pd.Series("INTERNET", index=raw.index)).astype(str)
        channel = np.where(source_col.str.upper() == "TELEAPP", "WALLET", "NETBANKING")

        foreign = (raw.get("foreign_request", pd.Series(0, index=raw.index)) == 1).astype(int)
        device_emails = raw.get("device_distinct_emails_8w", pd.Series(1, index=raw.index))
        is_new_device = (device_emails > 1).astype(int)

        days_since_req = (
            raw.get("days_since_request", pd.Series(30.0, index=raw.index))
            .clip(lower=0.0)
            .astype(float)
        )

        out = pd.DataFrame(
            {
                "transaction_id": [f"baf_{i:07d}" for i in range(n)],
                "account_id": [f"baf_acct_{i:07d}" for i in range(n)],
                "timestamp": timestamps,
                "month": raw["month"].astype(int),
                "amount": amount,
                "channel": channel,
                "merchant_category": "transfers",
                "device_id": raw.get("device_os", pd.Series("unknown", index=raw.index)).astype(str),
                "ip_country": np.where(foreign == 1, "XX", "IN"),
                "avg_amount_30d": np.maximum(amount.median(), 1.0),
                "tx_count_10m": np.round(vel_6h / 36.0).astype(int),
                "tx_count_24h": np.round(vel_24h).astype(int),
                "seconds_since_last_tx": (days_since_req * 86400.0).astype(float),
                "account_age_days": (
                    raw.get("prev_address_months_count", pd.Series(12, index=raw.index))
                    .clip(lower=0)
                    .astype(float)
                    * 30.0
                ),
                "is_new_device": is_new_device,
                "is_geo_jump": foreign,
                "is_fraud": raw["fraud_bool"].astype(int),
            }
        )
        return out[list(CANONICAL_COLUMNS)]

    def get_limitations(self) -> list[str]:
        return [
            "BAF represents account-opening applications rather than recurring payment streams.",
            "No true 10-minute rolling customer history exists; velocity_6h is scaled only as a coarse proxy.",
            "Merchant category is fixed to 'transfers' because BAF has no retail merchant taxonomy.",
        ]


class PaySimAdapter(DatasetAdapter):
    """Adapter for Kaggle PaySim mobile-money synthetic dataset."""

    name = "paysim"

    def load(self, path: Path) -> pd.DataFrame:
        raw = _read_table(path)
        required = {"step", "type", "amount", "nameOrig", "isFraud"}
        missing = required - set(raw.columns)
        if missing:
            raise ValueError(f"PaySim dataset missing required columns: {sorted(missing)}")

        base_ts = pd.Timestamp("2025-01-01 00:00:00")
        steps = raw["step"].astype(int)
        timestamps = base_ts + pd.to_timedelta(steps, unit="h")
        months = (steps // (24 * 30)).astype(int)

        type_map = {
            "TRANSFER": "NETBANKING",
            "CASH_OUT": "WALLET",
            "PAYMENT": "UPI",
            "DEBIT": "CARD_POS",
            "CASH_IN": "NETBANKING",
        }
        channel = raw["type"].map(type_map).fillna("UPI")
        cat_map = {
            "TRANSFER": "transfers",
            "CASH_OUT": "transfers",
            "PAYMENT": "utilities",
            "DEBIT": "groceries",
            "CASH_IN": "transfers",
        }
        merchant_cat = raw["type"].map(cat_map).fillna("transfers")

        amount = raw["amount"].clip(lower=0.0).astype(float)
        n = len(raw)
        out = pd.DataFrame(
            {
                "transaction_id": [f"ps_{i:07d}" for i in range(n)],
                "account_id": raw["nameOrig"].astype(str),
                "timestamp": timestamps,
                "month": months,
                "amount": amount,
                "channel": channel,
                "merchant_category": merchant_cat,
                "device_id": "unknown",
                "ip_country": "IN",
                "avg_amount_30d": float(amount.median()),
                "tx_count_10m": 0,
                "tx_count_24h": 1,
                "seconds_since_last_tx": 3600.0,
                "account_age_days": 180.0,
                "is_new_device": 0,
                "is_geo_jump": 0,
                "is_fraud": raw["isFraud"].astype(int),
            }
        )
        return out[list(CANONICAL_COLUMNS)]

    def get_limitations(self) -> list[str]:
        return [
            "PaySim lacks device IDs, IP geolocation, and customer account age; safe neutral defaults are applied.",
            "Do not combine PaySim and BAF into a single training dataset due to incompatible schemas.",
        ]


ADAPTERS: dict[str, type[DatasetAdapter]] = {
    "synthetic_upi": SyntheticUPIAdapter,
    "baf": BAFDatasetAdapter,
    "paysim": PaySimAdapter,
}


def load_dataset(dataset_type: str, path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load a dataset via its configured adapter and return (df, limitations)."""
    key = dataset_type.lower().strip()
    if key not in ADAPTERS:
        raise ValueError(f"Unknown dataset_type '{dataset_type}'. Supported: {list(ADAPTERS)}")
    adapter = ADAPTERS[key]()
    return adapter.load(path), adapter.get_limitations()
