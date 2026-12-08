"""Canonical payload hashing and idempotency helpers for duplicate-safe scoring."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from scam_guard.features.history_store import normalize_utc_timestamp


def canonicalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Produce a deterministic canonical dictionary representation for hashing."""
    ts_utc = normalize_utc_timestamp(payload["timestamp"]).isoformat()
    return {
        "transaction_id": str(payload["transaction_id"]).strip(),
        "account_id": str(payload["account_id"]).strip(),
        "timestamp": ts_utc,
        "amount": round(float(payload["amount"]), 6),
        "channel": str(payload["channel"]).strip(),
        "merchant_category": str(payload["merchant_category"]).strip(),
        "device_id": str(payload["device_id"]).strip(),
        "ip_country": str(payload.get("ip_country", "IN")).strip().upper(),
        "avg_amount_30d": round(float(payload["avg_amount_30d"]), 6),
        "tx_count_10m": int(payload["tx_count_10m"]),
        "tx_count_24h": int(payload["tx_count_24h"]),
        "seconds_since_last_tx": round(float(payload["seconds_since_last_tx"]), 6),
        "account_age_days": round(float(payload["account_age_days"]), 6),
        "is_new_device": int(payload["is_new_device"]),
        "is_geo_jump": int(payload["is_geo_jump"]),
        "traffic_mode": str(payload.get("traffic_mode", "live")).strip(),
    }


def compute_payload_hash(payload: dict[str, Any]) -> str:
    """Compute SHA-256 hex digest over deterministic canonical JSON serialization."""
    canon = canonicalize_payload(payload)
    encoded = json.dumps(canon, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
