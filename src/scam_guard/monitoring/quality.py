"""Data quality monitoring distinguishing pipeline faults from behavioral drift."""

from __future__ import annotations

from typing import Any

import pandas as pd

from scam_guard.data.adapters import CHANNEL_CATEGORIES, MERCHANT_CATEGORIES


def evaluate_data_quality(
    current_df: pd.DataFrame,
    reference_df: pd.DataFrame | None = None,
    duplicate_rate: float = 0.0,
) -> dict[str, Any]:
    """Inspect missingness, sentinels, invalid ranges, unknown categories, and cold-start shifts."""
    n = len(current_df)
    if n == 0:
        return {
            "status": "INSUFFICIENT_DATA",
            "quality_alert": False,
            "severity": "NONE",
            "findings": [],
            "metrics": {"window_size": 0},
        }

    findings: list[dict[str, Any]] = []
    required_cols = [
        "amount",
        "avg_amount_30d",
        "tx_count_10m",
        "tx_count_24h",
        "seconds_since_last_tx",
        "account_age_days",
        "channel",
        "merchant_category",
        "ip_country",
    ]
    missing_cols = [c for c in required_cols if c not in current_df.columns]
    if missing_cols:
        findings.append({"code": "SCHEMA_MISSING_COLUMNS", "severity": "CRITICAL", "detail": missing_cols})

    null_rates = {c: round(float(current_df[c].isna().mean()), 5) for c in required_cols if c in current_df.columns}
    max_null_rate = max(null_rates.values(), default=0.0)
    high_null_cols = {k: v for k, v in null_rates.items() if v >= 0.05}
    if high_null_cols:
        findings.append(
            {
                "code": "MISSING_VALUE_SPIKE",
                "severity": "CRITICAL" if max_null_rate >= 0.15 else "WARNING",
                "detail": high_null_cols,
            }
        )

    # Check sentinel -1 / empty device strings
    sentinel_rates: dict[str, float] = {}
    for num_c in ["amount", "avg_amount_30d", "tx_count_10m", "tx_count_24h", "seconds_since_last_tx", "account_age_days"]:
        if num_c in current_df.columns:
            s_vals = pd.to_numeric(current_df[num_c], errors="coerce")
            neg_or_sent = float(((s_vals < 0) | ((num_c == "amount") & (s_vals <= 0))).mean())
            if neg_or_sent > 0:
                sentinel_rates[num_c] = round(neg_or_sent, 5)
    if sentinel_rates:
        findings.append(
            {
                "code": "INVALID_RANGE_OR_SENTINEL",
                "severity": "CRITICAL" if max(sentinel_rates.values()) >= 0.05 else "WARNING",
                "detail": sentinel_rates,
            }
        )

    # Device missing/unknown sentinel check
    unknown_device_rate = 0.0
    if "device_id" in current_df.columns:
        dev_str = current_df["device_id"].astype(str).str.strip().str.lower()
        unknown_device_rate = float(dev_str.isin(["", "unknown", "none", "null", "nan", "-1"]).mean())
        if unknown_device_rate >= 0.10:
            findings.append(
                {
                    "code": "MISSING_DEVICE_METADATA_SPIKE",
                    "severity": "CRITICAL" if unknown_device_rate >= 0.25 else "WARNING",
                    "detail": {"unknown_device_rate": round(unknown_device_rate, 5)},
                }
            )

    # Unknown categorical values
    unknown_cat_rates: dict[str, float] = {}
    if "channel" in current_df.columns:
        unk_ch = float((~current_df["channel"].astype(str).isin(CHANNEL_CATEGORIES)).mean())
        unknown_cat_rates["channel"] = round(unk_ch, 5)
        if unk_ch >= 0.05:
            findings.append({"code": "UNKNOWN_CHANNEL_VALUES", "severity": "WARNING", "detail": {"rate": round(unk_ch, 5)}})
    if "merchant_category" in current_df.columns:
        unk_mc = float((~current_df["merchant_category"].astype(str).isin(MERCHANT_CATEGORIES)).mean())
        unknown_cat_rates["merchant_category"] = round(unk_mc, 5)
        if unk_mc >= 0.05:
            findings.append({"code": "UNKNOWN_MERCHANT_VALUES", "severity": "WARNING", "detail": {"rate": round(unk_mc, 5)}})

    # Constant features check (exclude sparse flags on small samples)
    constant_cols = []
    if n >= 50:
        for col in ["amount", "avg_amount_30d", "tx_count_24h", "seconds_since_last_tx"]:
            if col in current_df.columns and current_df[col].nunique(dropna=True) <= 1:
                constant_cols.append(col)
    if constant_cols:
        findings.append({"code": "CONSTANT_NUMERIC_FEATURES", "severity": "WARNING", "detail": constant_cols})

    # Cold-start proportion
    cold_start_rate = 0.0
    if "account_age_days" in current_df.columns and "seconds_since_last_tx" in current_df.columns:
        cold_start_rate = float(
            ((current_df["account_age_days"].astype(float) < 7.0) | (current_df["seconds_since_last_tx"].astype(float) >= 600000.0)).mean()
        )
        if reference_df is not None and "account_age_days" in reference_df.columns and len(reference_df) > 0:
            ref_cold = float((reference_df["account_age_days"].astype(float) < 7.0).mean())
            if cold_start_rate - ref_cold >= 0.25:
                findings.append(
                    {
                        "code": "COLD_START_PROPORTION_SURGE",
                        "severity": "INFO",
                        "detail": {"current_rate": round(cold_start_rate, 4), "ref_rate": round(ref_cold, 4)},
                    }
                )

    # Timestamp anomalies (NaT or future > +1 day)
    future_ts_rate = 0.0
    if "timestamp" in current_df.columns:
        ts = pd.to_datetime(current_df["timestamp"], errors="coerce", utc=True)
        bad_ts = float(ts.isna().mean())
        now_utc = pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)
        future_ts_rate = float((ts > now_utc).mean())
        if bad_ts > 0 or future_ts_rate >= 0.05:
            findings.append(
                {
                    "code": "TIMESTAMP_ANOMALY",
                    "severity": "WARNING",
                    "detail": {"invalid_ts_rate": round(bad_ts, 5), "future_ts_rate": round(future_ts_rate, 5)},
                }
            )

    if duplicate_rate >= 0.10:
        findings.append({"code": "HIGH_DUPLICATE_SUBMISSION_RATE", "severity": "WARNING", "detail": {"duplicate_rate": round(duplicate_rate, 5)}})

    severities = {f["severity"] for f in findings}
    if "CRITICAL" in severities:
        overall_sev = "CRITICAL"
    elif "WARNING" in severities:
        overall_sev = "WARNING"
    elif "INFO" in severities:
        overall_sev = "INFO"
    else:
        overall_sev = "NONE"

    return {
        "status": "OK" if overall_sev == "NONE" else overall_sev,
        "quality_alert": overall_sev in {"WARNING", "CRITICAL"},
        "severity": overall_sev,
        "findings": findings,
        "metrics": {
            "window_size": n,
            "null_rates": null_rates,
            "sentinel_rates": sentinel_rates,
            "unknown_device_rate": round(unknown_device_rate, 5),
            "unknown_cat_rates": unknown_cat_rates,
            "constant_features": constant_cols,
            "cold_start_rate": round(cold_start_rate, 5),
            "future_timestamp_rate": round(future_ts_rate, 5),
            "duplicate_rate": round(duplicate_rate, 5),
        },
    }
