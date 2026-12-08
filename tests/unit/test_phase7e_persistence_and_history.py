"""Unit tests for Phase 7E durable persistence, retry/rollback, chronological history store, and inference parity."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.exc import OperationalError

from scam_guard.decision.context import extract_context_indicators, extract_context_single
from scam_guard.features.history_store import OutOfOrderEventError, SQLiteTransactionHistoryStore
from scam_guard.inference.engine import DualLayerInferenceEngine
from scam_guard.monitoring.db import (
    DatabaseUnavailableError,
    TransactionRecord,
    dispose_engines,
    get_session,
    init_db,
    run_with_db_retry,
)


def _add_parent_tx(s, tx_id: str, account_id: str, ts: datetime, amount: float, device_id: str = "DEV_A", ip_country: str = "IN") -> None:
    s.add(
        TransactionRecord(
            transaction_id=tx_id,
            account_id=account_id,
            event_timestamp=ts,
            payload_hash=f"hash_{tx_id}",
            amount=amount,
            channel="UPI",
            merchant_category="groceries",
            device_id=device_id,
            ip_country=ip_country,
        )
    )
    s.flush()


def _db_url(tmp_path: Path, name: str = "p7e_unit.db") -> str:
    return f"sqlite:///{(tmp_path / name).as_posix()}"


def test_db_retry_recovers_from_transient_lock_and_raises_on_exhaustion() -> None:
    attempts = {"n": 0}

    def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise OperationalError("SELECT 1", {}, Exception("database is locked"))
        return "ok"

    assert run_with_db_retry(flaky, max_retries=4, base_delay_sec=0.005) == "ok"
    assert attempts["n"] == 3

    def always_locked() -> str:
        raise OperationalError("SELECT 1", {}, Exception("database is locked"))

    with pytest.raises(DatabaseUnavailableError):
        run_with_db_retry(always_locked, max_retries=2, base_delay_sec=0.005)


def test_history_store_cold_start_chronology_blocked_vs_completed_and_restart_survival(tmp_path: Path) -> None:
    db_url = _db_url(tmp_path, "history_unit.db")
    init_db(db_url)
    t0 = datetime(2025, 7, 1, 10, 0, 0, tzinfo=timezone.utc)

    store = SQLiteTransactionHistoryStore(database_url=db_url, late_event_policy="reject")

    with get_session(db_url) as s:
        ctx1 = store.compute_behavioral_context_in_session(
            s, "ACC_1", t0, "DEV_A", "IN", default_avg_amount=1500.0
        )
        assert ctx1["avg_amount_30d"] == 1500.0
        assert ctx1["tx_count_10m"] == 0
        assert ctx1["seconds_since_last_tx"] == 604800.0
        assert ctx1["is_new_device"] == 0
        assert ctx1["is_geo_jump"] == 0

        _add_parent_tx(s, "TX_1", "ACC_1", t0, 1000.0, "DEV_A", "IN")
        store.record_event_in_session(
            s, "TX_1", "ACC_1", t0, 1000.0, "DEV_A", "IN", decision_outcome="APPROVE"
        )

        # Second tx 5 minutes later, new device + geo jump + blocked
        t1 = t0 + timedelta(minutes=5)
        ctx2 = store.compute_behavioral_context_in_session(s, "ACC_1", t1, "DEV_B", "SG")
        assert ctx2["tx_count_10m"] == 1
        assert ctx2["tx_count_24h"] == 1
        assert ctx2["seconds_since_last_tx"] == 300.0
        assert ctx2["avg_amount_30d"] == 1000.0
        assert ctx2["is_new_device"] == 1
        assert ctx2["is_geo_jump"] == 1

        # Blocked transaction counts toward velocity, NOT completed spend avg
        _add_parent_tx(s, "TX_2", "ACC_1", t1, 50000.0, "DEV_B", "SG")
        store.record_event_in_session(
            s, "TX_2", "ACC_1", t1, 50000.0, "DEV_B", "SG", decision_outcome="HARD_BLOCK"
        )

    # Simulate service restart with a brand new store instance & disposed pool
    dispose_engines()
    store_restarted = SQLiteTransactionHistoryStore(database_url=db_url, late_event_policy="reject")
    t2 = t0 + timedelta(minutes=6)
    with get_session(db_url) as s:
        ctx3 = store_restarted.compute_behavioral_context_in_session(s, "ACC_1", t2, "DEV_A", "IN")
        assert ctx3["tx_count_10m"] == 2
        assert ctx3["avg_amount_30d"] == 1000.0  # HARD_BLOCK 50k did not pollute spend baseline!
        assert ctx3["seconds_since_last_tx"] == 60.0

        # Out-of-order rejection
        _add_parent_tx(s, "TX_LATE", "ACC_1", t0 + timedelta(minutes=1), 500.0, "DEV_A", "IN")
        with pytest.raises(OutOfOrderEventError):
            store_restarted.record_event_in_session(
                s,
                "TX_LATE",
                "ACC_1",
                t0 + timedelta(minutes=1),
                500.0,
                "DEV_A",
                "IN",
                decision_outcome="APPROVE",
            )
    dispose_engines()


def test_history_store_same_timestamp_and_quarantine(tmp_path: Path) -> None:
    db_url = _db_url(tmp_path, "history_tie.db")
    init_db(db_url)
    ts = datetime(2025, 7, 1, 12, 0, 0, tzinfo=timezone.utc)
    store = SQLiteTransactionHistoryStore(database_url=db_url, late_event_policy="quarantine")

    with get_session(db_url) as s:
        _add_parent_tx(s, "TX_A", "ACC_T", ts, 400.0, "D1", "IN")
        store.record_event_in_session(s, "TX_A", "ACC_T", ts, 400.0, "D1", "IN", decision_outcome="APPROVE")
        _add_parent_tx(s, "TX_B", "ACC_T", ts, 600.0, "D1", "IN")
        store.record_event_in_session(s, "TX_B", "ACC_T", ts, 600.0, "D1", "IN", decision_outcome="APPROVE")
        # Late event quarantined instead of rejected
        _add_parent_tx(s, "TX_PAST", "ACC_T", ts - timedelta(minutes=10), 9999.0, "D1", "IN")
        store.record_event_in_session(
            s,
            "TX_PAST",
            "ACC_T",
            ts - timedelta(minutes=10),
            9999.0,
            "D1",
            "IN",
            decision_outcome="APPROVE",
            quarantine_late_event=True,
        )
        ctx = store.compute_behavioral_context_in_session(s, "ACC_T", ts + timedelta(seconds=10), "D1", "IN")
        assert ctx["tx_count_24h"] == 2  # quarantined late event did not enter normal active count
    dispose_engines()


def test_context_single_and_batch_engine_parity() -> None:
    payloads = [
        {
            "transaction_id": f"TX_PAR_{i}",
            "account_id": "ACC_PAR",
            "timestamp": datetime(2025, 7, 1, 2 + i, 15, 0, tzinfo=timezone.utc),
            "amount": 1200.0 * (i + 1),
            "channel": "UPI",
            "merchant_category": "groceries" if i == 0 else "transfers",
            "device_id": "DEV_1",
            "ip_country": "IN" if i == 0 else "SG",
            "avg_amount_30d": 1500.0,
            "tx_count_10m": i,
            "tx_count_24h": 2 + i,
            "seconds_since_last_tx": 120.0 if i else 700000.0,
            "account_age_days": 5.0 if i == 0 else 120.0,
            "is_new_device": i,
            "is_geo_jump": i,
        }
        for i in range(2)
    ]
    df = pd.DataFrame(payloads)
    batch_ctx = extract_context_indicators(df, domain="upi")
    for idx, p in enumerate(payloads):
        single_ctx = extract_context_single(p, domain="upi")
        for k, v in single_ctx.items():
            assert np.isclose(float(v), float(batch_ctx.iloc[idx][k]), atol=1e-4)

    engine = DualLayerInferenceEngine.from_artifacts()
    singles = [engine.score_transaction(p) for p in payloads]
    batched = engine.score_batch_transactions(payloads)
    for s_res, b_res in zip(singles, batched):
        assert s_res["decision"] == b_res["decision"]
        assert s_res["quadrant"] == b_res["quadrant"]
        assert np.isclose(s_res["scores"]["xgb_probability"], b_res["scores"]["xgb_probability"], atol=1e-6)
        assert np.isclose(s_res["scores"]["iso_anomaly_score"], b_res["scores"]["iso_anomaly_score"], atol=1e-6)
