"""Comprehensive Phase 7E API integration tests (idempotency, 503 failure atomicity, concurrency, history, admin policy, monitoring)."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from scam_guard.config import get_settings
from scam_guard.monitoring.db import AccountStateRecord, FeedbackRecord, PredictionLog, TransactionHistoryRecord, TransactionRecord, dispose_engines, get_session


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "phase7e_api_test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    get_settings.cache_clear()
    dispose_engines()

    from scam_guard.api.main import create_app

    app = create_app()
    with TestClient(app) as tc:
        yield tc, db_file
    dispose_engines()
    get_settings.cache_clear()


def _tx(tx_id: str, account_id: str = "ACC_7E_1", ts: str = "2025-07-01T14:22:00Z", amount: float = 1850.0, **kw: Any) -> dict[str, Any]:
    base = {
        "transaction_id": tx_id,
        "account_id": account_id,
        "timestamp": ts,
        "amount": amount,
        "channel": "UPI",
        "merchant_category": "groceries",
        "device_id": "DEV_01",
        "ip_country": "IN",
        "avg_amount_30d": 1500.0,
        "tx_count_10m": 0,
        "tx_count_24h": 1,
        "seconds_since_last_tx": 7200.0,
        "account_age_days": 450.0,
        "is_new_device": 0,
        "is_geo_jump": 0,
    }
    base.update(kw)
    return base


def test_idempotency_replay_conflict_and_concurrent_duplicates(client) -> None:
    tc, db_file = client
    db_url = f"sqlite:///{db_file.as_posix()}"

    payload = _tx("TX_IDEMP_1")
    r1 = tc.post("/v1/score", json=payload)
    assert r1.status_code == 200
    assert r1.json()["idempotency_replayed"] is False

    # Same payload replay -> 200 cached, zero duplicate history or prediction rows
    r2 = tc.post("/v1/score", json=payload)
    assert r2.status_code == 200
    assert r2.json()["idempotency_replayed"] is True
    assert r2.json()["decision"] == r1.json()["decision"]

    # Same transaction_id with different amount -> 409 Conflict
    conflict_payload = _tx("TX_IDEMP_1", amount=99999.0)
    r_conf = tc.post("/v1/score", json=conflict_payload)
    assert r_conf.status_code == 409

    # Concurrent duplicate storm for new ID -> exactly 1 TransactionRecord + 1 PredictionLog + 1 History row
    dup_payload = _tx("TX_CONC_DUP")
    with ThreadPoolExecutor(max_workers=6) as pool:
        resps = list(pool.map(lambda _: tc.post("/v1/score", json=dup_payload), range(6)))
    assert all(r.status_code == 200 for r in resps)

    with get_session(db_url) as s:
        assert s.query(TransactionRecord).filter(TransactionRecord.transaction_id == "TX_CONC_DUP").count() == 1
        assert s.query(PredictionLog).filter(PredictionLog.transaction_id == "TX_CONC_DUP").count() == 1
        assert s.query(TransactionHistoryRecord).filter(TransactionHistoryRecord.transaction_id == "TX_CONC_DUP").count() == 1


def test_db_failure_returns_503_with_atomic_rollback(client, monkeypatch: pytest.MonkeyPatch) -> None:
    tc, db_file = client
    db_url = f"sqlite:///{db_file.as_posix()}"

    from scam_guard.features.history_store import SQLiteTransactionHistoryStore

    def fail_mid_tx(*args, **kwargs):
        raise OperationalError("INSERT INTO transaction_history", {}, Exception("simulated disk I/O error"))

    monkeypatch.setattr(SQLiteTransactionHistoryStore, "record_event_in_session", fail_mid_tx)

    r = tc.post("/v1/score", json=_tx("TX_ROLLBACK_1"))
    assert r.status_code == 503

    # Entire transaction must have rolled back: zero rows in transactions/predictions/history!
    with get_session(db_url) as s:
        assert s.query(TransactionRecord).filter(TransactionRecord.transaction_id == "TX_ROLLBACK_1").count() == 0
        assert s.query(PredictionLog).filter(PredictionLog.transaction_id == "TX_ROLLBACK_1").count() == 0
        assert s.query(TransactionHistoryRecord).filter(TransactionHistoryRecord.transaction_id == "TX_ROLLBACK_1").count() == 0


def test_persistent_history_api_flow_and_out_of_order_rejection(client) -> None:
    tc, db_file = client
    r1 = tc.post(
        "/v1/score",
        json=_tx("TX_H_1", account_id="ACC_HIST", ts="2025-07-01T10:00:00Z", use_persistent_history=True),
    )
    assert r1.status_code == 200

    # Second transaction 3 minutes later on new device & SG -> persistent store derives velocity/device/geo
    r2 = tc.post(
        "/v1/score",
        json=_tx(
            "TX_H_2",
            account_id="ACC_HIST",
            ts="2025-07-01T10:03:00Z",
            device_id="DEV_NEW",
            ip_country="SG",
            amount=18000.0,
            use_persistent_history=True,
        ),
    )
    assert r2.status_code == 200
    det = tc.get("/v1/predictions/TX_H_2").json()
    assert det["features"]["tx_count_10m"] == 1
    assert det["features"]["is_new_device"] == 1
    assert det["features"]["is_geo_jump"] == 1

    # Out-of-order late event rejected cleanly with 422
    r_late = tc.post(
        "/v1/score",
        json=_tx("TX_H_LATE", account_id="ACC_HIST", ts="2025-07-01T09:50:00Z", use_persistent_history=True),
    )
    assert r_late.status_code == 422


def test_same_account_concurrent_requests_succeed_cleanly(client) -> None:
    tc, db_file = client
    db_url = f"sqlite:///{db_file.as_posix()}"
    # Use equal timestamps so concurrent thread scheduling cannot trigger false late-event rejection
    p1 = _tx("TX_ACC_CONC_1", account_id="ACC_CONC", ts="2025-07-01T15:00:00Z")
    p2 = _tx("TX_ACC_CONC_2", account_id="ACC_CONC", ts="2025-07-01T15:00:00Z")
    with ThreadPoolExecutor(max_workers=2) as pool:
        r1, r2 = list(pool.map(lambda p: tc.post("/v1/score", json=p), [p1, p2]))
    assert r1.status_code == 200
    assert r2.status_code == 200
    with get_session(db_url) as s:
        assert s.query(TransactionRecord).filter(TransactionRecord.account_id == "ACC_CONC").count() == 2
        assert s.query(PredictionLog).filter(PredictionLog.account_id == "ACC_CONC").count() == 2
        assert s.query(TransactionHistoryRecord).filter(TransactionHistoryRecord.account_id == "ACC_CONC").count() == 2
        assert s.query(AccountStateRecord).filter(AccountStateRecord.account_id == "ACC_CONC").count() == 1


def test_versioned_feedback_admin_policy_and_monitoring_endpoints(client) -> None:
    tc, db_file = client
    db_url = f"sqlite:///{db_file.as_posix()}"

    assert tc.post("/v1/score", json=_tx("TX_FB_API_1")).status_code == 200
    fb1 = tc.post(
        "/v1/feedback",
        json={"transaction_id": "TX_FB_API_1", "verified_status": "PENDING_INVESTIGATION", "notes": "opened"},
    )
    assert fb1.status_code == 201 and fb1.json()["feedback_version"] == 1

    fb2 = tc.post(
        "/v1/feedback",
        json={"transaction_id": "TX_FB_API_1", "verified_status": "CONFIRMED_FRAUD", "notes": "chargeback"},
    )
    assert fb2.status_code == 201 and fb2.json()["feedback_version"] == 2
    assert fb2.json()["supersedes_feedback_id"] == fb1.json()["id"]

    with get_session(db_url) as s:
        assert s.query(FeedbackRecord).filter(FeedbackRecord.transaction_id == "TX_FB_API_1").count() == 2

    # Admin policy switch + shadow mode requires X-Admin-Key
    unauth = tc.put("/v1/admin/policy", json={"policy_name": "D_conservative_additive"})
    assert unauth.status_code == 401

    admin_hdr = {"X-Admin-Key": os.getenv("ADMIN_API_KEY", "local-dev-admin-key")}
    auth = tc.put(
        "/v1/admin/policy",
        headers=admin_hdr,
        json={"policy_name": "D_conservative_additive", "shadow_policy_name": "E_cost_sensitive"},
    )
    assert auth.status_code == 200
    assert auth.json()["policy_name"] == "D_conservative_additive"
    assert auth.json()["shadow_policy_name"] == "E_cost_sensitive"

    scored = tc.post("/v1/score", json=_tx("TX_SHADOW_1")).json()
    assert scored["policy_version"].startswith("D_conservative_additive")
    assert scored["shadow_decision"] in {"APPROVE", "STEP_UP_AUTH", "MANUAL_REVIEW", "HARD_BLOCK"}

    # Monitoring endpoints reachable
    assert tc.get("/v1/monitoring/alerts").status_code == 200
    assert tc.get("/v1/monitoring/quality").status_code == 200
    assert tc.get("/v1/monitoring/feedback-stats").status_code == 200
