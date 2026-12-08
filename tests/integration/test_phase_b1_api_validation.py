"""Targeted Phase B1 integration tests verifying API validation, batch atomicity, unseen categories, and no persistence on failure."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from scam_guard.config import get_settings
from scam_guard.monitoring.db import (
    AccountStateRecord,
    PredictionLog,
    TransactionHistoryRecord,
    TransactionRecord,
    dispose_engines,
    get_session,
)


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "phase_b1_api.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("SCAM_GUARD_REGISTRY_DIR", str(tmp_path / "isolated_reg"))
    get_settings.cache_clear()
    dispose_engines()

    from scam_guard.api.main import create_app

    app = create_app()
    with TestClient(app) as tc:
        yield tc, f"sqlite:///{db_file.as_posix()}"
    dispose_engines()
    get_settings.cache_clear()


def _tx(tx_id: str = "TX_B1_API_1", **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "transaction_id": tx_id,
        "account_id": "ACCT_B1_API_1",
        "timestamp": "2025-07-02T12:00:00Z",
        "amount": 1850.0,
        "channel": "UPI",
        "merchant_category": "groceries",
        "device_id": "DEV_B1_API_1",
        "ip_country": "IN",
        "avg_amount_30d": 1500.0,
        "tx_count_10m": 0,
        "tx_count_24h": 2,
        "seconds_since_last_tx": 7200.0,
        "account_age_days": 450.0,
        "is_new_device": 0,
        "is_geo_jump": 0,
    }
    payload.update(overrides)
    return payload


def _count_rows(db_url: str) -> dict[str, int]:
    with get_session(db_url) as s:
        return {
            "transactions": s.query(TransactionRecord).count(),
            "history": s.query(TransactionHistoryRecord).count(),
            "accounts": s.query(AccountStateRecord).count(),
            "predictions": s.query(PredictionLog).count(),
        }


@pytest.mark.parametrize(
    "bad_overrides",
    [
        {"transaction_id": "string", "account_id": "string", "channel": "string", "merchant_category": "string", "device_id": "string"},
        {"transaction_id": "   "},
        {"account_id": ""},
        {"device_id": "   "},
        {"amount": 0.0},
        {"amount": -25.0},
        {"ip_country": "123"},
        {"ip_country": "INDIA"},
        {"traffic_mode": "invalid_mode"},
        {"late_event_policy": "ignore"},
        {"is_new_device": 2},
        {"channel": "???"},
    ],
)
def test_invalid_single_score_returns_422_with_zero_persistence(client, bad_overrides: dict[str, Any]) -> None:
    tc, db_url = client
    r = tc.post("/v1/score", json=_tx(**bad_overrides))
    assert r.status_code == 422
    assert _count_rows(db_url) == {"transactions": 0, "history": 0, "accounts": 0, "predictions": 0}


def test_genuine_unseen_categories_accepted_and_observable_in_api_and_quality(client) -> None:
    tc, db_url = client
    r = tc.post(
        "/v1/score",
        json=_tx(
            "TX_UNSEEN_API_1",
            channel="BNPL",
            merchant_category="healthcare",
            device_id="DEV_PIXEL_99",
            ip_country="gb",
        ),
    )
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] in {"APPROVE", "STEP_UP_AUTH", "MANUAL_REVIEW", "HARD_BLOCK"}

    det = tc.get("/v1/predictions/TX_UNSEEN_API_1")
    assert det.status_code == 200
    assert det.json()["prediction"]["channel"] == "BNPL"
    assert det.json()["prediction"]["merchant_category"] == "healthcare"

    # Unseen category remains observable to monitoring quality check
    for i in range(12):
        assert tc.post(
            "/v1/score",
            json=_tx(
                f"TX_UNSEEN_API_{i+2}",
                account_id=f"ACCT_U_{i}",
                channel="BNPL",
                merchant_category="healthcare",
            ),
        ).status_code == 200
    q = tc.get("/v1/monitoring/quality?limit=50")
    assert q.status_code == 200
    codes = {f["code"] for f in q.json().get("findings", [])}
    assert "UNKNOWN_CHANNEL_VALUES" in codes
    assert "UNKNOWN_MERCHANT_VALUES" in codes
    assert _count_rows(db_url)["predictions"] == 13


def test_batch_validation_rejects_entire_invalid_batch_without_persistence(client) -> None:
    tc, db_url = client
    bad_batch = {
        "transactions": [
            _tx("TX_BATCH_VALID_1"),
            _tx("TX_BATCH_BAD_2", transaction_id="string"),
        ]
    }
    r_bad = tc.post("/v1/score/batch", json=bad_batch)
    assert r_bad.status_code == 422
    assert _count_rows(db_url) == {"transactions": 0, "history": 0, "accounts": 0, "predictions": 0}

    good_batch = {
        "transactions": [
            _tx("TX_BATCH_OK_1"),
            _tx("TX_BATCH_OK_2", channel="CRYPTO_RAIL", merchant_category="education"),
        ]
    }
    r_ok = tc.post("/v1/score/batch", json=good_batch)
    assert r_ok.status_code == 200
    assert r_ok.json()["count"] == 2
    assert _count_rows(db_url)["predictions"] == 2


def test_idempotency_and_late_event_quarantine_preserved_with_new_validation(client) -> None:
    tc, db_url = client
    p1 = _tx("TX_B1_IDEM_1", account_id="ACCT_B1_HIST", timestamp="2025-07-02T10:00:00Z", use_persistent_history=True)
    r1 = tc.post("/v1/score", json=p1)
    assert r1.status_code == 200
    assert r1.json()["idempotency_replayed"] is False

    r_replay = tc.post("/v1/score", json=p1)
    assert r_replay.status_code == 200
    assert r_replay.json()["idempotency_replayed"] is True

    # Late event with quarantine policy must still succeed
    p_late = _tx(
        "TX_B1_LATE_Q",
        account_id="ACCT_B1_HIST",
        timestamp="2025-07-02T09:00:00Z",
        use_persistent_history=True,
        late_event_policy="quarantine",
    )
    r_late = tc.post("/v1/score", json=p_late)
    assert r_late.status_code == 200
    assert _count_rows(db_url)["predictions"] == 2
