"""Integration tests for FastAPI endpoints, strict Pydantic validation, scoring, and DB persistence."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scam_guard.config import get_settings


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_scam_guard.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("SCAM_GUARD_REGISTRY_DIR", str(tmp_path / "isolated_registry"))
    get_settings.cache_clear()

    from scam_guard.api.main import create_app
    from scam_guard.monitoring.db import _ENGINE_CACHE

    _ENGINE_CACHE.clear()
    app = create_app()
    with TestClient(app) as tc:
        yield tc
    _ENGINE_CACHE.clear()
    get_settings.cache_clear()


def _sample_tx(tx_id: str = "TX_TEST_001") -> dict:
    return {
        "transaction_id": tx_id,
        "account_id": "ACCT_00042",
        "timestamp": "2025-07-01T14:22:00",
        "amount": 1850.0,
        "channel": "UPI",
        "merchant_category": "groceries",
        "device_id": "DEV_0042",
        "ip_country": "IN",
        "avg_amount_30d": 1600.0,
        "tx_count_10m": 0,
        "tx_count_24h": 2,
        "seconds_since_last_tx": 7200.0,
        "account_age_days": 450.0,
        "is_new_device": 0,
        "is_geo_jump": 0,
    }


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["models_loaded"] is True
    assert data["db_connected"] is True
    assert data["active_model_version"] == "v1.0.0"


def test_score_normal_and_high_risk_transactions_and_db_logging(client: TestClient) -> None:
    # 1. Normal legitimate transaction
    r1 = client.post("/v1/score", json=_sample_tx("TX_TEST_NORM_1"))
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["decision"] == "APPROVE"
    assert d1["quadrant"] == "LOW_XGB_LOW_ISO"
    assert len(d1["top_risk_drivers"]) == 3

    # 2. High-risk known scam signature
    fraud_tx = _sample_tx("TX_TEST_FRAUD_1")
    fraud_tx.update(
        {
            "amount": 42000.0,
            "avg_amount_30d": 1400.0,
            "tx_count_10m": 8,
            "tx_count_24h": 15,
            "seconds_since_last_tx": 15.0,
            "account_age_days": 10.0,
            "is_new_device": 1,
            "is_geo_jump": 1,
            "ip_country": "NG",
            "merchant_category": "transfers",
        }
    )
    r2 = client.post("/v1/score", json=fraud_tx)
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["decision"] == "HARD_BLOCK"
    assert d2["scores"]["xgb_flagged"] is True

    # 3. Verify background DB persistence + detail lookup
    rec = client.get("/v1/predictions/recent?limit=10")
    assert rec.status_code == 200
    ids = [item["transaction_id"] for item in rec.json()]
    assert "TX_TEST_NORM_1" in ids
    assert "TX_TEST_FRAUD_1" in ids

    det = client.get("/v1/predictions/TX_TEST_FRAUD_1")
    assert det.status_code == 200
    assert det.json()["prediction"]["decision"] == "HARD_BLOCK"

    # 4. Feedback submission
    fb = client.post(
        "/v1/feedback",
        json={
            "transaction_id": "TX_TEST_FRAUD_1",
            "verified_status": "CONFIRMED_FRAUD",
            "notes": "Verified account takeover during integration test",
            "submitted_by": "qa_analyst",
        },
    )
    assert fb.status_code == 201
    assert fb.json()["verified_status"] == "CONFIRMED_FRAUD"


def test_strict_schema_rejects_extra_fields_and_invalid_amount(client: TestClient) -> None:
    bad_extra = _sample_tx("TX_BAD_1")
    bad_extra["unexpected_field"] = 123
    assert client.post("/v1/score", json=bad_extra).status_code == 422

    bad_amt = _sample_tx("TX_BAD_2")
    bad_amt["amount"] = -10.0
    assert client.post("/v1/score", json=bad_amt).status_code == 422


def test_admin_threshold_update_requires_auth(client: TestClient) -> None:
    unauth = client.put("/v1/admin/thresholds", json={"xgb_threshold": 0.70})
    assert unauth.status_code == 401

    auth = client.put(
        "/v1/admin/thresholds",
        headers={"X-Admin-Key": os.getenv("ADMIN_API_KEY", "local-dev-admin-key")},
        json={"xgb_threshold": 0.70},
    )
    assert auth.status_code == 200
    assert auth.json()["xgb_threshold"] == 0.70
