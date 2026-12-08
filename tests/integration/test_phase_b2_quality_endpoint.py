"""Targeted integration test for Phase B2 quality endpoint device_id parity and metrics insufficient-evidence reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from scam_guard.config import get_settings
from scam_guard.monitoring.db import dispose_engines


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "phase_b2_api.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("SCAM_GUARD_REGISTRY_DIR", str(tmp_path / "isolated_reg"))
    get_settings.cache_clear()
    dispose_engines()

    from scam_guard.api.main import create_app

    app = create_app()
    with TestClient(app) as tc:
        yield tc
    dispose_engines()
    get_settings.cache_clear()


def _tx(tx_id: str, **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "transaction_id": tx_id,
        "account_id": f"ACCT_{tx_id}",
        "timestamp": "2025-07-02T12:00:00Z",
        "amount": 1850.0,
        "channel": "UPI",
        "merchant_category": "groceries",
        "device_id": "unknown",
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


def test_quality_endpoint_detects_missing_device_id_and_metrics_reports_insufficient_evidence(client: TestClient) -> None:
    for i in range(12):
        r = client.post("/v1/score", json=_tx(f"TX_B2_Q_{i}"))
        assert r.status_code == 200

    q = client.get("/v1/monitoring/quality?limit=50")
    assert q.status_code == 200
    qd = q.json()
    assert qd["status"] == "CRITICAL"
    assert qd["metrics"]["unknown_device_rate"] == 1.0
    assert any(f["code"] == "MISSING_DEVICE_METADATA_SPIKE" for f in qd["findings"])

    m = client.get("/v1/metrics")
    assert m.status_code == 200
    vp = m.json()["verified_feedback_performance"]
    assert vp["evaluation_status"] == "INSUFFICIENT_EVIDENCE"
    assert vp["sufficient_for_perf_gate"] is False
    assert vp["degraded"] is False
