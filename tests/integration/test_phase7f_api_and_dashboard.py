"""Integration tests for Phase 7F lifecycle endpoints, shadow challenger isolation, batch limits, auth, and Streamlit AppTest."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from scam_guard.config import get_project_root, get_settings
from scam_guard.monitoring.db import PredictionLog, TransactionHistoryRecord, TransactionRecord, dispose_engines, get_session


def _prepare_isolated_registry(reg_dir: Path) -> Any:
    """Provision isolated v1.0.0 + candidate test bundles from trained artifacts."""
    import json
    import shutil

    from scam_guard.features.transformer import FEATURE_NAMES
    from scam_guard.lifecycle.bundle import create_immutable_bundle
    from scam_guard.lifecycle.registry import ModelLifecycleManager

    root = get_project_root()
    host_bundles = root / "artifacts" / "registry" / "bundles"
    if host_bundles.exists():
        shutil.copytree(host_bundles, reg_dir / "bundles", dirs_exist_ok=True)

    mgr = ModelLifecycleManager(registry_dir=reg_dir, root_dir=root)
    mgr.ensure_initialized()

    art = root / "artifacts"
    meta = json.loads((art / "feature_metadata.json").read_text(encoding="utf-8"))
    eval_path = art / "evaluation_report.json"
    eval_rep = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}

    candidate_specs = [
        (
            "v2.0.0-conservative-d",
            "D_conservative_additive",
            "D_conservative_additive:p7d-frozen-v1",
            {
                "manual_review_ratio": 0.70,
                "iso_support_threshold": 0.62,
                "iso_extreme_threshold": 0.92,
                "mild_xgb_floor": 0.05,
            },
        ),
        (
            "v2.1.0-cost-e",
            "E_cost_sensitive",
            "E_cost_sensitive:p7d-frozen-v1",
            {
                "anomaly_uplift_scale": 0.06,
                "iso_support_threshold": 0.70,
                "min_block_prob_floor": 0.30,
                "max_manual_review_rate": 0.015,
                "max_false_block_budget": 0.02,
            },
        ),
    ]
    for ver, policy_name, policy_version, policy_params in candidate_specs:
        cand_dir = mgr.bundles_dir / ver
        if not (cand_dir / "manifest.json").exists():
            create_immutable_bundle(
                bundles_root=mgr.bundles_dir,
                model_version=ver,
                policy_name=policy_name,
                policy_version=policy_version,
                policy_params=policy_params,
                xgb_raw_path=art / "xgb_raw.joblib",
                xgb_calibrated_path=art / "xgb_calibrated.joblib",
                anomaly_pipeline_path=art / "anomaly_pipeline.joblib",
                evaluation_report_path=eval_path if eval_path.exists() else None,
                feature_names=list(FEATURE_NAMES),
                feature_schema_version="v1.0",
                xgb_threshold=float(meta["xgb_threshold"]),
                iso_threshold=float(meta["iso_threshold"]),
                iso_score_low=float(meta["iso_score_low"]),
                iso_score_high=float(meta["iso_score_high"]),
                dataset_fingerprint={"dataset_type": "synthetic_upi", "raw_sha256": "ci-fixture"},
                split_metadata=meta.get("split_counts", {"train": 31250, "val": 6250, "test": 12500}),
                evaluation_metrics=eval_rep or {"summary": {"strict_block_recall": 0.90}},
                known_limitations=["Isolated CI/test bundle built from trained artifacts"],
                root_dir=root,
                status_label="candidate",
            )
        mgr.register_candidate(cand_dir, actor="test_fixture")
    return mgr


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "phase7f_api_test.db"
    reg_dir = tmp_path / "registry"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("SCAM_GUARD_REGISTRY_DIR", str(reg_dir))
    get_settings.cache_clear()
    dispose_engines()

    _prepare_isolated_registry(reg_dir)

    from scam_guard.api.main import create_app

    app = create_app()
    with TestClient(app) as tc:
        yield tc, db_file
    dispose_engines()
    get_settings.cache_clear()


def _tx(tx_id: str, amount: float = 1850.0) -> dict[str, Any]:
    return {
        "transaction_id": tx_id,
        "account_id": f"ACC_7F_{tx_id}",
        "timestamp": "2025-07-02T10:15:00Z",
        "amount": amount,
        "channel": "UPI",
        "merchant_category": "groceries",
        "device_id": "DEV_7F_1",
        "ip_country": "IN",
        "avg_amount_30d": 1500.0,
        "tx_count_10m": 0,
        "tx_count_24h": 1,
        "seconds_since_last_tx": 7200.0,
        "account_age_days": 400.0,
        "is_new_device": 0,
        "is_geo_jump": 0,
    }


def test_lifecycle_endpoints_shadow_challenger_and_auth_enforcement(client) -> None:
    tc, db_file = client
    db_url = f"sqlite:///{db_file.as_posix()}"
    admin_hdr = {"X-Admin-Key": os.getenv("ADMIN_API_KEY", "local-dev-admin-key")}

    # 1. Listing & compare endpoints work; champion is v1.0.0
    m_list = tc.get("/v1/lifecycle/models")
    assert m_list.status_code == 200
    assert m_list.json()["active_champion_version"] == "v1.0.0"

    cmp_resp = tc.get("/v1/lifecycle/compare/v2.0.0-conservative-d")
    assert cmp_resp.status_code == 200
    assert cmp_resp.json()["candidate"]["model_version"] == "v2.0.0-conservative-d"

    # 2. Invalid admin credentials rejected across admin endpoints
    assert tc.put("/v1/admin/models/shadow", json={"challenger_version": "v2.0.0-conservative-d"}).status_code == 401
    assert tc.post("/v1/admin/models/promote", headers={"X-Admin-Key": "wrong"}, json={"candidate_version": "v2.0.0-conservative-d"}).status_code == 401
    assert tc.post("/v1/admin/models/rollback", json={"reason": "unauth"}).status_code == 401

    # 3. Enable shadow challenger v2.0.0-conservative-d -> scores returned without duplicate DB records
    sh = tc.put("/v1/admin/models/shadow", headers=admin_hdr, json={"challenger_version": "v2.0.0-conservative-d"})
    assert sh.status_code == 200
    assert sh.json()["shadow_challenger_version"] == "v2.0.0-conservative-d"

    scored = tc.post("/v1/score", json=_tx("TX_SHADOW_7F_1")).json()
    assert scored["model_version"] == "v1.0.0"
    assert scored["shadow_model_version"] == "v2.0.0-conservative-d"
    assert scored["shadow_decision"] in {"APPROVE", "STEP_UP_AUTH", "MANUAL_REVIEW", "HARD_BLOCK"}

    with get_session(db_url) as s:
        assert s.query(TransactionRecord).filter(TransactionRecord.transaction_id == "TX_SHADOW_7F_1").count() == 1
        assert s.query(PredictionLog).filter(PredictionLog.transaction_id == "TX_SHADOW_7F_1").count() == 1
        assert s.query(TransactionHistoryRecord).filter(TransactionHistoryRecord.transaction_id == "TX_SHADOW_7F_1").count() == 1

    # 4. Promote & rollback atomically
    prom = tc.post(
        "/v1/admin/models/promote",
        headers=admin_hdr,
        json={"candidate_version": "v2.0.0-conservative-d", "approval_reason": "integration_test"},
    )
    assert prom.status_code == 200
    assert prom.json()["active_champion_version"] == "v2.0.0-conservative-d"

    scored_v2 = tc.post("/v1/score", json=_tx("TX_PROM_7F_2")).json()
    assert scored_v2["model_version"] == "v2.0.0-conservative-d"
    assert scored_v2["policy_version"].startswith("D_conservative_additive")

    rb = tc.post("/v1/admin/models/rollback", headers=admin_hdr, json={"reason": "restore_default"})
    assert rb.status_code == 200
    assert rb.json()["active_champion_version"] == "v1.0.0"


def test_promoted_shadow_challenger_deactivates_self_shadow_and_persists_across_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scam_guard.api.main import create_app

    db_file = tmp_path / "promo_sync.db"
    reg_dir = tmp_path / "promo_reg"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("SCAM_GUARD_REGISTRY_DIR", str(reg_dir))
    get_settings.cache_clear()
    dispose_engines()

    _prepare_isolated_registry(reg_dir)

    admin_hdr = {"X-Admin-Key": os.getenv("ADMIN_API_KEY", "local-dev-admin-key")}
    app1 = create_app()
    with TestClient(app1) as tc1:
        # 1. Set v2.1.0-cost-e as shadow challenger while v1.0.0 is champion
        r_sh = tc1.put("/v1/admin/models/shadow", headers=admin_hdr, json={"challenger_version": "v2.1.0-cost-e"})
        assert r_sh.status_code == 200
        assert r_sh.json()["shadow_challenger_version"] == "v2.1.0-cost-e"

        s1 = tc1.post("/v1/score", json=_tx("PROMO_PRE_1")).json()
        assert s1["model_version"] == "v1.0.0"
        assert s1["shadow_model_version"] == "v2.1.0-cost-e"
        assert s1["shadow_decision"] is not None

        # 2. Promote the active shadow challenger (v2.1.0-cost-e)
        r_prom = tc1.post(
            "/v1/admin/models/promote",
            headers=admin_hdr,
            json={"candidate_version": "v2.1.0-cost-e", "approval_reason": "promote_shadow_regression"},
        )
        assert r_prom.status_code == 200
        prom_body = r_prom.json()
        assert prom_body["active_champion_version"] == "v2.1.0-cost-e"
        assert prom_body["active_policy_name"] == "E_cost_sensitive"
        assert prom_body["shadow_challenger_version"] is None
        assert prom_body["rollback_available"] is True

        # Engine shadow_bundle must be cleared immediately (no duplicate inference)
        assert app1.state.engine.shadow_bundle is None

        # 3. Post-promotion fresh score MUST NOT self-shadow
        s2 = tc1.post("/v1/score", json=_tx("PROMOTION_TEST_001")).json()
        assert s2["model_version"] == "v2.1.0-cost-e"
        assert s2["policy_version"] == "E_cost_sensitive:p7d-frozen-v1"
        assert s2["shadow_decision"] is None
        assert s2["shadow_model_version"] is None
        assert s2["idempotency_replayed"] is False

        # 4. Self-shadowing the active champion explicitly must be rejected cleanly
        r_self = tc1.put("/v1/admin/models/shadow", headers=admin_hdr, json={"challenger_version": "v2.1.0-cost-e"})
        assert r_self.status_code == 400

    # 5. Restart app and verify persisted state + scoring consistency
    dispose_engines()
    app2 = create_app()
    with TestClient(app2) as tc2:
        assert app2.state.engine.bundle.model_version == "v2.1.0-cost-e"
        assert app2.state.engine.shadow_bundle is None
        s3 = tc2.post("/v1/score", json=_tx("PROMOTION_TEST_RESTART")).json()
        assert s3["model_version"] == "v2.1.0-cost-e"
        assert s3["shadow_decision"] is None
        assert s3["shadow_model_version"] is None

        # 6. Enable a different shadow challenger (v2.0.0-conservative-d) then verify rollback & restart shadow sync
        assert tc2.put("/v1/admin/models/shadow", headers=admin_hdr, json={"challenger_version": "v2.0.0-conservative-d"}).status_code == 200
        r_rb = tc2.post("/v1/admin/models/rollback", headers=admin_hdr, json={"target_version": "v1.0.0", "reason": "rollback_after_test"})
        assert r_rb.status_code == 200
        assert r_rb.json()["active_champion_version"] == "v1.0.0"

    # Restart with active shadow v2.0.0-conservative-d still configured -> restored cleanly
    dispose_engines()
    app3 = create_app()
    with TestClient(app3) as tc3:
        assert app3.state.engine.bundle.model_version == "v1.0.0"
        assert app3.state.engine.shadow_bundle is not None
        assert app3.state.engine.shadow_bundle.model_version == "v2.0.0-conservative-d"
        s4 = tc3.post("/v1/score", json=_tx("ROLLBACK_SHADOW_CHECK")).json()
        assert s4["model_version"] == "v1.0.0"
        assert s4["shadow_model_version"] == "v2.0.0-conservative-d"

    # Verify history & logs remained intact across restarts
    db_url = f"sqlite:///{db_file.as_posix()}"
    with get_session(db_url) as s:
        assert s.query(PredictionLog).count() == 4
        assert s.query(TransactionHistoryRecord).count() == 4
    dispose_engines()
    get_settings.cache_clear()


def test_batch_size_limit_exceeded_returns_422(client) -> None:
    tc, _ = client
    oversized = [_tx(f"TX_OVR_{i}") for i in range(501)]
    r = tc.post("/v1/score/batch", json={"transactions": oversized})
    assert r.status_code == 422


def test_streamlit_dashboard_apptest_renders_with_mocked_api(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest
    import requests as req_mod

    root = get_project_root()

    class _FakeResp:
        def __init__(self, payload: Any) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._payload

    eval_rep = {}
    ev_path = root / "artifacts" / "evaluation_report.json"
    if ev_path.exists():
        import json as _json
        eval_rep = _json.loads(ev_path.read_text(encoding="utf-8"))

    def _fake_get(url: str, params: Any = None, timeout: int = 15) -> _FakeResp:
        if url.endswith("/v1/health"):
            return _FakeResp({"status": "ok", "active_model_version": "v1.0.0", "active_policy_version": "C_original_four_quadrant:v1.0"})
        if url.endswith("/v1/metrics"):
            return _FakeResp({
                "live_operations": {"total_scored": 2, "avg_latency_ms": 11.4, "decision_counts": {"APPROVE": 2}, "quadrant_counts": {"LOW_XGB_LOW_ISO": 2}, "active_policy": {"policy_version": "C_original_four_quadrant:v1.0"}},
                "verified_feedback_performance": {"confirmed_count": 0, "selection_bias_warning": False},
                "evaluation_report": eval_rep,
            })
        if url.endswith("/v1/monitoring/drift/latest"):
            return _FakeResp({"status": "HEALTHY", "window_size": 50, "drifted_features_count": 0, "total_monitored_features": 9, "layer_disagreement_rate": 0.0, "data_quality": {"severity": "NONE"}, "retraining_recommendation": {"recommended": False}, "details": {"features": {}}})
        if "/v1/predictions/recent" in url:
            return _FakeResp([])
        if url.endswith("/v1/monitoring/drift/history"):
            return _FakeResp([])
        if url.endswith("/v1/monitoring/alerts"):
            return _FakeResp([])
        if url.endswith("/v1/models"):
            return _FakeResp({"active_thresholds": {"xgb_threshold": 0.7955}, "active_policy": {"policy_version": "C_original_four_quadrant:v1.0"}, "active_metadata": {"model_version": "v1.0.0"}})
        if url.endswith("/v1/lifecycle/models"):
            return _FakeResp({"active_champion_version": "v1.0.0", "shadow_challenger_version": None, "models": []})
        return _FakeResp({})

    monkeypatch.setattr(req_mod, "get", _fake_get)
    at = AppTest.from_file(str(root / "dashboard" / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1
