"""Unit tests for Phase 7F immutable bundles, checksum validation, schema compatibility, and lifecycle management."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scam_guard.config import get_project_root
from scam_guard.features.transformer import FEATURE_NAMES
from scam_guard.inference.loader import (
    BundleCompatibilityError,
    BundleIntegrityError,
    load_validated_bundle,
)
from scam_guard.lifecycle.bundle import create_immutable_bundle
from scam_guard.lifecycle.registry import ModelLifecycleManager


def _copy_test_bundle(tmp_path: Path, version: str = "v1.0.0-copy", policy: str = "D_conservative_additive") -> Path:
    root = get_project_root()
    art = root / "artifacts"
    bundles_dir = tmp_path / "bundles"
    meta = json.loads((art / "feature_metadata.json").read_text(encoding="utf-8"))
    return create_immutable_bundle(
        bundles_root=bundles_dir,
        model_version=version,
        policy_name=policy,
        policy_version=f"{policy}:test-v1",
        policy_params={"manual_review_ratio": 0.70},
        xgb_raw_path=art / "xgb_raw.joblib",
        xgb_calibrated_path=art / "xgb_calibrated.joblib",
        anomaly_pipeline_path=art / "anomaly_pipeline.joblib",
        feature_names=list(FEATURE_NAMES),
        feature_schema_version="v1.0",
        xgb_threshold=float(meta["xgb_threshold"]),
        iso_threshold=float(meta["iso_threshold"]),
        iso_score_low=float(meta["iso_score_low"]),
        iso_score_high=float(meta["iso_score_high"]),
        dataset_fingerprint={"dataset_type": "synthetic_upi", "raw_sha256": "test-fp"},
        split_metadata={"train": 31250, "val": 6250, "test": 12500},
        evaluation_metrics={"summary": {"strict_block_recall": 0.90}},
        known_limitations=["Test bundle only"],
        root_dir=root,
    )


def test_corrupted_bundle_artifact_rejected_before_deserialization(tmp_path: Path) -> None:
    bdir = _copy_test_bundle(tmp_path, "v9.9.1-corrupt")
    # Corrupt one byte inside xgb_calibrated.joblib AFTER bundle creation
    cal_file = bdir / "xgb_calibrated.joblib"
    raw_bytes = bytearray(cal_file.read_bytes())
    raw_bytes[-1] ^= 0xFF
    cal_file.write_bytes(bytes(raw_bytes))

    with pytest.raises(BundleIntegrityError, match="SHA-256 mismatch"):
        load_validated_bundle(bdir, verify_checksums=True)


def test_incompatible_feature_schema_and_path_traversal_rejected(tmp_path: Path) -> None:
    bdir = _copy_test_bundle(tmp_path, "v9.9.2-bad-schema")
    mpath = bdir / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))

    # Swap first two features -> must raise BundleCompatibilityError
    bad_feats = list(manifest["feature_names"])
    bad_feats[0], bad_feats[1] = bad_feats[1], bad_feats[0]
    manifest["feature_names"] = bad_feats
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(BundleCompatibilityError, match="Incompatible ordered feature schema"):
        load_validated_bundle(bdir, verify_checksums=True)

    # Restore features, test missing required manifest field
    manifest["feature_names"] = list(FEATURE_NAMES)
    del manifest["git_commit"]
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(BundleIntegrityError, match="missing required fields"):
        load_validated_bundle(bdir, verify_checksums=True)


def test_lifecycle_register_compare_atomic_promote_and_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scam_guard.config import get_settings
    from scam_guard.monitoring.db import dispose_engines, init_db

    test_db = f"sqlite:///{(tmp_path / 'lifecycle_unit.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", test_db)
    get_settings.cache_clear()
    dispose_engines()
    init_db(test_db)

    root = get_project_root()
    reg_dir = tmp_path / "registry"
    mgr = ModelLifecycleManager(registry_dir=reg_dir, root_dir=root)
    state = mgr.ensure_initialized()
    assert state["active_champion_version"] == "v1.0.0"

    cand_dir = _copy_test_bundle(tmp_path, "v2.9.0-cand", policy="D_conservative_additive")
    reg_info = mgr.register_candidate(cand_dir, actor="qa_admin")
    assert reg_info["registry_entry"]["status"] == "candidate"

    cmp_res = mgr.compare_with_champion("v2.9.0-cand")
    assert cmp_res["champion"]["model_version"] == "v1.0.0"
    assert cmp_res["candidate"]["model_version"] == "v2.9.0-cand"

    # Promote atomically -> rollback_history recorded, no leftover .tmp files
    prom = mgr.promote_candidate("v2.9.0-cand", actor="qa_admin", approval_reason="qa_approved")
    assert prom["active_champion_version"] == "v2.9.0-cand"
    assert prom["active_policy_name"] == "D_conservative_additive"
    assert prom["rollback_available"] is True
    assert not (reg_dir / "registry_state.json.tmp").exists()

    # Rollback to v1.0.0
    rb = mgr.rollback_to_previous(actor="qa_admin", reason="qa_rollback")
    assert rb["active_champion_version"] == "v1.0.0"
    assert rb["active_policy_version"] == "C_original_four_quadrant:v1.0"
    dispose_engines()
    get_settings.cache_clear()


def test_engine_promotion_clears_self_shadow_and_prevents_duplicate_inference(tmp_path: Path) -> None:
    from scam_guard.inference.engine import DualLayerInferenceEngine
    from scam_guard.inference.loader import load_validated_bundle

    root = get_project_root()
    v1_dir = root / "artifacts" / "registry" / "bundles" / "v1.0.0"
    if not (v1_dir / "manifest.json").exists():
        mgr = ModelLifecycleManager(registry_dir=tmp_path / "reg_v1", root_dir=root)
        mgr.ensure_initialized()
        v1_dir = mgr.bundles_dir / "v1.0.0"
    v2_dir = root / "artifacts" / "registry" / "bundles" / "v2.1.0-cost-e"
    if not (v2_dir / "manifest.json").exists():
        v2_dir = _copy_test_bundle(tmp_path, "v2.1.0-cost-e", policy="E_cost_sensitive")
    b1 = load_validated_bundle(v1_dir)
    b2 = load_validated_bundle(v2_dir)

    engine = DualLayerInferenceEngine(b1, shadow_bundle=b2)
    sample = {
        "transaction_id": "UNIT_SELF_SHADOW_1",
        "account_id": "ACC_U_1",
        "timestamp": "2025-07-02T10:15:00Z",
        "amount": 1500.0,
        "channel": "UPI",
        "merchant_category": "groceries",
        "device_id": "DEV_U_1",
        "ip_country": "IN",
        "avg_amount_30d": 1500.0,
        "tx_count_10m": 0,
        "tx_count_24h": 1,
        "seconds_since_last_tx": 7200.0,
        "account_age_days": 300.0,
        "is_new_device": 0,
        "is_geo_jump": 0,
    }
    before = engine.score_transaction(sample)
    assert before["model_version"] == "v1.0.0"
    assert before["shadow_model_version"] == "v2.1.0-cost-e"

    # Reload with promoted v2.1.0-cost-e (without explicit shadow_bundle arg) must auto-clear matching shadow
    engine.reload_bundle(b2)
    assert engine.shadow_bundle is None

    after = engine.score_transaction(sample)
    assert after["model_version"] == "v2.1.0-cost-e"
    assert after["shadow_decision"] is None
    assert after["shadow_model_version"] is None

    # Attempting to set active champion as shadow programmatically raises ValueError
    with pytest.raises(ValueError, match="own shadow challenger"):
        engine.set_shadow_bundle(b2)
