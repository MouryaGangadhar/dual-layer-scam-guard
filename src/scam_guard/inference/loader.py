"""Model and metadata artifact loader with Phase 7F manifest & checksum verification."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from scam_guard.config import get_settings, load_model_config
from scam_guard.features.transformer import FEATURE_NAMES, FeatureTransformer, load_feature_metadata


class BundleIntegrityError(ValueError):
    """Raised when a model bundle manifest is missing, malformed, or fails SHA-256 verification."""


class BundleCompatibilityError(ValueError):
    """Raised when a model bundle feature schema or dimensionality is incompatible."""


@dataclass
class ModelBundle:
    """Loaded inference models, transformer, thresholds, policy config, and metadata."""

    model_version: str
    raw_xgb: Any
    calibrated_xgb: Any
    anomaly_pipeline: Any
    transformer: FeatureTransformer
    feature_names: list[str]
    xgb_threshold: float
    iso_threshold: float
    iso_score_low: float
    iso_score_high: float
    metadata: dict[str, Any]
    evaluation_report: dict[str, Any]
    policy_name: str = "C_original_four_quadrant"
    policy_version: str = "C_original_four_quadrant:v1.0"
    policy_params: dict[str, Any] | None = None
    learned_fusion: Any = None
    manifest: dict[str, Any] | None = None


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for an artifact file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_relative_artifact(bundle_dir: Path, rel_path: str, expected_sha256: str) -> Path:
    if not rel_path or Path(rel_path).is_absolute() or ".." in Path(rel_path).parts:
        raise BundleIntegrityError(f"Unsafe artifact path in bundle manifest: '{rel_path}'")
    target = (bundle_dir / rel_path).resolve()
    try:
        target.relative_to(bundle_dir.resolve())
    except ValueError as exc:
        raise BundleIntegrityError(f"Artifact path escapes bundle directory: '{rel_path}'") from exc
    if not target.exists():
        raise BundleIntegrityError(f"Missing bundle artifact: '{rel_path}'")
    actual = sha256_file(target)
    if actual != expected_sha256:
        raise BundleIntegrityError(
            f"SHA-256 mismatch for '{rel_path}': expected {expected_sha256}, got {actual}"
        )
    return target


def load_validated_bundle(
    bundle_dir: Path,
    expected_feature_names: list[str] | None = None,
    verify_checksums: bool = True,
) -> ModelBundle:
    """Validate immutable bundle manifest, schema compatibility, and SHA-256 checksums before joblib.load."""
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.exists():
        raise BundleIntegrityError(f"Bundle manifest.json not found in {bundle_dir}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BundleIntegrityError(f"Malformed manifest.json in {bundle_dir}: {exc}") from exc

    required_keys = {
        "model_version",
        "policy_version",
        "feature_schema_version",
        "feature_names",
        "n_features",
        "artifacts",
        "artifact_checksums",
        "thresholds",
        "policy_config",
        "iso_normalization",
        "dataset_fingerprint",
        "split_metadata",
        "evaluation_metrics",
        "dependencies",
        "created_at",
        "git_commit",
        "known_limitations",
    }
    missing = sorted(required_keys - set(manifest.keys()))
    if missing:
        raise BundleIntegrityError(f"Bundle manifest missing required fields: {missing}")

    feat_names = list(manifest["feature_names"])
    if int(manifest["n_features"]) != len(feat_names):
        raise BundleCompatibilityError(
            f"Manifest n_features={manifest['n_features']} does not match len(feature_names)={len(feat_names)}."
        )
    expected_cols = list(expected_feature_names or FEATURE_NAMES)
    if feat_names != expected_cols:
        raise BundleCompatibilityError(
            f"Incompatible ordered feature schema in bundle '{manifest['model_version']}'."
        )

    art_map = dict(manifest["artifacts"])
    checksums = dict(manifest["artifact_checksums"])
    for role in ("supervised_raw", "probability_calibrator"):
        if role not in art_map:
            raise BundleIntegrityError(f"Bundle manifest missing required artifact role '{role}'.")

    verified_paths: dict[str, Path] = {}
    for role, rel_name in art_map.items():
        if not rel_name:
            continue
        if verify_checksums:
            expected_hash = checksums.get(rel_name)
            if not expected_hash:
                raise BundleIntegrityError(f"Missing SHA-256 checksum for artifact '{rel_name}'.")
            verified_paths[role] = _verify_relative_artifact(bundle_dir, rel_name, expected_hash)
        else:
            p = (bundle_dir / rel_name).resolve()
            if not p.exists():
                raise BundleIntegrityError(f"Missing bundle artifact: '{rel_name}'")
            verified_paths[role] = p

    raw_xgb = joblib.load(verified_paths["supervised_raw"])
    calibrated_xgb = joblib.load(verified_paths["probability_calibrator"])
    anomaly_pipeline = (
        joblib.load(verified_paths["anomaly_pipeline"])
        if "anomaly_pipeline" in verified_paths
        else None
    )
    learned_fusion = (
        joblib.load(verified_paths["learned_fusion"])
        if "learned_fusion" in verified_paths
        else None
    )

    eval_report = dict(manifest.get("evaluation_metrics", {}))
    if "evaluation_report" in verified_paths:
        eval_report = json.loads(verified_paths["evaluation_report"].read_text(encoding="utf-8"))

    thrs = manifest["thresholds"]
    iso_norm = manifest["iso_normalization"]
    pol_cfg = manifest["policy_config"]

    return ModelBundle(
        model_version=str(manifest["model_version"]),
        raw_xgb=raw_xgb,
        calibrated_xgb=calibrated_xgb,
        anomaly_pipeline=anomaly_pipeline,
        transformer=FeatureTransformer(),
        feature_names=feat_names,
        xgb_threshold=float(thrs["xgb_threshold"]),
        iso_threshold=float(thrs["iso_threshold"]),
        iso_score_low=float(iso_norm["score_low"]),
        iso_score_high=float(iso_norm["score_high"]),
        metadata={
            "model_version": manifest["model_version"],
            "trained_at": manifest["created_at"],
            "dataset_type": manifest["dataset_fingerprint"].get("dataset_type", "synthetic_upi"),
            "feature_schema_version": manifest["feature_schema_version"],
            "feature_names": feat_names,
            "n_features": len(feat_names),
            "xgb_threshold": float(thrs["xgb_threshold"]),
            "iso_threshold": float(thrs["iso_threshold"]),
            "iso_score_low": float(iso_norm["score_low"]),
            "iso_score_high": float(iso_norm["score_high"]),
            "selected_anomaly_variant": pol_cfg.get("selected_anomaly_variant", "isolation_forest_with_pca"),
            "known_limitations": manifest["known_limitations"],
            "git_commit": manifest["git_commit"],
        },
        evaluation_report=eval_report,
        policy_name=str(pol_cfg.get("policy_name", "C_original_four_quadrant")),
        policy_version=str(manifest["policy_version"]),
        policy_params=dict(pol_cfg.get("params", {})),
        learned_fusion=learned_fusion,
        manifest=manifest,
    )


def load_model_bundle(
    artifacts_dir: Path | None = None,
    expected_feature_names: list[str] | None = None,
) -> ModelBundle:
    """Load active validated registry bundle if present, else fallback to root artifacts/."""
    settings = get_settings()
    model_cfg = load_model_config()
    art_dir = artifacts_dir or settings.resolve_path(model_cfg["artifacts"]["dir"])

    if (art_dir / "manifest.json").exists():
        return load_validated_bundle(art_dir, expected_feature_names=expected_feature_names)

    # Check if an explicitly promoted/active registry state exists
    if artifacts_dir is None:
        import os

        env_reg = os.getenv("SCAM_GUARD_REGISTRY_DIR")
        reg_dir = Path(env_reg) if env_reg else (art_dir / "registry")
        reg_state_path = reg_dir / "registry_state.json"
        if reg_state_path.exists():
            state = json.loads(reg_state_path.read_text(encoding="utf-8"))
            active_ver = state.get("active_champion_version")
            if active_ver:
                entry = state.get("models", {}).get(str(active_ver), {})
                bundle_dir = Path(entry["bundle_path"]) if "bundle_path" in entry else (reg_dir / "bundles" / str(active_ver))
                if not bundle_dir.exists():
                    bundle_dir = reg_dir / "bundles" / str(active_ver)
                if (bundle_dir / "manifest.json").exists():
                    return load_validated_bundle(bundle_dir, expected_feature_names=expected_feature_names)

    required_files = [
        art_dir / "xgb_raw.joblib",
        art_dir / "xgb_calibrated.joblib",
        art_dir / "anomaly_pipeline.joblib",
        art_dir / "feature_metadata.json",
    ]
    missing = [str(p) for p in required_files if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Trained model artifacts are missing: "
            f"{missing}. Run `python -m scam_guard.training.run_pipeline` first."
        )

    metadata = load_feature_metadata(art_dir / "feature_metadata.json")
    feat_names = list(metadata["feature_names"])
    expected_cols = list(expected_feature_names or FEATURE_NAMES)
    if feat_names != expected_cols:
        raise BundleCompatibilityError(
            f"Incompatible feature schema in {art_dir / 'feature_metadata.json'}."
        )

    raw_xgb = joblib.load(art_dir / "xgb_raw.joblib")
    calibrated_xgb = joblib.load(art_dir / "xgb_calibrated.joblib")
    anomaly_pipeline = joblib.load(art_dir / "anomaly_pipeline.joblib")

    eval_path = art_dir / "evaluation_report.json"
    eval_report: dict[str, Any] = {}
    if eval_path.exists():
        with eval_path.open("r", encoding="utf-8") as fh:
            eval_report = json.load(fh)

    return ModelBundle(
        model_version=str(metadata["model_version"]),
        raw_xgb=raw_xgb,
        calibrated_xgb=calibrated_xgb,
        anomaly_pipeline=anomaly_pipeline,
        transformer=FeatureTransformer(),
        feature_names=feat_names,
        xgb_threshold=float(metadata["xgb_threshold"]),
        iso_threshold=float(metadata["iso_threshold"]),
        iso_score_low=float(metadata["iso_score_low"]),
        iso_score_high=float(metadata["iso_score_high"]),
        metadata=metadata,
        evaluation_report=eval_report,
    )
