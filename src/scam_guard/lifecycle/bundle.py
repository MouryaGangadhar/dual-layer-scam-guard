"""Immutable versioned model bundle packaging with SHA-256 checksums and provenance."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import json
import os
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scam_guard.features.transformer import FEATURE_NAMES
from scam_guard.inference.loader import (
    BundleCompatibilityError,
    BundleIntegrityError as BundleIntegrityError,
    sha256_file,
)


def collect_dependency_versions() -> dict[str, str]:
    """Capture installed runtime dependency versions for bundle provenance."""
    deps: dict[str, str] = {"python": platform.python_version()}
    for dist_name in ("numpy", "pandas", "scikit-learn", "xgboost", "shap", "joblib", "scipy", "evidently", "mlflow"):
        try:
            deps[dist_name] = str(importlib_metadata.version(dist_name))
        except Exception:
            deps[dist_name] = "unavailable"
    return deps


def resolve_git_commit(root_dir: Path) -> str:
    """Return current git HEAD commit hash if available, else 'unavailable'."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root_dir),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unavailable"


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically using temporary file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def create_immutable_bundle(
    bundles_root: Path,
    model_version: str,
    policy_name: str,
    policy_version: str,
    policy_params: dict[str, Any],
    xgb_raw_path: Path,
    xgb_calibrated_path: Path,
    anomaly_pipeline_path: Path | None,
    feature_names: list[str],
    feature_schema_version: str,
    xgb_threshold: float,
    iso_threshold: float,
    iso_score_low: float,
    iso_score_high: float,
    dataset_fingerprint: dict[str, Any],
    split_metadata: dict[str, Any],
    evaluation_metrics: dict[str, Any],
    known_limitations: list[str],
    root_dir: Path,
    learned_fusion_path: Path | None = None,
    evaluation_report_path: Path | None = None,
    status_label: str = "candidate",
    selected_anomaly_variant: str = "isolation_forest_with_pca",
    created_at: str | None = None,
) -> Path:
    """Package immutable model artifacts + complete manifest.json + SHA-256 checksums."""
    if list(feature_names) != list(FEATURE_NAMES):
        raise BundleCompatibilityError("Bundle feature_names must match canonical ordered FEATURE_NAMES.")

    bundle_dir = bundles_root / model_version
    if bundle_dir.exists() and (bundle_dir / "manifest.json").exists():
        raise FileExistsError(
            f"Immutable bundle '{model_version}' already exists at {bundle_dir}; refuse overwrite."
        )

    bundle_dir.mkdir(parents=True, exist_ok=True)
    artifacts_map: dict[str, str] = {}
    checksums: dict[str, str] = {}

    def _copy_art(role: str, src: Path | None, target_name: str) -> None:
        if src is None:
            return
        if not src.exists():
            raise FileNotFoundError(f"Source artifact for '{role}' not found: {src}")
        dst = bundle_dir / target_name
        shutil.copy2(src, dst)
        artifacts_map[role] = target_name
        checksums[target_name] = sha256_file(dst)

    _copy_art("supervised_raw", xgb_raw_path, "xgb_raw.joblib")
    _copy_art("probability_calibrator", xgb_calibrated_path, "xgb_calibrated.joblib")
    _copy_art("anomaly_pipeline", anomaly_pipeline_path, "anomaly_pipeline.joblib")
    _copy_art("learned_fusion", learned_fusion_path, "learned_fusion.joblib")
    _copy_art("evaluation_report", evaluation_report_path, "evaluation_report.json")

    manifest: dict[str, Any] = {
        "manifest_schema_version": "phase7f-bundle-v1",
        "status_label": status_label,
        "model_version": model_version,
        "policy_version": policy_version,
        "feature_schema_version": feature_schema_version,
        "feature_names": list(feature_names),
        "n_features": len(feature_names),
        "artifacts": artifacts_map,
        "artifact_checksums": checksums,
        "thresholds": {
            "xgb_threshold": float(xgb_threshold),
            "iso_threshold": float(iso_threshold),
            "manual_review_ratio": float(policy_params.get("manual_review_ratio", 0.70)),
        },
        "policy_config": {
            "policy_name": policy_name,
            "policy_version": policy_version,
            "threshold_config_version": policy_params.get("threshold_config_version", "thresholds-yaml-v1"),
            "selected_anomaly_variant": selected_anomaly_variant,
            "params": dict(policy_params),
        },
        "iso_normalization": {
            "score_low": float(iso_score_low),
            "score_high": float(iso_score_high),
        },
        "dataset_fingerprint": dict(dataset_fingerprint),
        "split_metadata": dict(split_metadata),
        "evaluation_metrics": dict(evaluation_metrics),
        "dependencies": collect_dependency_versions(),
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
        "git_commit": resolve_git_commit(root_dir),
        "known_limitations": list(known_limitations),
    }
    atomic_write_json(bundle_dir / "manifest.json", manifest)
    return bundle_dir
