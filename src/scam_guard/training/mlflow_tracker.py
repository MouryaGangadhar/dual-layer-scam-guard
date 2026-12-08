"""Local D-drive MLflow experiment tracking helper (works offline with zero external servers)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from scam_guard.config import get_project_root


def resolve_local_mlflow_uri(root_dir: Path | None = None) -> str:
    """Resolve D-drive local SQLite tracking URI for MLflow (no external server required)."""
    root = root_dir or get_project_root()
    env_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if env_uri.startswith("sqlite:") or env_uri.startswith("file:"):
        return env_uri
    cache_dir = (root / ".cache").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    db_path = cache_dir / "mlflow.db"
    return f"sqlite:///{db_path.as_posix()}"


def resolve_local_artifact_root(root_dir: Path | None = None) -> str:
    root = root_dir or get_project_root()
    art_dir = (root / ".cache" / "mlartifacts").resolve()
    art_dir.mkdir(parents=True, exist_ok=True)
    return art_dir.as_uri()


def log_bundle_to_mlflow(
    bundle_dir: Path,
    experiment_name: str = "dual-layer-scam-guard",
    plots: list[Path] | None = None,
    tracking_uri: str | None = None,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Log a validated model bundle's provenance, metrics, and artifacts to local MLflow."""
    import mlflow

    uri = tracking_uri or resolve_local_mlflow_uri(root_dir)
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))

    mlflow.set_tracking_uri(uri)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        client.create_experiment(experiment_name, artifact_location=resolve_local_artifact_root(root_dir))
    mlflow.set_experiment(experiment_name)

    run_name = f"{manifest['model_version']}__{manifest['policy_config']['policy_name']}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "model_version": str(manifest["model_version"]),
                "policy_version": str(manifest["policy_version"]),
                "status_label": str(manifest.get("status_label", "candidate")),
                "git_commit": str(manifest.get("git_commit", "unavailable")),
            }
        )

        params: dict[str, Any] = {
            "model_version": manifest["model_version"],
            "policy_name": manifest["policy_config"]["policy_name"],
            "policy_version": manifest["policy_version"],
            "feature_schema_version": manifest["feature_schema_version"],
            "n_features": manifest["n_features"],
            "dataset_type": manifest["dataset_fingerprint"].get("dataset_type", "unknown"),
            "dataset_sha256": str(manifest["dataset_fingerprint"].get("raw_sha256", "synthetic"))[:16],
            "xgb_threshold": manifest["thresholds"]["xgb_threshold"],
            "iso_threshold": manifest["thresholds"]["iso_threshold"],
            "iso_score_low": manifest["iso_normalization"]["score_low"],
            "iso_score_high": manifest["iso_normalization"]["score_high"],
        }
        for pk, pv in manifest["policy_config"].get("params", {}).items():
            params[f"policy_{pk}"] = pv
        mlflow.log_params(params)

        metrics_to_log: dict[str, float] = {}
        ev = manifest.get("evaluation_metrics", {})
        summary = ev.get("summary")
        if isinstance(summary, dict):
            for k, v in summary.items():
                if isinstance(v, (int, float)) and v is not None:
                    metrics_to_log[str(k)] = float(v)
        else:
            xgb_test = ev.get("supervised_models", {}).get("xgboost_calibrated", {}).get("test", {})
            hyb_test = ev.get("hybrid_fusion", {}).get("test", {})
            for src in (xgb_test, hyb_test):
                for k, v in src.items():
                    if isinstance(v, (int, float)) and v is not None:
                        metrics_to_log[str(k)] = float(v)
        if metrics_to_log:
            mlflow.log_metrics(metrics_to_log)

        mlflow.log_artifact(str(bundle_dir / "manifest.json"), artifact_path="bundle")
        for rel in manifest.get("artifacts", {}).values():
            p = bundle_dir / rel
            if p.exists():
                mlflow.log_artifact(str(p), artifact_path="bundle")
        for plot in plots or []:
            if plot.exists():
                mlflow.log_artifact(str(plot), artifact_path="plots")

        return {
            "tracking_uri": uri,
            "experiment_id": run.info.experiment_id,
            "run_id": run.info.run_id,
            "run_name": run_name,
            "logged_metrics": metrics_to_log,
        }


def inspect_mlflow_run(run_id: str, tracking_uri: str | None = None, root_dir: Path | None = None) -> dict[str, Any]:
    """Retrieve and inspect an existing MLflow run cleanly."""
    import mlflow

    uri = tracking_uri or resolve_local_mlflow_uri(root_dir)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    top = [a.path for a in client.list_artifacts(run_id)]
    artifacts = list(top)
    if "bundle" in top:
        artifacts.extend(a.path for a in client.list_artifacts(run_id, path="bundle"))
    if "plots" in top:
        artifacts.extend(a.path for a in client.list_artifacts(run_id, path="plots"))
    return {
        "run_id": run.info.run_id,
        "experiment_id": run.info.experiment_id,
        "status": run.info.status,
        "params": dict(run.data.params),
        "metrics": dict(run.data.metrics),
        "tags": {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")},
        "artifact_paths": artifacts,
    }
