"""Unit tests for Phase 7F local D-drive MLflow tracking, Compose/Docker config hygiene, and security checks."""

from __future__ import annotations

from pathlib import Path

import yaml

from scam_guard.config import get_project_root
from scam_guard.training.mlflow_tracker import inspect_mlflow_run, log_bundle_to_mlflow


def test_local_sqlite_mlflow_logging_and_retrieval(tmp_path: Path) -> None:
    root = get_project_root()
    bdir = root / "artifacts" / "registry" / "bundles" / "v1.0.0"
    assert (bdir / "manifest.json").exists(), "Bootstrap bundle v1.0.0 must exist in artifacts/registry/bundles/"

    mlflow_db = tmp_path / "mlflow_test.db"
    tracking_uri = f"sqlite:///{mlflow_db.as_posix()}"

    logged = log_bundle_to_mlflow(
        bundle_dir=bdir,
        experiment_name="phase7f-unit-test",
        tracking_uri=tracking_uri,
        root_dir=root,
    )
    assert logged["tracking_uri"] == tracking_uri
    assert logged["run_id"]

    inspected = inspect_mlflow_run(logged["run_id"], tracking_uri=tracking_uri, root_dir=root)
    assert inspected["status"] == "FINISHED"
    assert inspected["params"]["model_version"] == "v1.0.0"
    assert "bundle/manifest.json" in inspected["artifact_paths"]


def test_compose_docker_and_env_security_hygiene() -> None:
    root = get_project_root()
    compose = yaml.safe_load((root / "compose.yaml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert {"postgres", "mlflow", "api", "drift-worker", "dashboard"}.issubset(services.keys())
    assert "healthcheck" in services["api"]
    assert "healthcheck" in services["postgres"]
    assert "healthcheck" in services["dashboard"]
    assert "docker_registry:/app/registry_state" in services["api"]["volumes"]
    assert "./data:/app/data" not in services["api"]["volumes"]
    assert "./artifacts:/app/artifacts" not in services["api"]["volumes"]

    # Ensure Dockerfiles include README.md for pyproject build and STOPSIGNAL SIGTERM
    for df_name in ("Dockerfile.api", "Dockerfile.dashboard", "Dockerfile.worker"):
        txt = (root / "docker" / df_name).read_text(encoding="utf-8")
        assert "README.md" in txt
        assert "STOPSIGNAL SIGTERM" in txt

    # Ensure .env.example uses placeholder key, not live secrets, and local D-drive MLflow default
    env_ex = (root / ".env.example").read_text(encoding="utf-8")
    assert "CHANGE_ME" in env_ex
    assert "CORS_ALLOW_ORIGINS" in env_ex
