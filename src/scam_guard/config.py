"""Central configuration loader for Dual-Layer Scam & Drift Guard."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


def get_project_root() -> Path:
    """Resolve the repository root directory on local disk."""
    env_root = os.getenv("SCAM_GUARD_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "sqlite:///./data/scam_guard_v7e.db"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"
    model_version: str = "v1.0.0"
    min_drift_window_rows: int = 50
    drift_poll_seconds: int = 30
    mlflow_tracking_uri: str = "http://127.0.0.1:5000"
    mlflow_experiment_name: str = "dual-layer-scam-guard"
    admin_api_key: str = "local-dev-admin-key"

    @property
    def root_dir(self) -> Path:
        return get_project_root()

    def resolve_path(self, relative_or_abs: str | Path) -> Path:
        path = Path(relative_or_abs)
        return path if path.is_absolute() else (self.root_dir / path).resolve()

    @property
    def resolved_database_url(self) -> str:
        """Ensure relative SQLite paths resolve inside the project workspace."""
        if self.database_url.startswith("sqlite:///./"):
            rel = self.database_url.removeprefix("sqlite:///./")
            db_path = (self.root_dir / rel).resolve()
            db_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{db_path.as_posix()}"
        return self.database_url


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def load_model_config() -> dict[str, Any]:
    return _load_yaml(get_project_root() / "config" / "model_config.yaml")


def load_drift_config() -> dict[str, Any]:
    return _load_yaml(get_project_root() / "config" / "drift_config.yaml")


def load_thresholds_config() -> dict[str, Any]:
    return _load_yaml(get_project_root() / "config" / "thresholds.yaml")
