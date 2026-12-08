# Deployment Guide (Local Windows & Docker Compose)

## Local Windows Deployment (Verified)

Local execution uses the D-drive Python 3.12 virtual environment (`.venv`), SQLite WAL persistence (`data/scam_guard_v7e.db`), and local D-drive MLflow SQLite store (`.cache/mlflow.db`).

### 1. Environment Configuration
Copy `.env.example` to `.env` and replace `ADMIN_API_KEY` with a strong random value:
```powershell
Copy-Item .env.example .env
```

### 2. Launch Services (Three PowerShell Terminals on D Drive)
Terminal 1 — FastAPI Inference & Lifecycle API:
```powershell
cd D:\Dev\Projects\dual-layer-scam-guard
.\.venv\Scripts\Activate.ps1
uvicorn scam_guard.api.main:app --host 127.0.0.1 --port 8000
```
Terminal 2 — Streamlit Operations Console:
```powershell
cd D:\Dev\Projects\dual-layer-scam-guard
.\.venv\Scripts\Activate.ps1
streamlit run dashboard/app.py --server.port 8501
```
Terminal 3 — Optional Scheduled Drift Worker:
```powershell
cd D:\Dev\Projects\dual-layer-scam-guard
.\.venv\Scripts\Activate.ps1
python -m scam_guard.monitoring.worker
```

## Docker & Compose Configuration Audit (Not Executed Locally)

### Environment Blocker Status
- Checking `docker --version` on this host returned **`DOCKER_NOT_FOUND`**. Docker Desktop / WSL2 is **not installed**, so container builds and `docker compose up` runtime checks are **honestly reported as Not Verified**.
- **C-Drive Storage Warning**: Installing Docker Desktop on Windows places its WSL2 virtual disk (`ext4.vhdx`) on `C:` by default and pulling `postgres:16-alpine`, `ghcr.io/mlflow/mlflow:v2.19.0`, plus building three `python:3.12-slim` service images consumes roughly **2.0–3.0 GB** of image/layer storage. Before installing Docker Desktop, configure its disk image location to `D:\Docker\data` if `C:` space is constrained.

### Static Hardening Applied to `compose.yaml` and `docker/`
- Fixed `docker/Dockerfile.api`, `Dockerfile.dashboard`, and `Dockerfile.worker` to copy `README.md` alongside `pyproject.toml`, set `PYTHONPATH=/app/src`, `STOPSIGNAL SIGTERM`, and graceful shutdown timeouts (`--timeout-graceful-shutdown 15`).
- Hardened `compose.yaml`: bound host ports strictly to `127.0.0.1`, added `./data:/app/data` and `./.cache/mlruns:/app/.cache/mlruns` mounts, added Python `urllib` healthchecks across Postgres, MLflow, API, and Dashboard, and enforced `service_healthy` startup ordering.

### Manual Docker Compose Execution Commands (For Environments With Docker Installed)
```powershell
docker compose config
docker compose build
docker compose up -d
# Verify services:
Invoke-RestMethod http://127.0.0.1:8000/v1/health
# Shutdown cleanly:
docker compose down
```
