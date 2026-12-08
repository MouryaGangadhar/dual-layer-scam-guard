# GitHub Readiness Review

**Repository Root:** `D:\Dev\Projects\dual-layer-scam-guard`  
**Audit Date:** 2026-12-07  
**Status:** **READY FOR LOCAL `git init` & PRIVATE/PUBLIC PORTFOLIO PUSH (DO NOT INIT PARENT DIRECTORY)**

---

## 1. Repository Boundary Warning (Critical)

- `Test-Path .git` inside `D:\Dev\Projects\dual-layer-scam-guard` is `False` (no repository initialized inside the project folder yet, while an unrelated parent/sibling repository exists above `D:\Dev\Projects`).
- Always run `git init` **inside** `D:\Dev\Projects\dual-layer-scam-guard` so untracked sibling projects (`../football-heatmap`) are never included.

---

## 2. `.gitignore` Coverage Review

Reviewed [`.gitignore`](../.gitignore) against all workspace directories:

| Category | Workspace Contents | `.gitignore` Status | Outcome |
|---|---|---|---|
| Python & venv | `.venv/`, `__pycache__/`, `*.pyc`, `*.egg-info/` | Excluded | Safe |
| Test & cache files | `.pytest_cache/`, `.cache/` (`mlflow.db`, `mlartifacts`) | Excluded | Safe |
| Environment secrets | `.env` (not present locally; `.env.example` only) | Excluded | Safe |
| Local SQLite DBs | `data/*.db`, `*.db-wal`, `*.db-shm` (`scam_guard.db`, `scam_guard_v7e.db`, test DBs) | Excluded | Safe |
| Large raw & benchmark datasets (~1.88 GB) | `data/raw/` (PaySim ~493 MB, BAF ~1.36 GB, `transactions.parquet`), `data/processed/*.parquet`, `data/reference/*.parquet` | Excluded | Safe |
| Phase 7C/7D synthetic v2 datasets (~22.6 MB) | `data/synthetic_v2/` (`seed_101..606` parquets) | Excluded *(added `data/synthetic_v2/`)* | Safe |
| Binary models & registry state | `artifacts/*.joblib`, `artifacts/*.json`, `artifacts/*.png`, `artifacts/benchmarks/`, `artifacts/experiments/`, `artifacts/registry/` | Excluded | Safe |
| Generated reports & MLflow | `reports/*.html`, `reports/*.json`, `reports/phase7*/`, `mlruns/`, `mlartifacts/` | Excluded | Safe |

---

## 3. Credentials & Private Data Check

- **`.env.example`:** Uses safe placeholder strings (`CHANGE_ME_LOCAL_DEV_ADMIN_KEY`, `CHANGE_ME_DB_PASSWORD`). No live API keys or cloud credentials exist.
- **`src/scam_guard/config.py`:** Contains local-only default `admin_api_key = "local-dev-admin-key"` (intended strictly for local development and documented in `docs/security_and_limitations.md`). Should be overridden via `ADMIN_API_KEY` environment variable before any shared deployment.
- **PII / Private Data:** None. All transaction records (`v1` synthetic, `v2` causal synthetic, PaySim, Feedzai BAF anonymized public benchmark) are non-PII synthetic/public datasets.

---

## 4. Recommended GitHub Initialization Sequence (When Ready)

```powershell
cd D:\Dev\Projects\dual-layer-scam-guard
git init
git status --short  # Verify zero .db, .joblib, .parquet, .env, or .venv files appear
git add .
git commit -m "Initial portfolio release: Dual-Layer Scam & Drift Guard"
```
