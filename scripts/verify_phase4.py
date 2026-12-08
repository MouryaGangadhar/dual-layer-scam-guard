"""Phase 4 end-to-end verification script against a live local FastAPI server.

Uses a dedicated testing SQLite database (data/test_scam_guard.db) so any existing
data/scam_guard.db is untouched. Always terminates the temporary server on exit.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulator.replay import replay_mode


def wait_for_health(base_url: str, timeout_sec: float = 30.0) -> dict:
    deadline = time.time() + timeout_sec
    last_err = None
    while time.time() < deadline:
        try:
            resp = requests.get(f"{base_url}/v1/health", timeout=3)
            if resp.status_code == 200:
                return resp.json()
        except Exception as exc:
            last_err = exc
        time.sleep(0.5)
    raise RuntimeError(f"FastAPI test server failed to become healthy: {last_err}")


def main() -> None:
    root = ROOT
    port = 8011
    base_url = f"http://127.0.0.1:{port}"
    test_db_file = root / "data" / "test_scam_guard.db"
    test_db_file.unlink(missing_ok=True)
    test_db_url = "sqlite:///./data/test_scam_guard.db"

    env = os.environ.copy()
    env["DATABASE_URL"] = test_db_url
    env["PYTHONPATH"] = str(root)

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "scam_guard.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(root),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        health = wait_for_health(base_url)
        print("HEALTH:", health)
        assert health["status"] == "ok" and health["models_loaded"] is True

        # Wave 1: Normal traffic
        norm_sum = replay_mode("normal", count=60, api_base_url=base_url, seed=101)
        norm_drift = requests.post(f"{base_url}/v1/monitoring/drift/run", timeout=60).json()
        print("\n[Wave 1: normal]", norm_sum)
        print("[Wave 1 Drift]", {k: norm_drift[k] for k in ["status", "dataset_drift_detected", "drifted_features", "layer_disagreement_rate", "window_size"]})

        # Wave 2: Zero-day evasion traffic
        zd_sum = replay_mode("zero_day", count=80, api_base_url=base_url, seed=202)
        zd_drift = requests.post(f"{base_url}/v1/monitoring/drift/run", timeout=60).json()
        print("\n[Wave 2: zero_day]", zd_sum)
        print("[Wave 2 Drift]", {k: zd_drift[k] for k in ["status", "dataset_drift_detected", "drifted_features", "layer_disagreement_rate", "window_size"]})

        # Wave 3: Distribution shift traffic
        dr_sum = replay_mode("drift", count=180, api_base_url=base_url, seed=303)
        dr_drift = requests.post(f"{base_url}/v1/monitoring/drift/run", timeout=60).json()
        print("\n[Wave 3: drift]", dr_sum)
        print("[Wave 3 Drift]", {k: dr_drift[k] for k in ["status", "dataset_drift_detected", "drifted_features", "layer_disagreement_rate", "window_size", "report_html_path"]})

        assert norm_drift["status"] == "HEALTHY", f"Expected normal=HEALTHY, got {norm_drift}"
        assert zd_sum["decisions"].get("STEP_UP_AUTH", 0) > 0, f"Expected STEP_UP_AUTH in zero_day, got {zd_sum}"
        assert zd_sum["layer_disagreement_rate"] >= 0.50, f"Expected zero_day to spike disagreement, got {zd_sum}"
        assert zd_drift["layer_disagreement_rate"] >= 0.12, f"Expected post-zero_day disagreement >= 0.12, got {zd_drift}"
        assert dr_drift["dataset_drift_detected"] is True, f"Expected dataset_drift_detected=True, got {dr_drift}"
        assert dr_drift["status"] == "RETRAIN_REQUIRED", f"Expected RETRAIN_REQUIRED, got {dr_drift}"

        print("\nPHASE 4 VERIFICATION PASSED!")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
