"""Phase 5 verification: verify Streamlit Ops Console executes cleanly against FastAPI."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import requests
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def wait_for_health(base_url: str, timeout_sec: float = 30.0) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            r = requests.get(f"{base_url}/v1/health", timeout=3)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("FastAPI test server failed to start.")


def main() -> None:
    port = 8012
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["DATABASE_URL"] = "sqlite:///./data/test_scam_guard.db"
    env["PYTHONPATH"] = str(ROOT)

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
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        wait_for_health(base_url)
        os.environ["API_BASE_URL"] = base_url

        at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=30)
        at.run()
        assert not at.exception, f"Streamlit AppTest raised exception: {at.exception}"
        assert len(at.title) >= 1
        print("AppTest initial render OK | Title:", at.title[0].value)

        # Click 'Send Zero-Day Attack Wave' button in Chaos Simulator tab
        zd_btns = [b for b in at.button if "Zero-Day" in b.label]
        assert len(zd_btns) == 1, f"Expected Zero-Day button, found {[b.label for b in at.button]}"
        zd_btns[0].click().run()
        assert not at.exception, f"Exception after clicking Zero-Day simulator button: {at.exception}"

        # Click 'Run Drift Check Now' button
        drift_btns = [b for b in at.button if "Run Drift Check Now" in b.label]
        assert len(drift_btns) == 1
        drift_btns[0].click().run()
        assert not at.exception, f"Exception after clicking Run Drift Check Now: {at.exception}"

        print("PHASE 5 STREAMLIT OPS CONSOLE VERIFICATION PASSED!")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
