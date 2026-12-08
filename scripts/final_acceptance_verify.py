"""Final Acceptance Verification: Task 2 read-only DB integrity + Task 3 13-step live E2E demonstration."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _inspect_db_readonly(rel_path: str) -> dict[str, Any]:
    """Read-only inspection of SQLite file without modifying bytes, WAL headers, or mtime."""
    db_path = ROOT / rel_path
    wal_path = ROOT / f"{rel_path}-wal"
    shm_path = ROOT / f"{rel_path}-shm"

    raw = db_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    # Header bytes 18-19 store SQLite file format write/read versions (1=legacy, 2=WAL)
    fmt_write_ver = raw[18] if len(raw) > 19 else None
    fmt_read_ver = raw[19] if len(raw) > 19 else None

    uri = f"file:{db_path.as_posix()}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        qc = con.execute("PRAGMA quick_check").fetchall()
        jm = con.execute("PRAGMA journal_mode").fetchall()
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        counts = {t: con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables}
        sample_extra: dict[str, Any] = {}
        if "model_registry" in tables:
            sample_extra["model_registry_rows"] = con.execute(
                "SELECT id, model_version, trained_at FROM model_registry ORDER BY id"
            ).fetchall()
        if "prediction_logs" in tables and counts.get("prediction_logs", 0) > 0:
            sample_extra["prediction_id_range"] = con.execute(
                "SELECT MIN(id), MAX(id), MIN(scored_at), MAX(scored_at) FROM prediction_logs"
            ).fetchall()
        if "drift_reports" in tables and counts.get("drift_reports", 0) > 0:
            sample_extra["drift_reports_rows"] = con.execute(
                "SELECT id, checked_at, status FROM drift_reports ORDER BY id"
            ).fetchall()
    finally:
        con.close()

    return {
        "path": rel_path,
        "size_bytes": len(raw),
        "sha256": sha,
        "header_write_ver": fmt_write_ver,
        "header_read_ver": fmt_read_ver,
        "wal_file_exists": wal_path.exists(),
        "shm_file_exists": shm_path.exists(),
        "quick_check": qc,
        "journal_mode": jm,
        "table_row_counts": counts,
        **sample_extra,
    }


def _tx(tx_id: str, account_id: str = "DEMO_ACC_1", ts: str = "2025-09-01T10:00:00Z", amount: float = 1650.0, **kw: Any) -> dict[str, Any]:
    d = {
        "transaction_id": tx_id,
        "account_id": account_id,
        "timestamp": ts,
        "amount": amount,
        "channel": "UPI",
        "merchant_category": "groceries",
        "device_id": "DEV_DEMO_1",
        "ip_country": "IN",
        "avg_amount_30d": 1500.0,
        "tx_count_10m": 0,
        "tx_count_24h": 1,
        "seconds_since_last_tx": 7200.0,
        "account_age_days": 380.0,
        "is_new_device": 0,
        "is_geo_jump": 0,
    }
    d.update(kw)
    return d


def _run_demo() -> dict[str, Any]:
    demo_db = ROOT / ".cache" / "final_demo.db"
    for ext in ("", "-wal", "-shm"):
        p = Path(str(demo_db) + ext)
        if p.exists():
            p.unlink()

    demo_reg = ROOT / ".cache" / "final_demo_registry"
    if demo_reg.exists():
        shutil.rmtree(demo_reg)
    shutil.copytree(ROOT / "artifacts" / "registry" / "bundles", demo_reg / "bundles")

    from scam_guard.lifecycle.registry import ModelLifecycleManager

    mgr = ModelLifecycleManager(registry_dir=demo_reg, root_dir=ROOT)
    mgr.ensure_initialized()
    mgr.register_candidate(demo_reg / "bundles" / "v2.0.0-conservative-d", actor="demo_setup")
    mgr.register_candidate(demo_reg / "bundles" / "v2.1.0-cost-e", actor="demo_setup")

    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{demo_db.as_posix()}"
    env["SCAM_GUARD_REGISTRY_DIR"] = str(demo_reg)
    env["ADMIN_API_KEY"] = "local-dev-admin-key"
    env["PYTHONPATH"] = str(ROOT / "src")
    env["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")

    api_port = 18010
    st_port = 18510
    api_url = f"http://127.0.0.1:{api_port}"
    st_url = f"http://127.0.0.1:{st_port}"

    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "scam_guard.api.main:app", "--host", "127.0.0.1", "--port", str(api_port), "--log-level", "warning"],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    st_proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "dashboard/app.py", f"--server.port={st_port}", "--server.headless=true"],
        cwd=str(ROOT),
        env={**env, "API_BASE_URL": api_url},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    steps: dict[str, Any] = {}
    admin_hdr = {"X-Admin-Key": "local-dev-admin-key"}
    try:
        # 1. FastAPI health & 2. Streamlit startup
        api_ok = st_ok = False
        health_body: dict[str, Any] = {}
        for _ in range(80):
            try:
                if not api_ok:
                    r = requests.get(f"{api_url}/v1/health", timeout=1.5)
                    if r.status_code == 200:
                        api_ok = True
                        health_body = r.json()
                if not st_ok:
                    rs = requests.get(f"{st_url}/_stcore/health", timeout=1.5)
                    if rs.status_code == 200:
                        st_ok = True
                if api_ok and st_ok:
                    break
            except Exception:
                pass
            time.sleep(0.25)

        steps["1_fastapi_health"] = {"passed": api_ok and health_body.get("active_model_version") == "v1.0.0", "body": health_body}
        steps["2_streamlit_health"] = {"passed": st_ok}

        # 3. Normal transaction + 5. SHAP explanation + 6. persistent logging
        norm_p = _tx("DEMO_NORM_1", amount=1450.0)
        r_norm = requests.post(f"{api_url}/v1/score", json=norm_p, timeout=10)
        d_norm = r_norm.json()
        steps["3_normal_scoring"] = {"passed": r_norm.status_code == 200 and d_norm["decision"] == "APPROVE", "decision": d_norm["decision"], "xgb_prob": d_norm["scores"]["xgb_probability"]}

        # 4. Suspicious transaction
        susp_p = _tx(
            "DEMO_SUSP_1",
            amount=48000.0,
            avg_amount_30d=1200.0,
            tx_count_10m=8,
            tx_count_24h=15,
            seconds_since_last_tx=15.0,
            account_age_days=10.0,
            is_new_device=1,
            is_geo_jump=1,
            ip_country="NG",
            merchant_category="transfers",
        )
        r_susp = requests.post(f"{api_url}/v1/score", json=susp_p, timeout=10)
        d_susp = r_susp.json()
        steps["4_suspicious_scoring"] = {"passed": r_susp.status_code == 200 and d_susp["decision"] == "HARD_BLOCK", "decision": d_susp["decision"], "xgb_prob": d_susp["scores"]["xgb_probability"]}
        steps["5_shap_explanations"] = {"passed": len(d_susp.get("top_risk_drivers", [])) == 3, "top_drivers": d_susp.get("top_risk_drivers", [])}

        r_det = requests.get(f"{api_url}/v1/predictions/DEMO_SUSP_1", timeout=10)
        steps["6_persistent_logging"] = {"passed": r_det.status_code == 200 and r_det.json()["prediction"]["transaction_id"] == "DEMO_SUSP_1"}

        # 7. Duplicate transaction idempotency
        r_dup = requests.post(f"{api_url}/v1/score", json=norm_p, timeout=10)
        r_conf = requests.post(f"{api_url}/v1/score", json=_tx("DEMO_NORM_1", amount=99999.0), timeout=10)
        steps["7_duplicate_idempotency"] = {
            "passed": r_dup.status_code == 200 and r_dup.json()["idempotency_replayed"] is True and r_conf.status_code == 409,
            "replay_flag": r_dup.json()["idempotency_replayed"],
            "conflict_status": r_conf.status_code,
        }

        # 8. Feedback submission
        r_fb = requests.post(
            f"{api_url}/v1/feedback",
            json={"transaction_id": "DEMO_SUSP_1", "verified_status": "CONFIRMED_FRAUD", "notes": "Acceptance demo", "submitted_by": "qa"},
            timeout=10,
        )
        steps["8_feedback_submission"] = {"passed": r_fb.status_code == 201 and r_fb.json()["verified_status"] == "CONFIRMED_FRAUD", "feedback_version": r_fb.json()["feedback_version"]}

        # 9. Drift monitoring & alert generation (send 55 drift wave tx via /v1/simulate then /v1/monitoring/drift/run)
        r_sim = requests.post(f"{api_url}/v1/simulate", json={"mode": "drift", "count": 55}, timeout=30)
        r_drift = requests.post(f"{api_url}/v1/monitoring/drift/run", timeout=60)
        r_alerts = requests.get(f"{api_url}/v1/monitoring/alerts", timeout=10)
        dr_body = r_drift.json()
        steps["9_drift_and_alerts"] = {
            "passed": r_sim.status_code == 200 and r_drift.status_code == 200 and dr_body["status"] != "HEALTHY" and len(r_alerts.json()) >= 1,
            "drift_status": dr_body["status"],
            "drifted_features": dr_body["drifted_features"],
            "alerts_count": len(r_alerts.json()),
        }

        # 10. Candidate D activation, scoring, and rollback
        p_d = requests.post(f"{api_url}/v1/admin/models/promote", headers=admin_hdr, json={"candidate_version": "v2.0.0-conservative-d", "approval_reason": "demo_d"}, timeout=10)
        s_d = requests.post(f"{api_url}/v1/score", json=_tx("DEMO_CAND_D_1", amount=2500.0), timeout=10).json()
        rb_d = requests.post(f"{api_url}/v1/admin/models/rollback", headers=admin_hdr, json={"target_version": "v1.0.0", "reason": "demo_d_rb"}, timeout=10)
        steps["10_candidate_d_activate_score_rollback"] = {
            "passed": p_d.status_code == 200 and s_d["model_version"] == "v2.0.0-conservative-d" and s_d["policy_version"].startswith("D_conservative_additive") and rb_d.json()["active_champion_version"] == "v1.0.0",
            "scored_version": s_d["model_version"],
            "policy_version": s_d["policy_version"],
            "restored_champion": rb_d.json()["active_champion_version"],
        }

        # 11. Candidate E activation, scoring, and rollback
        p_e = requests.post(f"{api_url}/v1/admin/models/promote", headers=admin_hdr, json={"candidate_version": "v2.1.0-cost-e", "approval_reason": "demo_e"}, timeout=10)
        s_e = requests.post(f"{api_url}/v1/score", json=_tx("DEMO_CAND_E_1", amount=2500.0), timeout=10).json()
        rb_e = requests.post(f"{api_url}/v1/admin/models/rollback", headers=admin_hdr, json={"target_version": "v1.0.0", "reason": "demo_e_rb"}, timeout=10)
        steps["11_candidate_e_activate_score_rollback"] = {
            "passed": p_e.status_code == 200 and s_e["model_version"] == "v2.1.0-cost-e" and s_e["policy_version"].startswith("E_cost_sensitive") and rb_e.json()["active_champion_version"] == "v1.0.0",
            "scored_version": s_e["model_version"],
            "policy_version": s_e["policy_version"],
            "restored_champion": rb_e.json()["active_champion_version"],
        }

        # 12. Champion-Challenger shadow scoring (on restored v1.0.0 + shadow v2.0.0-conservative-d)
        sh_set = requests.put(f"{api_url}/v1/admin/models/shadow", headers=admin_hdr, json={"challenger_version": "v2.0.0-conservative-d"}, timeout=10)
        s_sh = requests.post(f"{api_url}/v1/score", json=_tx("DEMO_SHADOW_1", amount=2200.0), timeout=10).json()
        sh_clr = requests.put(f"{api_url}/v1/admin/models/shadow", headers=admin_hdr, json={"challenger_version": None}, timeout=10)
        steps["12_shadow_scoring"] = {
            "passed": sh_set.status_code == 200 and s_sh["model_version"] == "v1.0.0" and s_sh["shadow_model_version"] == "v2.0.0-conservative-d" and s_sh["shadow_decision"] is not None and sh_clr.status_code == 200,
            "champion_version": s_sh["model_version"],
            "shadow_model_version": s_sh["shadow_model_version"],
            "shadow_decision": s_sh["shadow_decision"],
        }
    finally:
        # 13. Clean shutdown of all demonstration services
        api_proc.terminate()
        st_proc.terminate()
        try:
            api_exit = api_proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            api_proc.kill()
            api_exit = api_proc.wait(timeout=3)
        try:
            st_exit = st_proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            st_proc.kill()
            st_exit = st_proc.wait(timeout=3)

    steps["13_clean_shutdown"] = {
        "passed": api_proc.poll() is not None and st_proc.poll() is not None,
        "api_returncode": api_exit,
        "streamlit_returncode": st_exit,
    }
    return {"all_13_steps_passed": all(v["passed"] for v in steps.values()), "steps": steps}


def main() -> None:
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task2_readonly_database_inspection": {
            "scam_guard_db": _inspect_db_readonly("data/scam_guard.db"),
            "scam_guard_v7e_db": _inspect_db_readonly("data/scam_guard_v7e.db"),
        },
        "task3_end_to_end_demonstration": _run_demo(),
    }
    out_path = ROOT / "reports" / "phase7f" / "final_acceptance_verification.json"
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(
        json.dumps(
            {
                "db_scam_guard_counts": report["task2_readonly_database_inspection"]["scam_guard_db"]["table_row_counts"],
                "db_scam_guard_v7e_counts": report["task2_readonly_database_inspection"]["scam_guard_v7e_db"]["table_row_counts"],
                "all_13_demo_steps_passed": report["task3_end_to_end_demonstration"]["all_13_steps_passed"],
                "step_summary": {k: v["passed"] for k, v in report["task3_end_to_end_demonstration"]["steps"].items()},
            },
            indent=2,
        )
    )
    if not report["task3_end_to_end_demonstration"]["all_13_steps_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
