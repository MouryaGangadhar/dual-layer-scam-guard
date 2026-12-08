"""Phase 7E 12-Scenario Failure, Concurrency, Persistence & Monitoring Verification Script."""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scam_guard.config import get_settings
from scam_guard.data.generate_data import generate_chronological_transactions
from scam_guard.features.history_store import SQLiteTransactionHistoryStore
from scam_guard.monitoring.alerts import list_alerts, sync_monitoring_alerts
from scam_guard.monitoring.db import (
    AdminAuditEventRecord,
    FeedbackRecord,
    PredictionLog,
    TransactionHistoryRecord,
    TransactionRecord,
    dispose_engines,
    get_session,
    init_db,
)
from scam_guard.monitoring.drift_job import evaluate_drift_dataframes, evaluate_verified_performance


def _make_tx(
    tx_id: str,
    account_id: str,
    ts: datetime,
    amount: float = 1500.0,
    device_id: str = "DEV_SIM_1",
    ip_country: str = "IN",
    **kw: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "transaction_id": tx_id,
        "account_id": account_id,
        "timestamp": ts.isoformat(),
        "amount": amount,
        "channel": "UPI",
        "merchant_category": "groceries",
        "device_id": device_id,
        "ip_country": ip_country,
        "avg_amount_30d": 1500.0,
        "tx_count_10m": 0,
        "tx_count_24h": 1,
        "seconds_since_last_tx": 7200.0,
        "account_age_days": 300.0,
        "is_new_device": 0,
        "is_geo_jump": 0,
        "use_persistent_history": True,
    }
    payload.update(kw)
    return payload


def main() -> None:
    sim_db = ROOT / "data" / "test_phase7e_sim.db"
    if sim_db.exists():
        dispose_engines()
        sim_db.unlink()
    db_url = f"sqlite:///{sim_db.as_posix()}"
    os.environ["DATABASE_URL"] = db_url
    get_settings.cache_clear()
    dispose_engines()
    init_db(db_url)

    from scam_guard.api.main import create_app

    results: dict[str, Any] = {"database_path": str(sim_db), "scenarios": {}}
    ref_df = pd.read_parquet(ROOT / "data" / "reference" / "reference.parquet")
    sim_df = generate_chronological_transactions(n_rows=600, target_fraud_rate=0.012, random_state=707)
    base_ts = datetime(2025, 7, 15, 10, 0, 0, tzinfo=timezone.utc)

    with TestClient(create_app()) as tc:
        # 1. Persistent chronological history trajectory
        r1 = tc.post("/v1/score", json=_make_tx("SIM_S1_1", "ACC_SIM_1", base_ts, 1200.0))
        r2 = tc.post(
            "/v1/score",
            json=_make_tx(
                "SIM_S1_2",
                "ACC_SIM_1",
                base_ts + timedelta(minutes=3),
                1800.0,
                device_id="DEV_NEW",
                ip_country="SG",
            ),
        )
        d2 = tc.get("/v1/predictions/SIM_S1_2").json()["features"]
        results["scenarios"]["1_normal_persistent_history"] = {
            "passed": r1.status_code == 200 and r2.status_code == 200 and d2["tx_count_10m"] == 1 and d2["is_new_device"] == 1,
            "derived_features_step2": d2,
        }

        # 2. Zero-day attack wave -> layer disagreement alert
        cur_zero = sim_df.iloc[:200].copy()
        dis_flags = np.zeros(len(cur_zero), dtype=bool)
        dis_flags[:30] = True
        zero_res = evaluate_drift_dataframes(ref_df, cur_zero, disagreement_flags=dis_flags, generate_html=False)
        results["scenarios"]["2_zero_day_disagreement_alert"] = {
            "passed": zero_res["status"] == "DISAGREEMENT_ALERT",
            "status": zero_res["status"],
            "low_xgb_high_iso_rate": zero_res["layer_disagreement_rate"],
        }

        # 3. Macro covariate drift -> DATA_DRIFT_DETECTED (not blind retrain)
        cur_drift = sim_df.iloc[200:400].copy()
        cur_drift["amount"] = cur_drift["amount"] * 5.0
        cur_drift["channel"] = "WALLET"
        cur_drift["merchant_category"] = "jewelry"
        drift_res = evaluate_drift_dataframes(ref_df, cur_drift, generate_html=False)
        results["scenarios"]["3_macro_covariate_drift"] = {
            "passed": drift_res["status"] == "DATA_DRIFT_DETECTED" and not drift_res["retraining_recommendation"]["recommended"],
            "status": drift_res["status"],
            "drifted_features": drift_res["drifted_features"],
        }

        # 4. Data quality anomaly -> INVESTIGATION_REQUIRED
        cur_corrupt = sim_df.iloc[400:600].copy()
        cur_corrupt.iloc[:15, cur_corrupt.columns.get_loc("amount")] = -100.0
        cur_corrupt.iloc[:20, cur_corrupt.columns.get_loc("channel")] = "CORRUPT_OOV"
        qual_res = evaluate_drift_dataframes(ref_df, cur_corrupt, duplicate_rate=0.08, generate_html=False)
        results["scenarios"]["4_data_quality_investigation"] = {
            "passed": qual_res["status"] == "INVESTIGATION_REQUIRED" and not qual_res["retraining_recommendation"]["recommended"],
            "status": qual_res["status"],
            "quality_findings": qual_res["data_quality"].get("findings", []),
        }

        # 5. DB mid-write failure -> 503 + atomic rollback
        def _fail(*a: Any, **kw: Any) -> None:
            raise OperationalError("INSERT", {}, Exception("simulated outage"))

        with patch.object(SQLiteTransactionHistoryStore, "record_event_in_session", side_effect=_fail):
            r_fail = tc.post("/v1/score", json=_make_tx("SIM_S5_FAIL", "ACC_SIM_FAIL", base_ts))
        with get_session(db_url) as s:
            orphans = (
                s.query(TransactionRecord).filter(TransactionRecord.transaction_id == "SIM_S5_FAIL").count()
                + s.query(PredictionLog).filter(PredictionLog.transaction_id == "SIM_S5_FAIL").count()
                + s.query(TransactionHistoryRecord).filter(TransactionHistoryRecord.transaction_id == "SIM_S5_FAIL").count()
            )
        results["scenarios"]["5_db_failure_503_rollback"] = {
            "passed": r_fail.status_code == 503 and orphans == 0,
            "http_status": r_fail.status_code,
            "orphan_rows": orphans,
        }

        # 6. Idempotent retry replay
        p_idemp = _make_tx("SIM_S6_IDEMP", "ACC_SIM_6", base_ts, 2100.0)
        a1 = tc.post("/v1/score", json=p_idemp)
        a2 = tc.post("/v1/score", json=p_idemp)
        results["scenarios"]["6_idempotent_retry_replay"] = {
            "passed": a1.status_code == 200 and a2.status_code == 200 and a2.json()["idempotency_replayed"] is True,
            "first_replayed": a1.json()["idempotency_replayed"],
            "second_replayed": a2.json()["idempotency_replayed"],
        }

        # 7. Idempotency conflict -> 409
        p_conf = _make_tx("SIM_S6_IDEMP", "ACC_SIM_6", base_ts, 99999.0)
        rc = tc.post("/v1/score", json=p_conf)
        results["scenarios"]["7_idempotency_conflict_409"] = {
            "passed": rc.status_code == 409,
            "http_status": rc.status_code,
        }

        # 8. Concurrent duplicate storm -> 1 ledger row + 1 history row
        p_conc = _make_tx("SIM_S8_CONC", "ACC_SIM_8", base_ts, 3300.0)
        with ThreadPoolExecutor(max_workers=6) as pool:
            conc_resps = list(pool.map(lambda _: tc.post("/v1/score", json=p_conc), range(6)))
        with get_session(db_url) as s:
            c_tx = s.query(TransactionRecord).filter(TransactionRecord.transaction_id == "SIM_S8_CONC").count()
            c_hi = s.query(TransactionHistoryRecord).filter(TransactionHistoryRecord.transaction_id == "SIM_S8_CONC").count()
        results["scenarios"]["8_concurrent_duplicate_storm"] = {
            "passed": all(r.status_code == 200 for r in conc_resps) and c_tx == 1 and c_hi == 1,
            "responses": [r.status_code for r in conc_resps],
            "db_tx_rows": c_tx,
            "db_history_rows": c_hi,
        }

        # 9. Out-of-order rejection & quarantine
        r_late_rej = tc.post(
            "/v1/score",
            json=_make_tx("SIM_S9_REJ", "ACC_SIM_1", base_ts - timedelta(minutes=10), 500.0, late_event_policy="reject"),
        )
        r_late_q = tc.post(
            "/v1/score",
            json=_make_tx("SIM_S9_QUAR", "ACC_SIM_1", base_ts - timedelta(minutes=10), 500.0, late_event_policy="quarantine"),
        )
        results["scenarios"]["9_out_of_order_reject_and_quarantine"] = {
            "passed": r_late_rej.status_code == 422 and r_late_q.status_code == 200,
            "reject_status": r_late_rej.status_code,
            "quarantine_status": r_late_q.status_code,
        }

        # 10. Delayed versioned feedback & verified performance degradation
        admin_hdr = {"X-Admin-Key": os.getenv("ADMIN_API_KEY", "local-dev-admin-key")}
        fb_txs = []
        for idx in range(22):
            tid = f"SIM_S10_{idx}"
            tc.post(
                "/v1/score",
                json=_make_tx(
                    tid,
                    f"ACC_FB_{idx}",
                    base_ts - timedelta(hours=36),
                    amount=45000.0,
                    avg_amount_30d=1400.0,
                    tx_count_10m=8,
                    tx_count_24h=15,
                    seconds_since_last_tx=10.0,
                    account_age_days=8.0,
                    is_new_device=1,
                    is_geo_jump=1,
                    ip_country="NG",
                    merchant_category="transfers",
                    use_persistent_history=False,
                ),
            )
            tc.post("/v1/feedback", json={"transaction_id": tid, "verified_status": "PENDING_INVESTIGATION"})
            final_st = "CONFIRMED_FRAUD" if idx < 5 else "CONFIRMED_LEGIT"
            fb_r = tc.post("/v1/feedback", json={"transaction_id": tid, "verified_status": final_st})
            fb_txs.append(fb_r.json()["feedback_version"])

        perf = evaluate_verified_performance(database_url=db_url, min_confirmed_samples=20, min_confirmed_positives=5, min_precision=0.35)
        comb_res = evaluate_drift_dataframes(ref_df, cur_drift, verified_performance=perf, generate_html=False)
        results["scenarios"]["10_delayed_versioned_feedback_and_retrain_rec"] = {
            "passed": all(v == 2 for v in fb_txs) and perf["degraded"] and comb_res["status"] == "RETRAIN_RECOMMENDED",
            "verified_precision": perf["verified_precision"],
            "selection_bias_warning": perf["selection_bias_warning"],
            "combined_status": comb_res["status"],
            "auto_retrain_enabled": comb_res["retraining_recommendation"]["auto_retrain_enabled"],
        }

        # 11. Alert deduplication, cooldown, and recovery
        sig = {"data_drift": {"triggered": True, "alert_type": "data_drift", "severity": "WARNING", "title": "Sim Drift", "explanation": {"share": 0.35}}}
        a_open = sync_monitoring_alerts(sig, cooldown_minutes=15, database_url=db_url)
        a_sup = sync_monitoring_alerts(sig, cooldown_minutes=15, database_url=db_url)
        a_res = sync_monitoring_alerts({}, cooldown_minutes=15, database_url=db_url)
        results["scenarios"]["11_alert_dedup_cooldown_recovery"] = {
            "passed": len(a_open["created_alert_ids"]) == 1 and len(a_sup["suppressed_alert_ids"]) == 1 and len(a_res["resolved_alert_ids"]) == 1,
            "opened": a_open["created_alert_ids"],
            "suppressed": a_sup["suppressed_alert_ids"],
            "resolved": a_res["resolved_alert_ids"],
        }

        # Switch policy + shadow mode (audit logged)
        pol_r = tc.put(
            "/v1/admin/policy",
            headers=admin_hdr,
            json={"policy_name": "D_conservative_additive", "shadow_policy_name": "E_cost_sensitive"},
        )
        pol_ok = pol_r.status_code == 200

    # 12. Restart survival verification (new FastAPI instance & cleared DB pools)
    dispose_engines()
    with TestClient(create_app()) as tc2:
        r_after_restart = tc2.post(
            "/v1/score",
            json=_make_tx("SIM_S12_AFTER", "ACC_SIM_1", base_ts + timedelta(minutes=4), 1900.0, device_id="DEV_SIM_1"),
        )
        feat_after = tc2.get("/v1/predictions/SIM_S12_AFTER").json()["features"]
        with get_session(db_url) as s:
            audit_cnt = s.query(AdminAuditEventRecord).count()
        results["scenarios"]["12_restart_recovery_and_policy_audit"] = {
            "passed": pol_ok and r_after_restart.status_code == 200 and feat_after["tx_count_10m"] >= 2 and audit_cnt >= 1,
            "tx_count_10m_after_restart": feat_after["tx_count_10m"],
            "admin_audit_events": audit_cnt,
            "default_policy_after_restart": tc2.get("/v1/health").json()["active_policy_version"],
        }

    dispose_engines()
    all_passed = all(v["passed"] for v in results["scenarios"].values())
    results["all_12_scenarios_passed"] = all_passed
    out_path = ROOT / "reports" / "phase7e" / "simulation_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"all_12_scenarios_passed": all_passed, "summary": {k: v["passed"] for k, v in results["scenarios"].items()}}, indent=2))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
