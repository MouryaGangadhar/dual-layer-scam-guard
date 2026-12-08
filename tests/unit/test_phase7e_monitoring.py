"""Unit tests for Phase 7E data quality, BH-FDR, sparse categories, 7-state engine, alerts, and feedback bias."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from scam_guard.data.generate_data import generate_chronological_transactions
from scam_guard.monitoring.alerts import acknowledge_alert, list_alerts, sync_monitoring_alerts
from scam_guard.monitoring.db import FeedbackRecord, PredictionLog, dispose_engines, get_session, init_db
from scam_guard.monitoring.drift_job import (
    benjamini_hochberg_adjust,
    evaluate_drift_dataframes,
    evaluate_verified_performance,
)
from scam_guard.monitoring.quality import evaluate_data_quality


def test_data_quality_anomaly_triggers_investigation_not_retrain() -> None:
    df = generate_chronological_transactions(n_rows=400, target_fraud_rate=0.012, random_state=12)
    ref = df.iloc[:200].copy()
    cur = df.iloc[200:].copy()
    # Corrupt data: negative amounts + missing categories + unseen OOV
    cur.iloc[:20, cur.columns.get_loc("amount")] = -500.0
    cur.iloc[:25, cur.columns.get_loc("channel")] = "UNKNOWN_CORRUPT_CHANNEL"

    qual = evaluate_data_quality(cur, reference_df=ref, duplicate_rate=0.06)
    assert qual["severity"] == "CRITICAL"

    res = evaluate_drift_dataframes(ref, cur, generate_html=False, duplicate_rate=0.06)
    assert res["status"] == "INVESTIGATION_REQUIRED"
    assert res["retraining_recommendation"]["recommended"] is False


def test_benjamini_hochberg_fdr_and_missingness_drift() -> None:
    raw = [0.001, 0.04, 0.045, 0.40, 0.80]
    adj = benjamini_hochberg_adjust(raw)
    assert adj[0] == 0.005
    assert all(adj[i] <= adj[i + 1] + 1e-12 for i in range(len(adj) - 1))

    df = generate_chronological_transactions(n_rows=600, target_fraud_rate=0.012, random_state=7)
    ref = df.iloc[:300].copy()
    cur = df.iloc[300:].copy()
    # Missingness shift of 15% on two monitored features -> 2/9 >= 0.15 drift share
    cur.loc[cur.index[:45], "avg_amount_30d"] = np.nan
    cur.loc[cur.index[:45], "seconds_since_last_tx"] = np.nan

    res = evaluate_drift_dataframes(ref, cur, generate_html=False)
    assert "avg_amount_30d" in res["details"]["missingness_drifted_features"]
    assert "seconds_since_last_tx" in res["details"]["missingness_drifted_features"]
    assert res["dataset_drift_detected"] is True


def test_seven_state_transitions_and_retrain_recommendation() -> None:
    df = generate_chronological_transactions(n_rows=600, target_fraud_rate=0.012, random_state=19)
    ref = df.iloc[:300].copy()
    cur = df.iloc[300:].copy()
    cur["amount"] = cur["amount"] * 5.0
    cur["channel"] = "WALLET"
    cur["merchant_category"] = "jewelry"

    # Verified performance degraded -> triggers PERFORMANCE_DEGRADED (without drift) or RETRAIN_RECOMMENDED (with drift)
    in_dist_cur = df.iloc[300:].copy()
    res_perf = evaluate_drift_dataframes(
        ref,
        in_dist_cur,
        generate_html=False,
        verified_performance={"degraded": True, "degradation_reasons": ["Recall dropped to 0.25"]},
    )
    assert res_perf["status"] == "PERFORMANCE_DEGRADED"

    res_retrain = evaluate_drift_dataframes(
        ref,
        cur,
        generate_html=False,
        verified_performance={"degraded": True, "degradation_reasons": ["Recall dropped to 0.25"]},
    )
    assert res_retrain["status"] == "RETRAIN_RECOMMENDED"
    assert res_retrain["retraining_recommendation"]["recommended"] is True
    assert res_retrain["retraining_recommendation"]["auto_retrain_enabled"] is False


def test_alert_deduplication_cooldown_ack_and_recovery(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'alerts.db').as_posix()}"
    init_db(db_url)

    sig = {
        "data_drift": {
            "triggered": True,
            "alert_type": "data_drift",
            "severity": "WARNING",
            "title": "Drift",
            "explanation": {"message": "amount drifted"},
        }
    }
    first = sync_monitoring_alerts(sig, cooldown_minutes=15, database_url=db_url)
    assert len(first["created_alert_ids"]) == 1

    second = sync_monitoring_alerts(sig, cooldown_minutes=15, database_url=db_url)
    assert len(second["suppressed_alert_ids"]) == 1
    assert len(list_alerts(state="OPEN", database_url=db_url)) == 1

    alert_id = list_alerts(state="OPEN", database_url=db_url)[0]["id"]
    acked = acknowledge_alert(alert_id, actor="qa_ops", database_url=db_url)
    assert acked is not None and acked["state"] == "ACKNOWLEDGED"

    resolved = sync_monitoring_alerts({}, cooldown_minutes=15, database_url=db_url)
    assert len(resolved["resolved_alert_ids"]) == 1
    assert list_alerts(state="RESOLVED", database_url=db_url)[0]["state"] == "RESOLVED"
    dispose_engines()


def test_versioned_feedback_and_selection_bias_reporting(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'fb_perf.db').as_posix()}"
    init_db(db_url)
    now = datetime.now(timezone.utc).replace(tzinfo=None)

    with get_session(db_url) as s:
        for i in range(25):
            tx_id = f"TX_FB_{i}"
            s.add(
                PredictionLog(
                    transaction_id=tx_id,
                    account_id=f"ACC_{i}",
                    timestamp=now - timedelta(hours=30),
                    amount=5000.0,
                    channel="UPI",
                    merchant_category="transfers",
                    device_id="D1",
                    ip_country="IN",
                    avg_amount_30d=1000.0,
                    tx_count_10m=1,
                    tx_count_24h=2,
                    seconds_since_last_tx=100.0,
                    account_age_days=100.0,
                    is_new_device=0,
                    is_geo_jump=0,
                    xgb_probability=0.9,
                    xgb_risk_category="HIGH",
                    iso_anomaly_score=0.5,
                    xgb_flagged=True,
                    iso_flagged=False,
                    layer_disagreement=False,
                    quadrant="HIGH_XGB_LOW_ISO",
                    decision="HARD_BLOCK",
                    reason_summary="test",
                    top_risk_drivers_json="[]",
                    model_version="v1.0.0",
                    latency_ms=10.0,
                    traffic_mode="live",
                    scored_at=now - timedelta(hours=30),
                )
            )
        s.flush()
        for i in range(25):
            tx_id = f"TX_FB_{i}"
            # v1 unresolved, v2 resolved -> only latest confirmed label should count!
            s.add(
                FeedbackRecord(
                    transaction_id=tx_id,
                    feedback_version=1,
                    verified_status="PENDING_INVESTIGATION",
                    notes="triage",
                    submitted_by="analyst",
                )
            )
            s.add(
                FeedbackRecord(
                    transaction_id=tx_id,
                    feedback_version=2,
                    verified_status="CONFIRMED_LEGIT" if i < 20 else "CONFIRMED_FRAUD",
                    notes="resolved",
                    submitted_by="senior_analyst",
                )
            )

    perf = evaluate_verified_performance(
        database_url=db_url,
        min_confirmed_samples=20,
        min_confirmed_positives=5,
        min_precision=0.35,
    )
    assert perf["confirmed_count"] == 25
    assert perf["unresolved_count"] == 0
    assert perf["selection_bias_warning"] is True  # 100% from HARD_BLOCK
    assert perf["degraded"] is True  # precision = 5/25 = 0.20 < 0.35
    dispose_engines()
