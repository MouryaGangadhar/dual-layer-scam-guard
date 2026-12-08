"""Targeted unit tests for essential Task 2 fixes: mature-cohort coverage, insufficient-evidence gating, and device_id quality consistency."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from scam_guard.monitoring.db import FeedbackRecord, PredictionLog, dispose_engines, get_session, init_db
from scam_guard.monitoring.drift_job import evaluate_verified_performance, run_drift_analysis


def _make_pred(
    tx_id: str,
    acct_id: str,
    scored_at: datetime,
    device_id: str = "DEV_1",
    decision: str = "APPROVE",
) -> PredictionLog:
    return PredictionLog(
        transaction_id=tx_id,
        account_id=acct_id,
        timestamp=scored_at.replace(tzinfo=None),
        event_timestamp=scored_at,
        amount=1200.0,
        channel="UPI",
        merchant_category="groceries",
        device_id=device_id,
        ip_country="IN",
        avg_amount_30d=1100.0,
        tx_count_10m=0,
        tx_count_24h=2,
        seconds_since_last_tx=3600.0,
        account_age_days=250.0,
        is_new_device=0,
        is_geo_jump=0,
        xgb_probability=0.05,
        xgb_risk_category="LOW",
        iso_anomaly_score=0.15,
        xgb_flagged=False,
        iso_flagged=False,
        layer_disagreement=False,
        quadrant="LOW_XGB_LOW_ISO",
        decision=decision,
        reason_summary="test",
        top_risk_drivers_json="[]",
        model_version="v1.0.0",
        latency_ms=4.0,
        traffic_mode="live",
        scored_at=scored_at,
    )


def test_mature_cohort_coverage_excludes_immature_feedback_and_reports_insufficient_evidence(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'b2_cov.db').as_posix()}"
    init_db(db_url)
    now = datetime.now(timezone.utc)
    mature_ts = now - timedelta(hours=48)
    immature_ts = now - timedelta(hours=1)

    with get_session(db_url) as s:
        # 4 mature predictions: only 1 has confirmed feedback
        for i in range(4):
            tx_id = f"TX_MAT_{i}"
            s.add(_make_pred(tx_id, f"ACC_M_{i}", mature_ts, decision="HARD_BLOCK" if i == 0 else "APPROVE"))
        # 4 immature predictions: 3 have confirmed feedback (must NOT inflate mature coverage!)
        for i in range(4):
            tx_id = f"TX_IMM_{i}"
            s.add(_make_pred(tx_id, f"ACC_I_{i}", immature_ts))
        s.flush()

        s.add(FeedbackRecord(transaction_id="TX_MAT_0", feedback_version=1, verified_status="CONFIRMED_FRAUD"))
        for i in range(3):
            s.add(FeedbackRecord(transaction_id=f"TX_IMM_{i}", feedback_version=1, verified_status="CONFIRMED_LEGIT"))

    perf = evaluate_verified_performance(
        database_url=db_url,
        min_confirmed_samples=20,
        min_confirmed_positives=5,
        maturity_hours=24,
    )
    assert perf["total_predictions"] == 8
    assert perf["mature_predictions"] == 4
    assert perf["confirmed_count"] == 4
    assert perf["mature_confirmed_count"] == 1
    assert perf["mature_cohort_coverage_rate"] == 0.25
    assert perf["label_coverage_rate"] == 0.5
    assert perf["sufficient_for_perf_gate"] is False
    assert perf["evaluated"] is False
    assert perf["degraded"] is False
    assert perf["evaluation_status"] == "INSUFFICIENT_EVIDENCE"
    assert len(perf["insufficient_evidence_reasons"]) == 2
    dispose_engines()


def test_run_drift_analysis_includes_device_id_for_data_quality(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'b2_dev.db').as_posix()}"
    init_db(db_url)
    now = datetime(2025, 8, 1, 10, 0, 0, tzinfo=timezone.utc)

    with get_session(db_url) as s:
        for i in range(60):
            s.add(_make_pred(f"TX_DEV_{i}", f"ACC_DEV_{i}", now + timedelta(seconds=i), device_id="unknown"))

    report = run_drift_analysis(min_window_rows=50, max_window_rows=60, database_url=db_url, generate_html=False)
    dq = report["data_quality"]
    assert dq["status"] == "CRITICAL"
    assert dq["severity"] == "CRITICAL"
    assert dq["metrics"]["unknown_device_rate"] == 1.0
    assert any(f["code"] == "MISSING_DEVICE_METADATA_SPIKE" for f in dq["findings"])
    dispose_engines()
