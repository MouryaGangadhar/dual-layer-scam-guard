"""Phase A (Priority 1) regression tests for monitoring window independence, sustained critical drift, config-driven alerts, and schema migration."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scam_guard.config import load_drift_config
from scam_guard.data.generate_data import generate_chronological_transactions
from scam_guard.monitoring.alerts import acknowledge_alert, list_alerts
from scam_guard.monitoring.db import (
    DriftReportRecord,
    PredictionLog,
    dispose_engines,
    get_session,
    init_db,
)
from scam_guard.monitoring.drift_job import (
    _build_active_signals,
    evaluate_drift_dataframes,
    run_drift_analysis,
)


_REF_CACHE: pd.DataFrame | None = None


def _get_ref() -> pd.DataFrame:
    global _REF_CACHE
    if _REF_CACHE is None:
        from scam_guard.config import get_project_root

        _REF_CACHE = pd.read_parquet(get_project_root() / "data" / "reference" / "reference.parquet")
    return _REF_CACHE


def _insert_predictions(
    db_url: str,
    count: int,
    start_idx: int = 0,
    drifted: bool = True,
    disagreement: bool = False,
    warning_only_drift: bool = False,
) -> None:
    ref = _get_ref()
    now = datetime(2025, 8, 1, 10, 0, 0, tzinfo=timezone.utc)
    with get_session(db_url) as s:
        for i in range(start_idx, start_idx + count):
            src = ref.iloc[i % len(ref)]
            amt = float(src["amount"])
            avg_amt = float(src["avg_amount_30d"])
            ch = str(src["channel"])
            mc = str(src["merchant_category"])
            ip_c = str(src["ip_country"])
            tx10 = int(src["tx_count_10m"])
            tx24 = int(src["tx_count_24h"])
            sec_last = float(src["seconds_since_last_tx"])
            age = float(src["account_age_days"])

            if drifted and warning_only_drift:
                # Shift only 2 features out of 9 (2/9 = 0.2222 -> >= 0.15 warning, < 0.30 critical)
                amt = amt * 6.0 + 5000.0
                avg_amt = avg_amt * 5.0 + 4000.0
            elif drifted:
                # Shift >= 5 features (critical >= 0.30)
                amt = amt * 6.0 + 5000.0
                avg_amt = avg_amt * 5.0 + 4000.0
                tx24 = tx24 + 20
                ch = "WALLET"
                mc = "jewelry"

            s.add(
                PredictionLog(
                    transaction_id=f"TX_PA_{i:05d}",
                    account_id=f"ACC_PA_{i:05d}",
                    timestamp=(now + timedelta(seconds=i)).replace(tzinfo=None),
                    event_timestamp=now + timedelta(seconds=i),
                    amount=amt,
                    channel=ch,
                    merchant_category=mc,
                    device_id="DEV_PA",
                    ip_country=ip_c,
                    avg_amount_30d=avg_amt,
                    tx_count_10m=tx10,
                    tx_count_24h=tx24,
                    seconds_since_last_tx=sec_last,
                    account_age_days=age,
                    is_new_device=0,
                    is_geo_jump=0,
                    xgb_probability=0.05,
                    xgb_risk_category="LOW",
                    iso_anomaly_score=0.80 if disagreement else 0.15,
                    xgb_flagged=False,
                    iso_flagged=disagreement,
                    layer_disagreement=disagreement,
                    quadrant="LOW_XGB_HIGH_ISO" if disagreement else "LOW_XGB_LOW_ISO",
                    decision="STEP_UP_AUTH" if disagreement else "APPROVE",
                    reason_summary="test",
                    top_risk_drivers_json="[]",
                    model_version="v1.0.0",
                    latency_ms=5.0,
                    traffic_mode="live",
                    scored_at=now + timedelta(seconds=i),
                )
            )


def test_repeated_identical_overlapping_and_concurrent_drift_checks_do_not_inflate(tmp_path: Path) -> None:
    db_file = tmp_path / "pa_dup.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    init_db(db_url)

    _insert_predictions(db_url, count=60, start_idx=0, drifted=True, disagreement=False)

    # First qualifying window -> independent=True, consecutive_windows=1
    r1 = run_drift_analysis(
        min_window_rows=50,
        max_window_rows=60,
        database_url=db_url,
        generate_html=False,
        min_new_rows_for_independent_window=25,
    )
    assert r1["is_independent_window"] is True
    assert r1["window_metadata"]["is_duplicate_window"] is False
    assert r1["status"] == "DATA_DRIFT_DETECTED"
    assert list_alerts(state="OPEN", database_url=db_url)[0]["consecutive_windows"] == 1

    # Repeated identical checks -> do NOT increment consecutive_windows or duplicate report rows
    r_dup1 = run_drift_analysis(
        min_window_rows=50,
        max_window_rows=60,
        database_url=db_url,
        generate_html=False,
        min_new_rows_for_independent_window=25,
    )
    r_dup2 = run_drift_analysis(
        min_window_rows=50,
        max_window_rows=60,
        database_url=db_url,
        generate_html=False,
        min_new_rows_for_independent_window=25,
    )
    assert r_dup1["window_metadata"]["is_duplicate_window"] is True
    assert r_dup1["is_independent_window"] is False
    assert r_dup2["is_independent_window"] is False
    assert list_alerts(state="OPEN", database_url=db_url)[0]["consecutive_windows"] == 1

    # Add 5 new transactions (< 25 required) -> overlapping non-qualifying window
    _insert_predictions(db_url, count=5, start_idx=60, drifted=True, disagreement=False)
    r_small = run_drift_analysis(
        min_window_rows=50,
        max_window_rows=60,
        database_url=db_url,
        generate_html=False,
        min_new_rows_for_independent_window=25,
    )
    assert r_small["window_metadata"]["new_rows_count"] == 5
    assert r_small["is_independent_window"] is False
    assert list_alerts(state="OPEN", database_url=db_url)[0]["consecutive_windows"] == 1

    # Add 25 more new transactions (total 30 new > max_prediction_id of first qualifying window) -> advances cleanly
    _insert_predictions(db_url, count=25, start_idx=65, drifted=True, disagreement=False)

    # Concurrent duplicate drift checks on this new independent window -> exactly 1 advancement!
    with ThreadPoolExecutor(max_workers=4) as pool:
        conc = list(
            pool.map(
                lambda _: run_drift_analysis(
                    min_window_rows=50,
                    max_window_rows=60,
                    database_url=db_url,
                    generate_html=False,
                    min_new_rows_for_independent_window=25,
                ),
                range(4),
            )
        )
    assert sum(1 for c in conc if c["is_independent_window"]) == 1
    assert list_alerts(state="OPEN", database_url=db_url)[0]["consecutive_windows"] == 2
    dispose_engines()


def test_sustained_critical_drift_streak_warning_exclusion_and_reset(tmp_path: Path) -> None:
    db_file = tmp_path / "pa_streak.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    init_db(db_url)

    # Window 1: warning-only drift (0.15 <= share < 0.30) -> must NOT start critical streak
    _insert_predictions(db_url, count=60, start_idx=0, drifted=True, warning_only_drift=True)
    w_warn = run_drift_analysis(50, 60, db_url, generate_html=False, min_new_rows_for_independent_window=60)
    assert w_warn["status"] == "DATA_DRIFT_DETECTED"
    assert w_warn["drifted_features_share"] < 0.30

    # Window 2: critical drift #1 (critical streak = 1)
    _insert_predictions(db_url, count=60, start_idx=60, drifted=True, warning_only_drift=False)
    c1 = run_drift_analysis(50, 60, db_url, generate_html=False, min_new_rows_for_independent_window=60)
    assert c1["drifted_features_share"] >= 0.30
    assert c1["status"] == "DATA_DRIFT_DETECTED"

    # Window 3: critical drift #2 (critical streak = 2, still < 3)
    _insert_predictions(db_url, count=60, start_idx=120, drifted=True, warning_only_drift=False)
    c2 = run_drift_analysis(50, 60, db_url, generate_html=False, min_new_rows_for_independent_window=60)
    assert c2["status"] == "DATA_DRIFT_DETECTED"

    # Repeat Window 3 -> duplicate check MUST NOT push streak from 2 to 3!
    c2_dup = run_drift_analysis(50, 60, db_url, generate_html=False, min_new_rows_for_independent_window=60)
    assert c2_dup["status"] == "DATA_DRIFT_DETECTED"

    # Window 4: qualifying warning-only window resets critical streak back to 0!
    _insert_predictions(db_url, count=60, start_idx=180, drifted=True, warning_only_drift=True)
    w_reset = run_drift_analysis(50, 60, db_url, generate_html=False, min_new_rows_for_independent_window=60)
    assert w_reset["status"] == "DATA_DRIFT_DETECTED"

    # Window 5: next critical window starts back at 1 (still DATA_DRIFT_DETECTED)
    _insert_predictions(db_url, count=60, start_idx=240, drifted=True, warning_only_drift=False)
    c_after_reset = run_drift_analysis(50, 60, db_url, generate_html=False, min_new_rows_for_independent_window=60)
    assert c_after_reset["status"] == "DATA_DRIFT_DETECTED"

    # Window 6 & 7: 2nd and 3rd consecutive independent critical windows -> fires RETRAIN_RECOMMENDED!
    _insert_predictions(db_url, count=60, start_idx=300, drifted=True, warning_only_drift=False)
    c_two = run_drift_analysis(50, 60, db_url, generate_html=False, min_new_rows_for_independent_window=60)
    assert c_two["status"] == "DATA_DRIFT_DETECTED"

    _insert_predictions(db_url, count=60, start_idx=360, drifted=True, warning_only_drift=False)
    c_three = run_drift_analysis(50, 60, db_url, generate_html=False, min_new_rows_for_independent_window=60)
    assert c_three["status"] == "RETRAIN_RECOMMENDED"
    assert c_three["retraining_recommendation"]["auto_retrain_enabled"] is False
    assert c_three["retraining_recommendation"]["human_approval_required"] is True

    # Simulate service restart -> reload DB and verify duplicate check preserves state cleanly
    dispose_engines()
    init_db(db_url)
    c_restarted = run_drift_analysis(50, 60, db_url, generate_html=False, min_new_rows_for_independent_window=60)
    assert c_restarted["window_metadata"]["is_duplicate_window"] is True
    assert c_restarted["status"] == "RETRAIN_RECOMMENDED"

    # Alert acknowledge & resolution flow on healthy window
    alerts_open = list_alerts(state="OPEN", database_url=db_url)
    assert len(alerts_open) >= 1
    ack_res = acknowledge_alert(alerts_open[0]["id"], actor="qa", database_url=db_url)
    assert ack_res is not None and ack_res["state"] == "ACKNOWLEDGED"

    _insert_predictions(db_url, count=60, start_idx=420, drifted=False, disagreement=False)
    c_healthy = run_drift_analysis(50, 60, db_url, generate_html=False, min_new_rows_for_independent_window=60)
    assert c_healthy["status"] == "HEALTHY"
    assert len(list_alerts(state="OPEN", database_url=db_url)) == 0
    assert len(list_alerts(state="RESOLVED", database_url=db_url)) >= 1
    dispose_engines()


def test_immediate_critical_drift_plus_disagreement_and_custom_yaml_thresholds(monkeypatch: pytest.MonkeyPatch) -> None:
    df = generate_chronological_transactions(n_rows=600, target_fraud_rate=0.012, random_state=42)
    ref = df.iloc[:300].copy()
    cur = df.iloc[300:].copy()
    cur["amount"] = cur["amount"] * 5.0
    cur["channel"] = "WALLET"
    cur["merchant_category"] = "jewelry"

    # 1. Immediate critical drift + disagreement -> RETRAIN_RECOMMENDED with MEDIUM urgency (no perf decay)
    dis = np.zeros(len(cur), dtype=bool)
    dis[:30] = True  # 10% disagreement >= 0.06
    res = evaluate_drift_dataframes(ref, cur, disagreement_flags=dis, generate_html=False)
    assert res["status"] == "RETRAIN_RECOMMENDED"
    assert res["retraining_recommendation"]["urgency"] == "MEDIUM"
    assert res["retraining_recommendation"]["auto_retrain_enabled"] is False

    # 2. Override drift_config.yaml thresholds -> verify _build_active_signals respects custom config!
    base_cfg = load_drift_config()
    custom_cfg = json.loads(json.dumps(base_cfg))
    custom_cfg["thresholds"]["critical_drift_share"] = 0.99  # higher than cur's share
    custom_cfg["thresholds"]["warning_disagreement_rate"] = 0.02
    custom_cfg["thresholds"]["critical_disagreement_rate"] = 0.05

    monkeypatch.setattr("scam_guard.monitoring.drift_job.load_drift_config", lambda: custom_cfg)
    dis_custom = np.zeros(len(cur), dtype=bool)
    dis_custom[:9] = True  # 3% -> between custom warn (2%) and custom crit (5%), below hardcoded 6%
    res_c = evaluate_drift_dataframes(ref, cur, disagreement_flags=dis_custom, generate_html=False)
    sigs = _build_active_signals(res_c, thresholds_cfg=custom_cfg["thresholds"])
    assert sigs["data_drift"]["severity"] == "WARNING"  # < custom critical 0.99 (would fail if hardcoded 0.30!)
    assert sigs["layer_disagreement"]["severity"] == "WARNING"  # triggered at 3% >= custom 2% (would fail if hardcoded 6%!)


def test_legacy_db_migration_preserves_rows_and_excludes_legacy_from_critical_streak(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy_migrate.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    # Create pre-Phase-A drift_reports schema WITHOUT new columns + insert 3 legacy critical-drift rows
    raw_con = sqlite3.connect(db_file)
    raw_con.execute(
        """
        CREATE TABLE drift_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            checked_at DATETIME NOT NULL,
            window_size INTEGER NOT NULL,
            status VARCHAR(32) NOT NULL,
            seven_state_status VARCHAR(32) NOT NULL,
            reference_version VARCHAR(32) NOT NULL,
            dataset_drift_detected BOOLEAN NOT NULL,
            drifted_features_count INTEGER NOT NULL,
            total_monitored_features INTEGER NOT NULL,
            drifted_features_share FLOAT NOT NULL,
            drifted_features_json TEXT NOT NULL,
            layer_disagreement_rate FLOAT NOT NULL,
            report_html_path TEXT NOT NULL,
            details_json TEXT NOT NULL,
            signals_json TEXT NOT NULL,
            data_quality_json TEXT NOT NULL,
            disagreement_metrics_json TEXT NOT NULL,
            verified_perf_json TEXT NOT NULL,
            retraining_recommendation_json TEXT NOT NULL
        )
        """
    )
    for idx in range(3):
        raw_con.execute(
            """
            INSERT INTO drift_reports (
                checked_at, window_size, status, seven_state_status, reference_version,
                dataset_drift_detected, drifted_features_count, total_monitored_features,
                drifted_features_share, drifted_features_json, layer_disagreement_rate,
                report_html_path, details_json, signals_json, data_quality_json,
                disagreement_metrics_json, verified_perf_json, retraining_recommendation_json
            ) VALUES (?, 180, 'DATA_DRIFT_DETECTED', 'DATA_DRIFT_DETECTED', 'month5-ref-v1', 1, 8, 9, 0.88889, '["amount"]', 0.0, '', '{}', '{}', '{}', '{}', '{}', '{}')
            """,
            (f"2026-12-03 18:3{idx}:00.000000",),
        )
    raw_con.commit()
    raw_con.close()

    # Run non-destructive init_db + migration
    init_db(db_url)

    # Verify all 3 historical rows survived untouched and legacy flags default safely to NULL / 0
    with get_session(db_url) as s:
        recs = s.query(DriftReportRecord).order_by(DriftReportRecord.id.asc()).all()
        assert len(recs) == 3
        assert all(r.window_fingerprint is None for r in recs)
        assert all(r.is_independent_window is False for r in recs)

    # Now add 60 drifted predictions -> first post-migration window must NOT inherit the 3 legacy rows into RETRAIN_RECOMMENDED!
    _insert_predictions(db_url, count=60, start_idx=0, drifted=True, disagreement=False)
    first_post = run_drift_analysis(50, 60, db_url, generate_html=False, min_new_rows_for_independent_window=25)
    assert first_post["status"] == "DATA_DRIFT_DETECTED"
    assert first_post["window_metadata"]["prior_qualifying_critical_streak"] == 0
    assert first_post["is_independent_window"] is True
    dispose_engines()
