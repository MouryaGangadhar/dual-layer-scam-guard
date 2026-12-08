"""Phase 7F final performance & resource benchmarks under clean, documented conditions.

Timing passes strictly exclude tracemalloc instrumentation. Memory profiling runs in an isolated pass.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scam_guard.decision.context import extract_context_single
from scam_guard.inference.engine import DualLayerInferenceEngine
from scam_guard.monitoring.db import PredictionLog, TransactionHistoryRecord, TransactionRecord, dispose_engines, get_session, init_db
from scam_guard.training.train_anomaly import normalize_anomaly_scores


def _pct_stats(times_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(times_ms, dtype=float)
    total_s = float(np.sum(arr)) / 1000.0
    return {
        "count": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "throughput_rps": round(float(len(arr) / max(total_s, 1e-9)), 2),
    }


def _sample_payloads(n: int, prefix: str = "F7B", use_persistent_history: bool = False) -> list[dict[str, Any]]:
    t0 = datetime(2025, 8, 1, 10, 0, 0, tzinfo=timezone.utc)
    return [
        {
            "transaction_id": f"{prefix}_{i:05d}",
            "account_id": f"ACC_{prefix}_{i % 50:03d}" if not prefix.endswith("CONC") else f"ACC_{prefix}_{i:05d}",
            "timestamp": (t0 + timedelta(seconds=i * 10)).isoformat(),
            "amount": 1350.0 + (i % 12) * 250.0,
            "channel": "UPI",
            "merchant_category": "groceries",
            "device_id": f"DEV_{i % 50:03d}",
            "ip_country": "IN",
            "avg_amount_30d": 1500.0,
            "tx_count_10m": i % 2,
            "tx_count_24h": 2,
            "seconds_since_last_tx": 180.0,
            "account_age_days": 360.0,
            "is_new_device": 0,
            "is_geo_jump": 0,
            "use_persistent_history": use_persistent_history,
        }
        for i in range(n)
    ]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> None:
    env_spec = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "processor": platform.processor(),
        "cpu_logical_count": os.cpu_count(),
        "numpy_version": np.__version__,
        "warmup_requests": 30,
        "in_process_sample_size": 300,
        "http_sequential_sample_size": 100,
        "http_concurrent_sample_size": 100,
        "http_concurrent_workers": 8,
        "tracemalloc_in_timed_loops": False,
    }

    t_cold0 = time.perf_counter()
    engine = DualLayerInferenceEngine.from_artifacts()
    cold_engine_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)

    all_p = _sample_payloads(330, prefix="INP")
    for p in all_p[:30]:
        engine.score_transaction(p)
    bench = all_p[30:]

    feat_ext_ms: list[float] = []
    xgb_ms: list[float] = []
    iso_ms: list[float] = []
    shap_ms: list[float] = []
    decision_ms: list[float] = []
    inproc_full_ms: list[float] = []

    pstate = engine.policy_registry.active
    for p in bench:
        t0 = time.perf_counter()
        ctx = extract_context_single(p, domain="upi")
        vec = engine.bundle.transformer.transform_single(p)
        feat_ext_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        xgb_p = float(engine.bundle.calibrated_xgb.predict_proba(vec)[0, 1])
        xgb_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        raw_iso = float(-engine.bundle.anomaly_pipeline.decision_function(vec)[0])
        iso_s = float(normalize_anomaly_scores(raw_iso, engine.bundle.iso_score_low, engine.bundle.iso_score_high))
        iso_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = engine.explainer.explain_single(vec, top_k=3)
        shap_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = engine._compute_single_decision(
            policy_name=pstate.policy_name,
            policy_state=pstate,
            xgb_prob=xgb_p,
            iso_score=iso_s,
            xgb_thr=engine.xgb_threshold,
            iso_thr=engine.iso_threshold,
            mr_ratio=engine.manual_review_ratio,
            dmap=engine.decision_map,
            ctx_ind=ctx,
            amount=float(p["amount"]),
        )
        decision_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = engine.score_transaction(p)
        inproc_full_ms.append((time.perf_counter() - t0) * 1000.0)

    # DB write isolated benchmark (100 inserts)
    bench_db = ROOT / "data" / "test_phase7f_bench.db"
    if bench_db.exists():
        dispose_engines()
        bench_db.unlink()
    db_url = f"sqlite:///{bench_db.as_posix()}"
    init_db(db_url)
    initial_db_bytes = bench_db.stat().st_size

    db_write_ms: list[float] = []
    base_ts = datetime(2025, 8, 1, 12, 0, 0, tzinfo=timezone.utc)
    for i in range(100):
        tx_id = f"DBW_{i:05d}"
        t0 = time.perf_counter()
        with get_session(db_url) as s:
            s.add(
                TransactionRecord(
                    transaction_id=tx_id,
                    account_id=f"ACC_DB_{i}",
                    event_timestamp=base_ts,
                    payload_hash=f"h_{i}",
                    amount=1500.0,
                    channel="UPI",
                    merchant_category="groceries",
                    device_id="D1",
                    ip_country="IN",
                )
            )
            s.flush()
            s.add(
                PredictionLog(
                    transaction_id=tx_id,
                    account_id=f"ACC_DB_{i}",
                    timestamp=base_ts.replace(tzinfo=None),
                    amount=1500.0,
                    channel="UPI",
                    merchant_category="groceries",
                    device_id="D1",
                    ip_country="IN",
                    avg_amount_30d=1500.0,
                    tx_count_10m=0,
                    tx_count_24h=1,
                    seconds_since_last_tx=100.0,
                    account_age_days=100.0,
                    is_new_device=0,
                    is_geo_jump=0,
                    xgb_probability=0.01,
                    xgb_risk_category="LOW",
                    iso_anomaly_score=0.2,
                    xgb_flagged=False,
                    iso_flagged=False,
                    layer_disagreement=False,
                    quadrant="LOW_XGB_LOW_ISO",
                    decision="APPROVE",
                    reason_summary="ok",
                    top_risk_drivers_json="[]",
                    model_version="v1.0.0",
                    latency_ms=11.0,
                )
            )
        db_write_ms.append((time.perf_counter() - t0) * 1000.0)

    # Batch inference throughput (N=100)
    t_b0 = time.perf_counter()
    _ = engine.score_batch_transactions(bench[:100])
    batch_100_ms = round((time.perf_counter() - t_b0) * 1000.0, 3)

    # Isolated memory run
    tracemalloc.start()
    for p in bench[:50]:
        _ = engine.score_transaction(p)
    cur_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rss_mb = None
    try:
        import psutil  # type: ignore

        rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except Exception:
        pass

    # Live Uvicorn single + concurrent HTTP benchmarks
    port = _free_port()
    env = os.environ.copy()
    env["DATABASE_URL"] = db_url
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "scam_guard.api.main:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        t_srv0 = time.perf_counter()
        for _ in range(80):
            try:
                if requests.get(f"{base_url}/v1/health", timeout=1.0).status_code == 200:
                    break
            except Exception:
                time.sleep(0.15)
        uvicorn_cold_ms = round((time.perf_counter() - t_srv0) * 1000.0, 2)

        http_seq_ms: list[float] = []
        with requests.Session() as sess:
            for p in _sample_payloads(100, prefix="SEQ", use_persistent_history=False):
                t0 = time.perf_counter()
                r = sess.post(f"{base_url}/v1/score", json=p, timeout=10.0)
                r.raise_for_status()
                http_seq_ms.append((time.perf_counter() - t0) * 1000.0)

        conc_payloads = _sample_payloads(100, prefix="CONC", use_persistent_history=False)

        def _post(pl: dict[str, Any]) -> float:
            t0 = time.perf_counter()
            r = requests.post(f"{base_url}/v1/score", json=pl, timeout=15.0)
            r.raise_for_status()
            return (time.perf_counter() - t0) * 1000.0

        t_cw0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=8) as pool:
            conc_ms = list(pool.map(_post, conc_payloads))
        conc_wall_s = time.perf_counter() - t_cw0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        dispose_engines()

    final_db_bytes = bench_db.stat().st_size
    out = {
        "environment": env_spec,
        "startup": {
            "cold_engine_load_ms": cold_engine_ms,
            "live_uvicorn_cold_startup_ms": uvicorn_cold_ms,
        },
        "in_process": {
            "feature_extraction_and_context": _pct_stats(feat_ext_ms),
            "xgboost_inference": _pct_stats(xgb_ms),
            "isolation_forest_inference": _pct_stats(iso_ms),
            "shap_explanation": _pct_stats(shap_ms),
            "decision_engine": _pct_stats(decision_ms),
            "full_in_process_scoring": _pct_stats(inproc_full_ms),
            "batch_100_total_ms": batch_100_ms,
            "batch_100_throughput_rps": round(100.0 / (batch_100_ms / 1000.0), 2),
        },
        "persistence": {
            "isolated_db_write_100tx": _pct_stats(db_write_ms),
            "db_initial_bytes": initial_db_bytes,
            "db_final_bytes_after_300tx": final_db_bytes,
            "bytes_per_scored_tx": round((final_db_bytes - initial_db_bytes) / 300.0, 1),
        },
        "live_http_api": {
            "sequential_100tx": _pct_stats(http_seq_ms),
            "concurrent_8threads_100tx": {
                **_pct_stats(conc_ms),
                "wall_throughput_rps": round(100.0 / max(conc_wall_s, 1e-6), 2),
            },
        },
        "memory_isolated_pass": {
            "traced_current_kb_50tx": round(cur_mem / 1024.0, 2),
            "traced_peak_kb_50tx": round(peak_mem / 1024.0, 2),
            "process_rss_mb": rss_mb,
        },
    }
    out_path = ROOT / "reports" / "phase7f" / "final_benchmarks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
