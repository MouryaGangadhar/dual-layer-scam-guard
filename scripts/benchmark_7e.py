"""Phase 7E clean before-vs-after inference & end-to-end FastAPI benchmark suite.

Strictly separates timing runs from tracemalloc/memory runs to eliminate allocation-hook distortion.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import requests
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str((ROOT / ".cache" / "matplotlib").resolve()))
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(ROOT / "src"))

from scam_guard.config import get_settings
from scam_guard.decision.context import extract_context_indicators, extract_context_single
from scam_guard.inference.engine import DualLayerInferenceEngine
from scam_guard.monitoring.db import dispose_engines, init_db


def _pct_stats(times_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(times_ms, dtype=float)
    total_s = float(np.sum(arr)) / 1000.0
    return {
        "count": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "throughput_rps": round(float(len(arr) / max(total_s, 1e-9)), 2),
    }


def _sample_payloads(n: int, use_persistent_history: bool = False) -> list[dict[str, Any]]:
    t0 = datetime(2025, 7, 20, 10, 0, 0, tzinfo=timezone.utc)
    rows: list[dict[str, Any]] = []
    for i in range(n):
        rows.append(
            {
                "transaction_id": f"BENCH_TX_{i:05d}",
                "account_id": f"ACC_BENCH_{i % 25:03d}",
                "timestamp": (t0 + timedelta(seconds=i * 15)).isoformat(),
                "amount": 1200.0 + (i % 10) * 350.0,
                "channel": "UPI" if i % 2 == 0 else "CARD",
                "merchant_category": "groceries" if i % 3 else "electronics",
                "device_id": f"DEV_{i % 25:03d}",
                "ip_country": "IN",
                "avg_amount_30d": 1500.0,
                "tx_count_10m": i % 3,
                "tx_count_24h": 2 + (i % 5),
                "seconds_since_last_tx": 180.0,
                "account_age_days": 320.0,
                "is_new_device": 0,
                "is_geo_jump": 0,
                "use_persistent_history": use_persistent_history,
            }
        )
    return rows


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> None:
    report: dict[str, Any] = {"timestamp_utc": datetime.now(timezone.utc).isoformat()}

    # 1. Cold-start engine load time
    t_load0 = time.perf_counter()
    engine = DualLayerInferenceEngine.from_artifacts()
    cold_load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
    report["startup_cold_engine_load_ms"] = cold_load_ms

    payloads = _sample_payloads(330)
    warmup = payloads[:30]
    bench = payloads[30:]

    # Warmup
    for p in warmup:
        engine.score_transaction(p)

    # 2. Context Extraction: DataFrame vs pure dict
    df_ctx_ms: list[float] = []
    dict_ctx_ms: list[float] = []
    for p in bench:
        t0 = time.perf_counter()
        _ = extract_context_indicators(pd.DataFrame([p]), domain="upi")
        df_ctx_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = extract_context_single(p, domain="upi")
        dict_ctx_ms.append((time.perf_counter() - t0) * 1000.0)

    # 3. Component-level timing (clean, NO tracemalloc active)
    trans_ms: list[float] = []
    xgb_ms: list[float] = []
    iso_default_ms: list[float] = []
    iso_thread1_ms: list[float] = []
    iso_thread4_ms: list[float] = []
    shap_ms: list[float] = []
    e2e_single_ms: list[float] = []

    iso_model = engine.bundle.anomaly_pipeline.named_steps.get("model") or engine.bundle.anomaly_pipeline[-1]
    iso_n_jobs_orig = getattr(iso_model, "n_jobs", None)

    for p in bench:
        t0 = time.perf_counter()
        vec = engine.bundle.transformer.transform_single(p)
        trans_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = float(engine.bundle.calibrated_xgb.predict_proba(vec)[0, 1])
        xgb_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = engine.bundle.anomaly_pipeline.decision_function(vec)
        iso_default_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        with joblib.parallel_backend("threading", n_jobs=1):
            _ = engine.bundle.anomaly_pipeline.decision_function(vec)
        iso_thread1_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        with joblib.parallel_backend("threading", n_jobs=4):
            _ = engine.bundle.anomaly_pipeline.decision_function(vec)
        iso_thread4_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = engine.explainer.explain_single(vec, top_k=3)
        shap_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = engine.score_transaction(p)
        e2e_single_ms.append((time.perf_counter() - t0) * 1000.0)

    # Vectorized batch vs single-loop comparison
    batch_results: dict[str, Any] = {}
    for bsz in [10, 50, 100]:
        b_slice = bench[:bsz]
        t0 = time.perf_counter()
        for item in b_slice:
            engine.score_transaction(item)
        seq_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        _ = engine.score_batch_transactions(b_slice)
        vec_ms = (time.perf_counter() - t0) * 1000.0

        batch_results[f"batch_{bsz}"] = {
            "sequential_loop_total_ms": round(seq_ms, 3),
            "vectorized_batch_total_ms": round(vec_ms, 3),
            "vectorized_per_tx_ms": round(vec_ms / bsz, 4),
            "speedup_x": round(seq_ms / max(vec_ms, 1e-6), 2),
        }

    report["in_process_components"] = {
        "context_df_before_p7e": _pct_stats(df_ctx_ms),
        "context_dict_after_p7e": _pct_stats(dict_ctx_ms),
        "feature_transform_single": _pct_stats(trans_ms),
        "layer1_calibrated_xgb": _pct_stats(xgb_ms),
        "layer2_isolation_forest_default": {
            "n_jobs_attr": iso_n_jobs_orig,
            **_pct_stats(iso_default_ms),
        },
        "layer2_isolation_forest_threading_1": _pct_stats(iso_thread1_ms),
        "layer2_isolation_forest_threading_4": _pct_stats(iso_thread4_ms),
        "treeshap_explain_single": _pct_stats(shap_ms),
        "full_single_score_transaction": _pct_stats(e2e_single_ms),
        "batch_vectorized_vs_loop": batch_results,
    }

    # 4. Isolated memory measurement pass (tracemalloc ONLY here, never during timing)
    tracemalloc.start()
    for p in bench[:50]:
        _ = engine.score_transaction(p)
    cur_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    report["isolated_memory_profile_50_tx"] = {
        "current_kb": round(cur_mem / 1024.0, 2),
        "peak_kb": round(peak_mem / 1024.0, 2),
    }

    # 5. Live FastAPI Uvicorn server HTTP single & concurrent benchmarks + DB size growth
    bench_db = ROOT / "data" / "test_phase7e_bench.db"
    if bench_db.exists():
        dispose_engines()
        bench_db.unlink()
    db_url = f"sqlite:///{bench_db.as_posix()}"
    init_db(db_url)
    initial_db_bytes = bench_db.stat().st_size if bench_db.exists() else 0

    port = _free_port()
    env = os.environ.copy()
    env["DATABASE_URL"] = db_url
    env["PYTHONPATH"] = str(ROOT / "src")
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
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        base_url = f"http://127.0.0.1:{port}"
        t_srv0 = time.perf_counter()
        ready = False
        for _ in range(80):
            try:
                r = requests.get(f"{base_url}/v1/health", timeout=1.0)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.15)
        if not ready:
            raise RuntimeError("Uvicorn benchmark server failed to become healthy.")
        report["uvicorn_cold_startup_ms"] = round((time.perf_counter() - t_srv0) * 1000.0, 2)

        http_seq_ms: list[float] = []
        http_hist_ms: list[float] = []
        with requests.Session() as sess:
            for p in _sample_payloads(100, use_persistent_history=False):
                t0 = time.perf_counter()
                resp = sess.post(f"{base_url}/v1/score", json=p, timeout=10.0)
                resp.raise_for_status()
                http_seq_ms.append((time.perf_counter() - t0) * 1000.0)

            for i, p in enumerate(_sample_payloads(100, use_persistent_history=True)):
                p["transaction_id"] = f"BENCH_HIST_{i:05d}"
                p["account_id"] = f"ACC_BENCH_HIST_{i % 25:03d}"
                t0 = time.perf_counter()
                resp = sess.post(f"{base_url}/v1/score", json=p, timeout=10.0)
                resp.raise_for_status()
                http_hist_ms.append((time.perf_counter() - t0) * 1000.0)

        conc_payloads = _sample_payloads(100, use_persistent_history=False)
        for i, p in enumerate(conc_payloads):
            p["transaction_id"] = f"BENCH_CONC_{i:05d}"
            p["account_id"] = f"ACC_BENCH_CONC_{i:05d}"

        def _hit(pl: dict[str, Any]) -> float:
            t0 = time.perf_counter()
            resp = requests.post(f"{base_url}/v1/score", json=pl, timeout=15.0)
            resp.raise_for_status()
            return (time.perf_counter() - t0) * 1000.0

        t_c0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=8) as pool:
            conc_lat = list(pool.map(_hit, conc_payloads))
        conc_wall_s = time.perf_counter() - t_c0

        report["live_uvicorn_http"] = {
            "sequential_stateless_100tx": _pct_stats(http_seq_ms),
            "sequential_persistent_history_100tx": _pct_stats(http_hist_ms),
            "concurrent_8threads_100tx": {
                **_pct_stats(conc_lat),
                "wall_throughput_rps": round(100.0 / max(conc_wall_s, 1e-6), 2),
            },
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        dispose_engines()

    final_db_bytes = bench_db.stat().st_size if bench_db.exists() else 0
    report["sqlite_storage_growth_300_tx"] = {
        "initial_bytes": initial_db_bytes,
        "final_bytes": final_db_bytes,
        "bytes_per_scored_tx": round((final_db_bytes - initial_db_bytes) / 300.0, 1),
    }

    out_json = ROOT / "reports" / "phase7e" / "performance_benchmarks.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Save latency comparison plot
    labels = [
        "Context (Dict)",
        "FeatureVec",
        "XGBoost L1",
        "IsoForest L2",
        "TreeSHAP",
        "InProc Total",
        "HTTP+DB Seq",
        "HTTP+Hist Seq",
    ]
    p50s = [
        report["in_process_components"]["context_dict_after_p7e"]["p50_ms"],
        report["in_process_components"]["feature_transform_single"]["p50_ms"],
        report["in_process_components"]["layer1_calibrated_xgb"]["p50_ms"],
        report["in_process_components"]["layer2_isolation_forest_default"]["p50_ms"],
        report["in_process_components"]["treeshap_explain_single"]["p50_ms"],
        report["in_process_components"]["full_single_score_transaction"]["p50_ms"],
        report["live_uvicorn_http"]["sequential_stateless_100tx"]["p50_ms"],
        report["live_uvicorn_http"]["sequential_persistent_history_100tx"]["p50_ms"],
    ]
    p95s = [
        report["in_process_components"]["context_dict_after_p7e"]["p95_ms"],
        report["in_process_components"]["feature_transform_single"]["p95_ms"],
        report["in_process_components"]["layer1_calibrated_xgb"]["p95_ms"],
        report["in_process_components"]["layer2_isolation_forest_default"]["p95_ms"],
        report["in_process_components"]["treeshap_explain_single"]["p95_ms"],
        report["in_process_components"]["full_single_score_transaction"]["p95_ms"],
        report["live_uvicorn_http"]["sequential_stateless_100tx"]["p95_ms"],
        report["live_uvicorn_http"]["sequential_persistent_history_100tx"]["p95_ms"],
    ]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, p50s, w, label="p50 (ms)", color="#2563eb")
    ax.bar(x + w / 2, p95s, w, label="p95 (ms)", color="#f97316")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Phase 7E Inference & End-to-End API Latency Breakdown (Clean Timing)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(ROOT / "reports" / "phase7e" / "latency_benchmarks.png", dpi=150)
    plt.close(fig)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
