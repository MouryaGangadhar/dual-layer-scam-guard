"""Phase 7D Section 14: Component, Batch, and End-to-End API Performance Benchmarks."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import time
import tracemalloc
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi.testclient import TestClient

from scam_guard.config import get_settings
from scam_guard.decision.context import extract_context_indicators, extract_context_single
from scam_guard.decision.cost_model import BusinessCostModel
from scam_guard.decision.policies import apply_strategy, explain_single_decision
from scam_guard.features.transformer import FEATURE_NAMES, FeatureTransformer
from scam_guard.inference.engine import DualLayerInferenceEngine
from scam_guard.training.train_anomaly import normalize_anomaly_scores

ROOT = Path(__file__).resolve().parents[1]


def _get_process_rss_mb() -> float:
    """Read current Windows process working set in MB without extra dependencies."""
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
        handle = k32.GetCurrentProcess()
        if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return -1.0


def _get_total_ram_gb() -> float:
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        ms = MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return round(ms.ullTotalPhys / (1024 ** 3), 2)
    except Exception:
        pass
    return -1.0


def _stats_ms(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=float)
    return {
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.quantile(arr, 0.95)), 4),
        "p99_ms": round(float(np.quantile(arr, 0.99)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
    }


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "synthetic_v2" / "final_seed_404" / "transactions_v2.parquet")
    test_df = df[df["month"].isin([6, 7])].reset_index(drop=True)

    art_dir = ROOT / "artifacts" / "experiments" / "phase7d"
    xgb_raw = joblib.load(art_dir / "xgb_raw_v2_seed404.joblib")
    xgb_cal = joblib.load(art_dir / "xgb_cal_v2_seed404.joblib")
    anom = joblib.load(art_dir / "anomaly_v2_seed404.joblib")
    frozen = json.load((art_dir / "frozen_policy_config.json").open("r", encoding="utf-8"))

    transformer = FeatureTransformer()
    explainer = shap.TreeExplainer(xgb_raw)
    cm = BusinessCostModel()
    e_params = frozen["E_cost_sensitive"]

    # Build 300 single-row payloads for single-tx benchmarking
    sample_rows = test_df.head(300)
    payloads = []
    for r in sample_rows.itertuples(index=False):
        payloads.append(
            {
                "transaction_id": str(r.transaction_id),
                "account_id": str(r.account_id),
                "timestamp": r.timestamp.isoformat(),
                "amount": float(r.amount),
                "channel": str(r.channel),
                "merchant_category": str(r.merchant_category),
                "device_id": str(r.device_id),
                "ip_country": str(r.ip_country),
                "avg_amount_30d": float(r.avg_amount_30d),
                "tx_count_10m": int(r.tx_count_10m),
                "tx_count_24h": int(r.tx_count_24h),
                "seconds_since_last_tx": float(r.seconds_since_last_tx),
                "account_age_days": float(r.account_age_days),
                "is_new_device": int(r.is_new_device),
                "is_geo_jump": int(r.is_geo_jump),
            }
        )

    # Warm-up (30 calls)
    for p in payloads[:30]:
        v = transformer.transform_single(p)
        _ = xgb_cal.predict_proba(v)
        _ = anom.decision_function(v)
        _ = explainer.shap_values(v)

    rss_before = _get_process_rss_mb()
    tracemalloc.start()

    # 1. Component-wise Single-Transaction Timings (n=300)
    t_ft, t_xgb, t_iso, t_fus, t_shap, t_total_inproc = [], [], [], [], [], []
    cpu_start = time.process_time()
    wall_start = time.perf_counter()

    for p in payloads:
        t0 = time.perf_counter()
        v = transformer.transform_single(p)
        t1 = time.perf_counter()
        xp = float(xgb_cal.predict_proba(v)[0, 1])
        t2 = time.perf_counter()
        isc = float(normalize_anomaly_scores(-anom.decision_function(v)[0], -0.15, 0.05))
        t3 = time.perf_counter()
        ctx = extract_context_single(p, domain="upi")
        _ = explain_single_decision("E_cost_sensitive", xp, isc, ctx, [], e_params, cm, "v2-404", "p7d-v1", amount=p["amount"])
        t4 = time.perf_counter()
        _ = explainer.shap_values(v)
        t5 = time.perf_counter()

        t_ft.append((t1 - t0) * 1000.0)
        t_xgb.append((t2 - t1) * 1000.0)
        t_iso.append((t3 - t2) * 1000.0)
        t_fus.append((t4 - t3) * 1000.0)
        t_shap.append((t5 - t4) * 1000.0)
        t_total_inproc.append((t5 - t0) * 1000.0)

    cpu_elapsed = time.process_time() - cpu_start
    wall_elapsed = time.perf_counter() - wall_start
    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = _get_process_rss_mb()

    # 2. Batch Throughput Benchmarks (Feature Transform + Both Models + Strategy E Fusion, no SHAP)
    batch_results = {}
    for bsize in [100, 1000, 10000]:
        sub = test_df.iloc[:bsize]
        # Warm-up
        _ = transformer.transform_dataframe(sub.iloc[:50])
        runs_ms = []
        for _ in range(5):
            tb0 = time.perf_counter()
            Xb = transformer.transform_dataframe(sub)
            xpb = xgb_cal.predict_proba(Xb)[:, 1]
            isob = normalize_anomaly_scores(-anom.decision_function(Xb), -0.15, 0.05)
            ctxb = extract_context_indicators(sub, domain="upi")
            _ = apply_strategy("E_cost_sensitive", xpb, isob, ctxb, e_params, cm)
            runs_ms.append((time.perf_counter() - tb0) * 1000.0)
        med_ms = float(np.median(runs_ms))
        batch_results[f"batch_{bsize}"] = {
            "rows": bsize,
            "median_total_ms": round(med_ms, 3),
            "ms_per_1k_rows": round(med_ms / (bsize / 1000.0), 3),
            "throughput_rows_per_sec": round(bsize / (med_ms / 1000.0), 1),
        }

    # 3. End-to-End FastAPI Single-Transaction Latency (Pydantic + Engine + TreeSHAP + SQLite BackgroundTasks)
    bench_db = ROOT / "data" / "test_bench_7d.db"
    bench_db.unlink(missing_ok=True)
    os.environ["DATABASE_URL"] = f"sqlite:///{bench_db.as_posix()}"
    get_settings.cache_clear()
    from scam_guard.api.main import create_app
    from scam_guard.monitoring.db import _ENGINE_CACHE

    _ENGINE_CACHE.clear()
    app = create_app()
    api_latencies = []
    with TestClient(app) as tc:
        # Warmup
        for p in payloads[:10]:
            tc.post("/v1/score", json=p)
        for idx, p in enumerate(payloads[10:110]):
            p_copy = dict(p)
            p_copy["transaction_id"] = f"BENCH_API_{idx:05d}"
            ta0 = time.perf_counter()
            resp = tc.post("/v1/score", json=p_copy)
            ta1 = time.perf_counter()
            assert resp.status_code == 200
            api_latencies.append((ta1 - ta0) * 1000.0)
    for eng in _ENGINE_CACHE.values():
        eng.dispose()
    _ENGINE_CACHE.clear()
    get_settings.cache_clear()
    bench_db.unlink(missing_ok=True)

    report = {
        "hardware": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "total_ram_gb": _get_total_ram_gb(),
        },
        "methodology": {
            "warmup_single_calls": 30,
            "timed_single_calls": 300,
            "timed_api_calls": 100,
            "note": "Model-only batch benchmarks exclude per-row TreeSHAP and HTTP/DB overhead; single-tx API timings include Pydantic validation, TreeSHAP, and SQLite BackgroundTask scheduling.",
        },
        "single_transaction_inprocess_ms": {
            "feature_transform": _stats_ms(t_ft),
            "xgboost_calibrated": _stats_ms(t_xgb),
            "isolation_forest_norm": _stats_ms(t_iso),
            "fusion_and_cost_context": _stats_ms(t_fus),
            "shap_tree_explainer": _stats_ms(t_shap),
            "total_end_to_end_inprocess": _stats_ms(t_total_inproc),
            "throughput_single_tx_per_sec": round(1000.0 / float(np.mean(t_total_inproc)), 1),
        },
        "batch_model_and_fusion_no_shap": batch_results,
        "api_testclient_end_to_end_ms": {
            **_stats_ms(api_latencies),
            "throughput_req_per_sec": round(1000.0 / float(np.mean(api_latencies)), 1),
        },
        "resource_usage": {
            "process_rss_before_mb": rss_before,
            "process_rss_after_mb": rss_after,
            "tracemalloc_peak_delta_mb": round(peak_traced_bytes / (1024 * 1024), 2),
            "single_tx_cpu_utilization_ratio": round(cpu_elapsed / max(wall_elapsed, 1e-6), 3),
        },
    }

    out_path = ROOT / "reports" / "phase7d" / "performance_benchmarks.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
