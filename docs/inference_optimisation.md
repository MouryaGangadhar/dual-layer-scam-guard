# Phase 7E Inference Optimisation & Benchmarking

## Investigation of Phase 7D Latency Discrepancy

Phase 7D reported `61.75 ms` median in-process latency (`48.34 ms` attributed to Isolation Forest) versus `20.38 ms` API `TestClient` latency. Our Phase 7E diagnostic audit isolated two distinct causes:
1. **`tracemalloc` Instrumentation Distortion**: Calling `tracemalloc.start()` around the timed in-process benchmark loop intercepted Python/NumPy allocations across Scikit-learn tree traversals, artificially inflating Isolation Forest timing to `48.34 ms`. Measuring latency cleanly without `tracemalloc` active yields **`8.4734 ms` p50** (`8.5104 ms` mean).
2. **`IsolationForest` Threading & `n_jobs`**: In Scikit-learn `1.6.1`, `IsolationForest.score_samples` runs sequentially on CPU by default even when `n_jobs=-1` is set on the estimator. Forcing `joblib.parallel_backend("threading", n_jobs=4)` on single-row `(1, d)` inference **degrades** p50 latency from `8.4734 ms` to **`25.396 ms`** due to thread-pool dispatch overhead exceeding tree evaluation time. Keeping single-row execution single-threaded (`n_jobs=1` / default sequential dispatch) is strictly optimal.

## Optimisations Implemented

1. **Zero-DataFrame Context Extraction (`extract_context_single`)**: Replaced `pd.DataFrame([payload])` per request with pure-Python dictionary arithmetic in `src/scam_guard/decision/context.py`, reducing context computation from **`1.2022 ms` p50** to **`0.0185 ms` p50** (~**65x** speedup).
2. **Default Path Direct Fusion (`_compute_single_decision`)**: When running default `C_original_four_quadrant:v1.0`, `DualLayerInferenceEngine.score_transaction` evaluates `evaluate_fusion` and `BusinessCostModel.expected_action_costs` without allocating intermediate `pandas.DataFrame` wrappers.
3. **Vectorized Batch Scoring (`score_batch_transactions`)**: Scores all `(N, d)` rows in single vectorised NumPy/XGBoost/IsolationForest/TreeSHAP calls instead of Python per-row loops, maintaining exact prediction parity (`atol=1e-6`).

## Observed Benchmark Results (`reports/phase7e/performance_benchmarks.json`)

| Metric | p50 (ms) | p95 (ms) | Throughput (req/s) |
| :--- | :---: | :---: | :---: |
| Context Extraction (Before: `DataFrame`) | 1.2022 | 1.6328 | 776.38 |
| Context Extraction (After: Pure Dict) | 0.0185 | 0.0258 | 51,564.11 |
| Feature Transform (`transform_single`) | 0.0363 | 0.0466 | 26,979.15 |
| Layer 1 (`Calibrated XGBoost`) | 1.1135 | 1.3547 | 892.70 |
| Layer 2 (`IsolationForest` default sequential) | 8.4734 | 9.1298 | 117.50 |
| Layer 2 (`joblib` threading `n_jobs=4`) | 25.3960 | 36.3390 | 37.73 |
| Local `TreeSHAP` (`top_k=3`) | 1.2018 | 1.4203 | 809.85 |
| Full In-Process `score_transaction` | 11.3711 | 12.7186 | 87.19 |
| Live Uvicorn + Atomic SQLite (`use_persistent_history=False`) | 17.6478 | 19.3246 | 56.53 |
| Live Uvicorn + Atomic SQLite (`use_persistent_history=True`) | 17.9934 | 22.5405 | 53.95 |
| Live Uvicorn Concurrent (8 threads, 100 tx) | 75.1484 | 469.1395 | 46.46 (wall) |

Vectorized Batch Speedups (`score_batch_transactions` vs sequential single-row loop):
- `N=10`: `111.172 ms` -> `18.362 ms` (**6.05x**)
- `N=50`: `559.538 ms` -> `15.220 ms` (**36.76x**)
- `N=100`: `1,110.262 ms` -> `21.810 ms` (**50.91x**, `0.2181 ms/tx`)

Additional measurements:
- Cold engine load time: `160.79 ms` (`uvicorn` full startup: `3,524.87 ms`).
- SQLite DB storage growth across 300 scored transactions (all ledger + history tables): **`2,894.5` bytes per transaction**.
- Comparative latency chart: `reports/phase7e/latency_benchmarks.png`.
