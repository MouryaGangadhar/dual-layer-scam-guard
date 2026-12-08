# Phase 7E Evidence-Based Drift Monitoring Policy

## Why Legacy `RETRAIN_REQUIRED` Was Replaced

Earlier monitoring mapped any covariate drift or layer disagreement spike directly to `RETRAIN_REQUIRED`. In real fraud operations:
- Corrupted pipelines / null spikes (`INVESTIGATION_REQUIRED`) must **never** trigger automated retraining on bad data.
- Input distribution shifts (`DATA_DRIFT_DETECTED`) and Layer 1/Layer 2 disagreements (`DISAGREEMENT_ALERT`) do **not** automatically mean model concept accuracy has collapsed.
- Retraining should only be recommended when sustained multi-signal evidence or verified confirmed-label degradation justifies human review — and **never runs automatically**.

## Seven-State Monitoring State Machine

```mermaid
stateDiagram-v2
    [*] --> INSUFFICIENT_DATA: window < min_window_rows
    [*] --> INVESTIGATION_REQUIRED: Quality CRITICAL / WARNING or severe mismatch
    INVESTIGATION_REQUIRED --> HEALTHY: Data pipeline repaired & normal window
    [*] --> PERFORMANCE_DEGRADED: Verified labels show precision/recall drop
    PERFORMANCE_DEGRADED --> RETRAIN_RECOMMENDED: Coincides with covariate drift or disagreement
    [*] --> DATA_DRIFT_DETECTED: BH-FDR + effect size drift >= warning share
    DATA_DRIFT_DETECTED --> RETRAIN_RECOMMENDED: Sustained critical drift cycles OR drift + disagreement
    [*] --> DISAGREEMENT_ALERT: LOW_XGB_HIGH_ISO >= 6% or HIGH_XGB_LOW_ISO >= 15%
    [*] --> HEALTHY: All quality, drift, disagreement & perf checks clear
```

## Statistical Tests & Multiple-Testing Controls

Configured in `config/drift_config.yaml` and executed by `src/scam_guard/monitoring/drift_job.py`:
1. **Data Quality Pre-Gate (`src/scam_guard/monitoring/quality.py`)**: Checks nulls, negative/sentinel amounts, missing `device_id`, unseen OOV `channel`/`merchant_category` categories, constant numeric features, timestamp corruption, cold-start surges, and duplicate rates.
2. **Multiple-Testing Correction**: Raw numeric KS p-values (`ks_2samp`) and categorical contingency p-values across all monitored features are adjusted jointly via **Benjamini-Hochberg FDR** (`fdr_qvalue`).
3. **Practical Effect-Size Gating**:
   - Numeric feature drift requires BOTH `fdr_qvalue < ks_alpha` (`0.01`) AND `(psi >= 0.20 OR |cohens_d| >= 0.25)`, OR a missingness shift `>= 0.05`.
   - Categorical feature drift uses rare-category pooling (`<1%` in reference) + `fisher_exact` / grouped fallback (`_safe_categorical_test`) when expected counts `< 5`, requiring `fdr_qvalue < 0.01` AND `(max_proportion_shift >= 0.10 OR tvd >= 0.10)`, OR missingness shift `>= 0.05`.
4. **All-4-Quadrant Disagreement Tracking**: Exposes counts and rates across `HIGH_XGB_HIGH_ISO`, `HIGH_XGB_LOW_ISO`, `LOW_XGB_HIGH_ISO`, and `LOW_XGB_LOW_ISO`.
5. **Persistent Alert Lifecycle (`src/scam_guard/monitoring/alerts.py`)**: Deduplicates alerts by `alert_key`, suppresses repeated alerts within `alert_cooldown_minutes=15`, supports analyst acknowledgement (`POST /v1/monitoring/alerts/{id}/acknowledge`), and auto-resolves recovered alerts (`RESOLVED`) when healthy conditions return.
