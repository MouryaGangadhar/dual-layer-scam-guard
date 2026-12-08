"""Phase 7E evidence-based monitoring engine: data quality, BH-FDR drift, 4-quadrant disagreement, delayed-label performance, and alert lifecycle."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, ks_2samp

from scam_guard.config import get_settings, load_drift_config, load_model_config
from scam_guard.monitoring.alerts import sync_monitoring_alerts
from scam_guard.monitoring.db import (
    DriftReportRecord,
    FeedbackRecord,
    PredictionLog,
    get_session,
)
from scam_guard.monitoring.quality import evaluate_data_quality

os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("EVIDENTLY_DISABLE_TELEMETRY", "1")

_DRIFT_RUN_LOCK = threading.Lock()

MONITORING_STATES: tuple[str, ...] = (
    "HEALTHY",
    "INSUFFICIENT_DATA",
    "DATA_DRIFT_DETECTED",
    "DISAGREEMENT_ALERT",
    "INVESTIGATION_REQUIRED",
    "PERFORMANCE_DEGRADED",
    "RETRAIN_RECOMMENDED",
)

CONFIRMED_POSITIVE_STATUS = "CONFIRMED_FRAUD"
CONFIRMED_NEGATIVE_STATUS = "CONFIRMED_LEGIT"
CONFIRMED_STATUSES = {CONFIRMED_POSITIVE_STATUS, CONFIRMED_NEGATIVE_STATUS}
UNRESOLVED_STATUSES = {"PENDING_INVESTIGATION", "UNDER_INVESTIGATION", "UNKNOWN"}


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) using reference quantile bins."""
    if len(reference) == 0 or len(current) == 0:
        return 0.0
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_pct = np.clip(ref_counts / max(len(reference), 1), 1e-4, 1.0)
    cur_pct = np.clip(cur_counts / max(len(current), 1), 1e-4, 1.0)
    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def compute_cohens_d(reference: np.ndarray, current: np.ndarray) -> float:
    """Compute standardized mean difference (Cohen's d) between reference and current."""
    if len(reference) < 2 or len(current) < 2:
        return 0.0
    v1 = float(np.var(reference, ddof=1))
    v2 = float(np.var(current, ddof=1))
    n1, n2 = len(reference), len(current)
    pooled_var = ((n1 - 1) * v1 + (n2 - 1) * v2) / max(n1 + n2 - 2, 1)
    pooled_sd = float(np.sqrt(max(pooled_var, 0.0)))
    if pooled_sd < 1e-9:
        return 0.0
    return float((np.mean(current) - np.mean(reference)) / pooled_sd)


def benjamini_hochberg_adjust(pvalues: list[float]) -> list[float]:
    """Adjust raw p-values using Benjamini-Hochberg false discovery rate (BH-FDR)."""
    m = len(pvalues)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvalues), key=lambda x: x[1])
    raw_adj = [0.0] * m
    running_min = 1.0
    for rank_rev, (orig_idx, p) in enumerate(reversed(indexed)):
        rank = m - rank_rev
        q = min(running_min, float(p) * m / rank)
        q = max(0.0, min(1.0, q))
        raw_adj[orig_idx] = q
        running_min = q
    return raw_adj


def _safe_categorical_test(
    ref_series: pd.Series,
    cur_series: pd.Series,
    rare_min_prop: float = 0.01,
) -> tuple[float, bool, str]:
    """Run chi-square test with rare-category pooling and sparse-cell fallback."""
    ref_s = ref_series.astype(str)
    cur_s = cur_series.astype(str)
    ref_props = ref_s.value_counts(normalize=True)
    rare_cats = set(ref_props[ref_props < rare_min_prop].index)

    if rare_cats:
        ref_pooled = ref_s.where(~ref_s.isin(rare_cats), "__RARE_OTHER__")
        cur_pooled = cur_s.where(~cur_s.isin(rare_cats), "__RARE_OTHER__")
    else:
        ref_pooled = ref_s
        cur_pooled = cur_s

    all_cats = sorted(set(ref_pooled.unique()) | set(cur_pooled.unique()))
    ref_freq = ref_pooled.value_counts().reindex(all_cats, fill_value=0).to_numpy()
    cur_freq = cur_pooled.value_counts().reindex(all_cats, fill_value=0).to_numpy()
    contingency = np.vstack([ref_freq, cur_freq])
    nonzero_cols = contingency.sum(axis=0) > 0
    contingency = contingency[:, nonzero_cols]

    if contingency.shape[1] < 2:
        return 1.0, False, "single_category"

    chi2, p_val, _, expected = chi2_contingency(contingency)
    min_exp = float(np.min(expected))
    if min_exp < 5.0:
        if contingency.shape == (2, 2):
            _, p_exact = fisher_exact(contingency)
            return float(p_exact), True, "fisher_exact_sparse_fallback"
        # Group all columns with small expected counts into a single tail bucket
        small_mask = np.min(expected, axis=0) < 5.0
        if np.sum(~small_mask) >= 1 and np.sum(small_mask) >= 2:
            major = contingency[:, ~small_mask]
            tail = contingency[:, small_mask].sum(axis=1, keepdims=True)
            grouped = np.hstack([major, tail])
            if grouped.shape[1] >= 2:
                _, p_g, _, exp_g = chi2_contingency(grouped)
                if float(np.min(exp_g)) >= 5.0:
                    return float(p_g), True, "chi2_rare_bucketed"
        return float(p_val), True, "chi2_sparse_warning"

    return float(p_val), False, "chi2_standard"


def _generate_evidently_html(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    monitored_cols: list[str],
    reports_dir: Path,
) -> str:
    """Generate an interactive Evidently DataDriftPreset HTML report into reports/."""
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        reports_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = reports_dir / f"drift_report_{stamp}.html"

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref_df[monitored_cols], current_data=cur_df[monitored_cols])
        report.save_html(str(out_path))
        return str(out_path)
    except Exception:
        return ""


def _compute_quadrant_breakdown(
    current_df: pd.DataFrame,
    disagreement_flags: np.ndarray | list[bool] | None = None,
) -> dict[str, Any]:
    """Compute all-4-quadrant distribution and asymmetric disagreement rates."""
    n = max(len(current_df), 1)
    quads = ["HIGH_XGB_HIGH_ISO", "HIGH_XGB_LOW_ISO", "LOW_XGB_HIGH_ISO", "LOW_XGB_LOW_ISO"]
    quad_counts = {q: 0 for q in quads}

    if "quadrant" in current_df.columns and len(current_df) > 0:
        vc = current_df["quadrant"].astype(str).value_counts()
        for q in quads:
            quad_counts[q] = int(vc.get(q, 0))
        low_xgb_high_iso_rate = quad_counts["LOW_XGB_HIGH_ISO"] / n
        high_xgb_low_iso_rate = quad_counts["HIGH_XGB_LOW_ISO"] / n
    else:
        if disagreement_flags is not None and len(disagreement_flags) > 0:
            low_xgb_high_iso_rate = float(np.mean(np.asarray(disagreement_flags, dtype=float)))
        elif "layer_disagreement" in current_df.columns and len(current_df) > 0:
            low_xgb_high_iso_rate = float(current_df["layer_disagreement"].astype(float).mean())
        else:
            low_xgb_high_iso_rate = 0.0
        high_xgb_low_iso_rate = 0.0

    return {
        "quadrant_counts": quad_counts,
        "quadrant_rates": {q: round(quad_counts[q] / n, 5) for q in quads},
        "low_xgb_high_iso_rate": round(float(low_xgb_high_iso_rate), 5),
        "high_xgb_low_iso_rate": round(float(high_xgb_low_iso_rate), 5),
        "total_disagreement_rate": round(float(low_xgb_high_iso_rate + high_xgb_low_iso_rate), 5),
    }


def evaluate_verified_performance(
    database_url: str | None = None,
    min_confirmed_samples: int = 20,
    min_confirmed_positives: int = 5,
    maturity_hours: int = 24,
    min_precision: float = 0.35,
    min_recall: float = 0.45,
) -> dict[str, Any]:
    """Compute selection-bias-aware verified performance on latest versioned confirmed labels."""
    now_utc = datetime.now(timezone.utc)
    maturity_cutoff = now_utc.replace(tzinfo=None) - timedelta(hours=maturity_hours)

    with get_session(database_url) as session:
        total_predictions = int(session.query(PredictionLog.id).count())
        mature_predictions = int(
            session.query(PredictionLog.id)
            .filter(PredictionLog.scored_at <= maturity_cutoff)
            .count()
        )
        fb_all = (
            session.query(FeedbackRecord, PredictionLog)
            .join(PredictionLog, FeedbackRecord.transaction_id == PredictionLog.transaction_id)
            .order_by(FeedbackRecord.transaction_id.asc(), FeedbackRecord.feedback_version.desc(), FeedbackRecord.id.desc())
            .all()
        )

    latest_by_tx: dict[str, tuple[FeedbackRecord, PredictionLog]] = {}
    for fb, pred in fb_all:
        if fb.transaction_id not in latest_by_tx:
            latest_by_tx[fb.transaction_id] = (fb, pred)

    confirmed_fraud = 0
    confirmed_legit = 0
    mature_confirmed_total = 0
    unresolved_count = 0
    intervened_labeled = 0
    approved_labeled = 0
    tp = fp = fn = tn = 0

    for fb, pred in latest_by_tx.values():
        st = str(fb.verified_status).upper()
        is_intervened = pred.decision in {"HARD_BLOCK", "MANUAL_REVIEW", "STEP_UP_AUTH"}
        scored_naive = (
            pred.scored_at.replace(tzinfo=None)
            if pred.scored_at.tzinfo is None
            else pred.scored_at.astimezone(timezone.utc).replace(tzinfo=None)
        )
        is_mature = scored_naive <= maturity_cutoff
        if st == CONFIRMED_POSITIVE_STATUS:
            confirmed_fraud += 1
            if is_mature:
                mature_confirmed_total += 1
            if is_intervened:
                tp += 1
                intervened_labeled += 1
            else:
                fn += 1
                approved_labeled += 1
        elif st == CONFIRMED_NEGATIVE_STATUS:
            confirmed_legit += 1
            if is_mature:
                mature_confirmed_total += 1
            if is_intervened:
                fp += 1
                intervened_labeled += 1
            else:
                tn += 1
                approved_labeled += 1
        else:
            unresolved_count += 1

    confirmed_total = confirmed_fraud + confirmed_legit
    label_coverage = confirmed_total / max(total_predictions, 1)
    mature_coverage = mature_confirmed_total / max(mature_predictions, 1) if mature_predictions > 0 else 0.0
    intervened_share_of_labels = intervened_labeled / max(confirmed_total, 1)

    selection_bias_warning = bool(
        confirmed_total > 0 and (intervened_share_of_labels > 0.70 or approved_labeled < 5)
    )
    sufficient_labels = bool(
        confirmed_total >= min_confirmed_samples and confirmed_fraud >= min_confirmed_positives
    )
    insufficient_reasons: list[str] = []
    if confirmed_total < min_confirmed_samples:
        insufficient_reasons.append(
            f"Confirmed labels {confirmed_total} < required {min_confirmed_samples}."
        )
    if confirmed_fraud < min_confirmed_positives:
        insufficient_reasons.append(
            f"Confirmed fraud positives {confirmed_fraud} < required {min_confirmed_positives}."
        )

    precision = round(tp / max(tp + fp, 1), 4) if (tp + fp) > 0 else None
    recall = round(tp / max(tp + fn, 1), 4) if (tp + fn) > 0 else None

    degraded = False
    degradation_reasons: list[str] = []
    if sufficient_labels:
        if precision is not None and precision < min_precision:
            degraded = True
            degradation_reasons.append(
                f"Verified intervention precision {precision:.3f} < {min_precision:.3f} (n={confirmed_total})."
            )
        if recall is not None and recall < min_recall:
            degraded = True
            degradation_reasons.append(
                f"Verified intervention recall {recall:.3f} < {min_recall:.3f} (positives={confirmed_fraud})."
            )

    if not sufficient_labels:
        eval_status = "INSUFFICIENT_EVIDENCE"
    elif degraded:
        eval_status = "DEGRADED"
    else:
        eval_status = "HEALTHY"

    return {
        "evaluation_status": eval_status,
        "evaluated": sufficient_labels,
        "total_predictions": total_predictions,
        "mature_predictions": mature_predictions,
        "mature_confirmed_count": mature_confirmed_total,
        "maturity_hours": maturity_hours,
        "total_feedback_events": len(fb_all),
        "unique_labeled_transactions": len(latest_by_tx),
        "confirmed_count": confirmed_total,
        "confirmed_fraud_count": confirmed_fraud,
        "confirmed_legit_count": confirmed_legit,
        "unresolved_count": unresolved_count,
        "label_coverage_rate": round(label_coverage, 5),
        "mature_cohort_coverage_rate": round(mature_coverage, 5),
        "intervened_labeled_count": intervened_labeled,
        "approved_labeled_count": approved_labeled,
        "intervened_share_of_labels": round(intervened_share_of_labels, 5),
        "selection_bias_warning": selection_bias_warning,
        "sufficient_for_perf_gate": sufficient_labels,
        "insufficient_evidence_reasons": insufficient_reasons,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "verified_precision": precision,
        "verified_recall": recall,
        "degraded": degraded,
        "degradation_reasons": degradation_reasons,
        "disclosure": (
            "Unresolved/pending feedback is excluded from confirmed outcomes. "
            "When evaluation_status is INSUFFICIENT_EVIDENCE, degraded=False must NOT be interpreted as healthy performance. "
            "Verified recall is unbiased only if approved transactions receive random-audit feedback."
        ),
    }


def evaluate_drift_dataframes(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    disagreement_flags: np.ndarray | list[bool] | None = None,
    generate_html: bool = True,
    reports_dir: Path | None = None,
    duplicate_rate: float = 0.0,
    verified_performance: dict[str, Any] | None = None,
    consecutive_drift_cycles: int = 0,
    is_independent_window: bool = True,
) -> dict[str, Any]:
    """Run statistical + FDR-adjusted + data-quality + 4-quadrant drift monitoring."""
    drift_cfg = load_drift_config()
    d_sec = drift_cfg["drift"]
    t_sec = drift_cfg["thresholds"]

    num_cols = list(d_sec["monitored_numeric_features"])
    cat_cols = list(d_sec["monitored_categorical_features"])
    ks_alpha = float(d_sec["ks_alpha"])
    psi_thr = float(d_sec["psi_threshold"])
    cohens_d_thr = float(d_sec.get("cohens_d_threshold", 0.25))
    cat_thr = float(d_sec["categorical_shift_threshold"])
    tvd_thr = float(d_sec.get("tvd_threshold", 0.10))
    miss_thr = float(d_sec.get("missingness_shift_threshold", 0.05))

    quality_report = evaluate_data_quality(
        current_df=current_df,
        reference_df=reference_df,
        duplicate_rate=duplicate_rate,
    )

    feature_details: dict[str, Any] = {}
    tested_cols: list[str] = []
    raw_pvalues: list[float] = []

    for col in num_cols:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_missing = float(reference_df[col].isna().mean()) if len(reference_df) > 0 else 0.0
        cur_missing = float(current_df[col].isna().mean()) if len(current_df) > 0 else 0.0
        miss_shift = abs(cur_missing - ref_missing)

        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            feature_details[col] = {
                "type": "numeric",
                "ref_missing_rate": round(ref_missing, 5),
                "cur_missing_rate": round(cur_missing, 5),
                "missingness_shift": round(miss_shift, 5),
                "drifted": bool(miss_shift >= miss_thr),
                "drift_reason": "missingness_only" if miss_shift >= miss_thr else "insufficient_non_null",
            }
            continue

        ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)
        psi_val = compute_psi(ref_vals, cur_vals)
        cohens_d = compute_cohens_d(ref_vals, cur_vals)

        tested_cols.append(col)
        raw_pvalues.append(float(ks_p))
        feature_details[col] = {
            "type": "numeric",
            "ref_mean": round(float(np.mean(ref_vals)), 3),
            "cur_mean": round(float(np.mean(cur_vals)), 3),
            "ks_stat": round(float(ks_stat), 5),
            "ks_pvalue": round(float(ks_p), 6),
            "fdr_qvalue": 1.0,
            "psi": round(float(psi_val), 5),
            "cohens_d": round(float(cohens_d), 4),
            "ref_missing_rate": round(ref_missing, 5),
            "cur_missing_rate": round(cur_missing, 5),
            "missingness_shift": round(miss_shift, 5),
            "drifted": False,
        }

    for col in cat_cols:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_missing = float(reference_df[col].isna().mean()) if len(reference_df) > 0 else 0.0
        cur_missing = float(current_df[col].isna().mean()) if len(current_df) > 0 else 0.0
        miss_shift = abs(cur_missing - ref_missing)

        ref_nonnull = reference_df[col].dropna().astype(str)
        cur_nonnull = current_df[col].dropna().astype(str)
        if len(ref_nonnull) == 0 or len(cur_nonnull) == 0:
            feature_details[col] = {
                "type": "categorical",
                "ref_missing_rate": round(ref_missing, 5),
                "cur_missing_rate": round(cur_missing, 5),
                "missingness_shift": round(miss_shift, 5),
                "drifted": bool(miss_shift >= miss_thr),
            }
            continue

        ref_counts = ref_nonnull.value_counts(normalize=True)
        cur_counts = cur_nonnull.value_counts(normalize=True)
        all_cats = sorted(set(ref_counts.index) | set(cur_counts.index))
        unseen_cats = sorted(set(cur_counts.index) - set(ref_counts.index))

        p_val, sparse_warn, test_method = _safe_categorical_test(ref_nonnull, cur_nonnull)
        max_prop_shift = max(
            abs(float(cur_counts.get(cat, 0.0)) - float(ref_counts.get(cat, 0.0)))
            for cat in all_cats
        )
        tvd = 0.5 * sum(
            abs(float(cur_counts.get(cat, 0.0)) - float(ref_counts.get(cat, 0.0)))
            for cat in all_cats
        )

        tested_cols.append(col)
        raw_pvalues.append(float(p_val))
        feature_details[col] = {
            "type": "categorical",
            "max_proportion_shift": round(float(max_prop_shift), 5),
            "total_variation_distance": round(float(tvd), 5),
            "chi2_pvalue": round(float(p_val), 6),
            "fdr_qvalue": 1.0,
            "test_method": test_method,
            "sparse_warning": sparse_warn,
            "unseen_categories": unseen_cats,
            "ref_missing_rate": round(ref_missing, 5),
            "cur_missing_rate": round(cur_missing, 5),
            "missingness_shift": round(miss_shift, 5),
            "drifted": False,
        }

    # Apply Benjamini-Hochberg FDR across all monitored features
    qvalues = benjamini_hochberg_adjust(raw_pvalues)
    drifted_features: list[str] = []
    missingness_drifted: list[str] = []

    for col, q_val in zip(tested_cols, qvalues):
        info = feature_details[col]
        info["fdr_qvalue"] = round(float(q_val), 6)
        miss_drift = info["missingness_shift"] >= miss_thr
        if miss_drift:
            missingness_drifted.append(col)

        if info["type"] == "numeric":
            stat_sig = q_val < ks_alpha
            eff_sig = (info["psi"] >= psi_thr) or (abs(info["cohens_d"]) >= cohens_d_thr)
            is_drifted = bool((stat_sig and eff_sig) or miss_drift)
        else:
            stat_sig = q_val < ks_alpha
            eff_sig = (info["max_proportion_shift"] >= cat_thr) or (info["total_variation_distance"] >= tvd_thr)
            is_drifted = bool((stat_sig and eff_sig) or miss_drift)

        info["drifted"] = is_drifted
        if is_drifted:
            drifted_features.append(col)

    for col, info in feature_details.items():
        if col not in tested_cols and info.get("drifted") and col not in drifted_features:
            drifted_features.append(col)
            if info.get("missingness_shift", 0.0) >= miss_thr:
                missingness_drifted.append(col)

    total_monitored = len(feature_details)
    drifted_count = len(drifted_features)
    drift_share = float(drifted_count / max(total_monitored, 1))

    quad_info = _compute_quadrant_breakdown(current_df, disagreement_flags=disagreement_flags)
    disagreement_rate = quad_info["low_xgb_high_iso_rate"]
    high_low_rate = quad_info["high_xgb_low_iso_rate"]

    warn_share = float(t_sec["warning_drift_share"])
    crit_share = float(t_sec["critical_drift_share"])
    warn_dis = float(t_sec["warning_disagreement_rate"])
    crit_dis = float(t_sec["critical_disagreement_rate"])
    warn_high_low = float(t_sec.get("warning_high_xgb_low_iso_rate", 0.15))
    sustained_cycles_req = int(t_sec.get("sustained_drift_cycles_for_retrain", 3))

    dataset_drift_detected = bool(drift_share >= warn_share)
    perf = verified_performance or {"degraded": False, "sufficient_for_perf_gate": False, "degradation_reasons": []}
    perf_degraded = bool(perf.get("degraded", False))
    qual_sev = quality_report["severity"]

    # 7-state evidence-based status engine
    # Sustained critical streak only advances on independent windows meeting critical_drift_share.
    effective_critical_streak = (
        consecutive_drift_cycles + 1
        if (drift_share >= crit_share and is_independent_window)
        else consecutive_drift_cycles
    )
    retrain_reasons: list[str] = []
    if qual_sev == "CRITICAL":
        status = "INVESTIGATION_REQUIRED"
    elif perf_degraded and (drift_share >= warn_share or disagreement_rate >= warn_dis):
        status = "RETRAIN_RECOMMENDED"
        retrain_reasons.append("Verified fraud performance degraded alongside distribution/disagreement shift.")
        retrain_reasons.extend(perf.get("degradation_reasons", []))
    elif perf_degraded:
        status = "PERFORMANCE_DEGRADED"
    elif drift_share >= crit_share and (
        disagreement_rate >= warn_dis or effective_critical_streak >= sustained_cycles_req
    ):
        status = "RETRAIN_RECOMMENDED"
        if disagreement_rate >= warn_dis:
            retrain_reasons.append("Critical FDR-adjusted covariate drift coincided with elevated Layer 1/Layer 2 disagreement.")
        else:
            retrain_reasons.append(f"Sustained critical covariate drift across {effective_critical_streak} independent windows.")
    elif drift_share >= warn_share and disagreement_rate >= crit_dis:
        status = "INVESTIGATION_REQUIRED"
    elif drift_share >= warn_share:
        status = "DATA_DRIFT_DETECTED"
    elif disagreement_rate >= crit_dis and qual_sev == "WARNING":
        status = "INVESTIGATION_REQUIRED"
    elif disagreement_rate >= warn_dis or high_low_rate >= warn_high_low:
        status = "DISAGREEMENT_ALERT"
    elif qual_sev == "WARNING":
        status = "INVESTIGATION_REQUIRED"
    else:
        status = "HEALTHY"

    retrain_recommended = status == "RETRAIN_RECOMMENDED"
    retraining_recommendation = {
        "recommended": retrain_recommended,
        "urgency": "HIGH" if (perf_degraded and drift_share >= crit_share) else ("MEDIUM" if retrain_recommended else "NONE"),
        "auto_retrain_enabled": False,
        "human_approval_required": True,
        "reasons": retrain_reasons,
        "prerequisites": [
            "Verify data quality / pipeline integrity before extracting training snapshots.",
            "Confirm sufficient unbiased verified labels across both intervened and approved cohorts.",
            "Validate candidate model on holdout and unseen archetypes before manual promotion.",
        ],
    }

    html_path = ""
    if generate_html:
        settings = get_settings()
        r_dir = reports_dir or settings.resolve_path(drift_cfg["monitoring"]["reports_dir"])
        cols_present = [c for c in (num_cols + cat_cols) if c in reference_df.columns and c in current_df.columns]
        html_path = _generate_evidently_html(reference_df, current_df, cols_present, r_dir)

    return {
        "checked_at": datetime.now(timezone.utc),
        "window_size": int(len(current_df)),
        "status": status,
        "dataset_drift_detected": dataset_drift_detected,
        "drifted_features_count": drifted_count,
        "total_monitored_features": total_monitored,
        "drifted_features_share": round(drift_share, 5),
        "drifted_features": drifted_features,
        "layer_disagreement_rate": round(disagreement_rate, 5),
        "data_quality": quality_report,
        "quadrant_breakdown": quad_info,
        "verified_performance": perf,
        "retraining_recommendation": retraining_recommendation,
        "report_html_path": html_path,
        "details": {
            "fdr_method": "benjamini_hochberg",
            "features": feature_details,
            "missingness_drifted_features": missingness_drifted,
            "data_quality": quality_report,
            "quadrant_breakdown": quad_info,
            "verified_performance": perf,
            "retraining_recommendation": retraining_recommendation,
            "thresholds": t_sec,
            "note": (
                "Covariate drift or layer disagreement alone triggers investigation/alerts; "
                "retraining is only recommended with sustained multi-signal evidence or verified performance drop and never runs automatically."
            ),
        },
    }


def _build_active_signals(
    result: dict[str, Any],
    thresholds_cfg: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Map monitoring result into normalized alert signals using drift_config.yaml thresholds."""
    t_sec = thresholds_cfg if thresholds_cfg is not None else load_drift_config()["thresholds"]
    crit_share = float(t_sec["critical_drift_share"])
    warn_dis = float(t_sec["warning_disagreement_rate"])
    crit_dis = float(t_sec["critical_disagreement_rate"])
    warn_high_low = float(t_sec.get("warning_high_xgb_low_iso_rate", 0.15))

    signals: dict[str, dict[str, Any]] = {}
    qual = result.get("data_quality", {})
    if qual.get("severity") in {"WARNING", "CRITICAL"}:
        codes = [f.get("code", "QUALITY_ISSUE") for f in qual.get("findings", [])]
        signals["data_quality"] = {
            "triggered": True,
            "alert_type": "data_quality",
            "severity": qual["severity"],
            "title": "Input Data Quality Anomaly",
            "explanation": {
                "message": f"Quality issues detected: {', '.join(codes)}",
                "findings": qual.get("findings", []),
            },
        }
    if result.get("dataset_drift_detected"):
        sev = "CRITICAL" if float(result["drifted_features_share"]) >= crit_share else "WARNING"
        signals["data_drift"] = {
            "triggered": True,
            "alert_type": "data_drift",
            "severity": sev,
            "title": "FDR-Adjusted Covariate Drift",
            "explanation": {
                "message": (
                    f"{result['drifted_features_count']}/{result['total_monitored_features']} "
                    f"features drifted ({', '.join(result['drifted_features'])})"
                ),
                "drifted_features": result["drifted_features"],
                "share": result["drifted_features_share"],
            },
        }
    dis_rate = float(result.get("layer_disagreement_rate", 0.0))
    qb = result.get("quadrant_breakdown", {})
    high_low_rate = float(qb.get("high_xgb_low_iso_rate", 0.0))
    if dis_rate >= warn_dis or high_low_rate >= warn_high_low:
        sev = "CRITICAL" if dis_rate >= crit_dis else "WARNING"
        signals["layer_disagreement"] = {
            "triggered": True,
            "alert_type": "layer_disagreement",
            "severity": sev,
            "title": "Layer 1 / Layer 2 Disagreement Spike",
            "explanation": {
                "message": (
                    f"LOW_XGB_HIGH_ISO={dis_rate:.2%}, HIGH_XGB_LOW_ISO={high_low_rate:.2%}"
                ),
                "quadrant_breakdown": qb,
            },
        }
    perf = result.get("verified_performance", {})
    if perf.get("degraded"):
        signals["performance_degradation"] = {
            "triggered": True,
            "alert_type": "performance_degradation",
            "severity": "CRITICAL",
            "title": "Verified Fraud Performance Degraded",
            "explanation": {
                "message": "; ".join(perf.get("degradation_reasons", [])),
                "verified_performance": perf,
            },
        }
    rec = result.get("retraining_recommendation", {})
    if rec.get("recommended"):
        signals["retrain_recommended"] = {
            "triggered": True,
            "alert_type": "retrain_recommended",
            "severity": "CRITICAL",
            "title": "Human-Reviewed Retraining Recommended",
            "explanation": {
                "message": "; ".join(rec.get("reasons", [])),
                "retraining_recommendation": rec,
            },
        }
    return signals


def compute_window_fingerprint(rows_asc: list[PredictionLog]) -> str:
    """Compute deterministic SHA-256 fingerprint over ordered (id, transaction_id) pairs."""
    digest = hashlib.sha256()
    for r in rows_asc:
        digest.update(f"{int(r.id)}:{r.transaction_id}|".encode("utf-8"))
    return digest.hexdigest()


def run_drift_analysis(
    min_window_rows: int | None = None,
    max_window_rows: int | None = None,
    database_url: str | None = None,
    generate_html: bool = True,
    min_new_rows_for_independent_window: int | None = None,
) -> dict[str, Any]:
    """Pull recent scored transactions, enforce window independence, evaluate 7-state monitoring, and persist report."""
    settings = get_settings()
    model_cfg = load_model_config()
    drift_cfg = load_drift_config()
    d_sec = drift_cfg["drift"]
    t_sec = drift_cfg["thresholds"]

    min_rows = min_window_rows or settings.min_drift_window_rows or int(d_sec["min_window_rows"])
    max_rows = max_window_rows or int(d_sec["max_window_rows"])
    min_new_req = (
        int(min_new_rows_for_independent_window)
        if min_new_rows_for_independent_window is not None
        else int(d_sec.get("min_new_rows_for_independent_window", 25))
    )
    crit_share = float(t_sec["critical_drift_share"])

    ref_path = settings.resolve_path(model_cfg["data"]["reference_path"])
    if not ref_path.exists():
        raise FileNotFoundError(
            f"Reference dataset missing at {ref_path}. Run training pipeline first."
        )

    with _DRIFT_RUN_LOCK:
        with get_session(database_url) as session:
            rows = (
                session.query(PredictionLog)
                .order_by(PredictionLog.id.desc())
                .limit(max_rows)
                .all()
            )
            prev_reports = (
                session.query(DriftReportRecord)
                .order_by(DriftReportRecord.id.desc())
                .limit(50)
                .all()
            )

        perf = evaluate_verified_performance(
            database_url=database_url,
            min_confirmed_samples=int(t_sec.get("min_confirmed_feedback_samples", 20)),
            min_confirmed_positives=int(t_sec.get("min_confirmed_fraud_positives", 5)),
            maturity_hours=int(t_sec.get("feedback_maturity_hours", 24)),
            min_precision=float(t_sec.get("min_verified_precision", 0.35)),
            min_recall=float(t_sec.get("min_verified_recall", 0.45)),
        )

        if len(rows) < min_rows:
            return {
                "checked_at": datetime.now(timezone.utc),
                "window_size": len(rows),
                "status": "INSUFFICIENT_DATA",
                "dataset_drift_detected": False,
                "drifted_features_count": 0,
                "total_monitored_features": 0,
                "drifted_features_share": 0.0,
                "drifted_features": [],
                "layer_disagreement_rate": 0.0,
                "data_quality": {"status": "INSUFFICIENT_DATA", "severity": "NONE", "issues": []},
                "quadrant_breakdown": {},
                "verified_performance": perf,
                "retraining_recommendation": {"recommended": False, "urgency": "NONE", "auto_retrain_enabled": False, "reasons": []},
                "window_fingerprint": None,
                "is_independent_window": False,
                "window_metadata": {"reason": "insufficient_rows", "window_size": len(rows), "min_required": min_rows},
                "report_html_path": "",
                "alert_sync": {"created_alert_ids": [], "updated_alert_ids": [], "suppressed_alert_ids": [], "resolved_alert_ids": []},
                "details": {
                    "message": f"Need at least {min_rows} scored transactions in DB (currently {len(rows)}).",
                    "verified_performance": perf,
                },
            }

        rows_asc = list(reversed(rows))
        window_fp = compute_window_fingerprint(rows_asc)
        min_pred_id = int(rows_asc[0].id)
        max_pred_id = int(rows_asc[-1].id)
        min_scored_at = rows_asc[0].scored_at
        max_scored_at = rows_asc[-1].scored_at

        # Ignore legacy rows without fingerprints and non-qualifying overlapping checks
        latest_fingerprinted = next(
            (pr for pr in prev_reports if getattr(pr, "window_fingerprint", None)),
            None,
        )
        latest_qualifying = next(
            (
                pr
                for pr in prev_reports
                if getattr(pr, "window_fingerprint", None) and bool(getattr(pr, "is_independent_window", False))
            ),
            None,
        )
        is_duplicate_window = bool(
            latest_fingerprinted is not None and latest_fingerprinted.window_fingerprint == window_fp
        )
        if latest_qualifying is None:
            new_rows_count = len(rows_asc)
            is_independent_window = not is_duplicate_window
        else:
            prev_max_id = int(latest_qualifying.max_prediction_id or 0)
            new_rows_count = sum(1 for r in rows_asc if int(r.id) > prev_max_id)
            is_independent_window = bool((not is_duplicate_window) and (new_rows_count >= min_new_req))

        # Sustained critical drift streak counts only qualifying fingerprinted windows >= critical_drift_share
        consecutive_critical_drift = 0
        for pr in prev_reports:
            if not getattr(pr, "window_fingerprint", None) or not bool(getattr(pr, "is_independent_window", False)):
                continue
            if float(pr.drifted_features_share) >= crit_share and pr.status != "INVESTIGATION_REQUIRED":
                consecutive_critical_drift += 1
            else:
                break

        cur_df = pd.DataFrame(
            [
                {
                    "amount": r.amount,
                    "avg_amount_30d": r.avg_amount_30d,
                    "tx_count_10m": r.tx_count_10m,
                    "tx_count_24h": r.tx_count_24h,
                    "seconds_since_last_tx": r.seconds_since_last_tx,
                    "account_age_days": r.account_age_days,
                    "channel": r.channel,
                    "merchant_category": r.merchant_category,
                    "device_id": r.device_id,
                    "ip_country": r.ip_country,
                    "quadrant": r.quadrant,
                    "layer_disagreement": r.layer_disagreement,
                    "timestamp": r.timestamp,
                }
                for r in rows_asc
            ]
        )
        ref_df = pd.read_parquet(ref_path)

        result = evaluate_drift_dataframes(
            reference_df=ref_df,
            current_df=cur_df,
            disagreement_flags=cur_df["layer_disagreement"].to_numpy(dtype=bool),
            generate_html=generate_html and (not is_duplicate_window),
            verified_performance=perf,
            consecutive_drift_cycles=consecutive_critical_drift,
            is_independent_window=is_independent_window,
        )

        window_meta = {
            "window_fingerprint": window_fp,
            "min_prediction_id": min_pred_id,
            "max_prediction_id": max_pred_id,
            "min_scored_at": min_scored_at.isoformat() if min_scored_at else None,
            "max_scored_at": max_scored_at.isoformat() if max_scored_at else None,
            "new_rows_count": new_rows_count,
            "min_new_rows_for_independent_window": min_new_req,
            "is_duplicate_window": is_duplicate_window,
            "is_independent_window": is_independent_window,
            "prior_qualifying_critical_streak": consecutive_critical_drift,
        }
        result["window_fingerprint"] = window_fp
        result["is_independent_window"] = is_independent_window
        result["window_metadata"] = window_meta
        result["details"]["window_metadata"] = window_meta
        if is_duplicate_window and latest_fingerprinted is not None and not result["report_html_path"]:
            result["report_html_path"] = getattr(latest_fingerprinted, "report_html_path", "") or ""

        alert_sync = sync_monitoring_alerts(
            active_signals=_build_active_signals(result, thresholds_cfg=t_sec),
            cooldown_minutes=int(t_sec.get("alert_cooldown_minutes", 15)),
            database_url=database_url,
            advance_window_counter=is_independent_window,
        )
        result["alert_sync"] = alert_sync
        result["details"]["alert_sync"] = alert_sync

        if not is_duplicate_window:
            with get_session(database_url) as session:
                session.add(
                    DriftReportRecord(
                        checked_at=result["checked_at"],
                        window_size=result["window_size"],
                        status=result["status"],
                        seven_state_status=result["status"],
                        dataset_drift_detected=result["dataset_drift_detected"],
                        drifted_features_count=result["drifted_features_count"],
                        total_monitored_features=result["total_monitored_features"],
                        drifted_features_share=result["drifted_features_share"],
                        drifted_features_json=json.dumps(result["drifted_features"]),
                        layer_disagreement_rate=result["layer_disagreement_rate"],
                        window_fingerprint=window_fp,
                        min_prediction_id=min_pred_id,
                        max_prediction_id=max_pred_id,
                        min_scored_at=min_scored_at,
                        max_scored_at=max_scored_at,
                        new_rows_count=new_rows_count,
                        is_independent_window=is_independent_window,
                        report_html_path=result["report_html_path"],
                        details_json=json.dumps(result["details"], default=str),
                        signals_json=json.dumps(alert_sync, default=str),
                        data_quality_json=json.dumps(result["data_quality"], default=str),
                        disagreement_metrics_json=json.dumps(result["quadrant_breakdown"], default=str),
                        verified_perf_json=json.dumps(result["verified_performance"], default=str),
                        retraining_recommendation_json=json.dumps(result["retraining_recommendation"], default=str),
                    )
                )

        return result


def get_latest_drift_report(database_url: str | None = None) -> dict[str, Any]:
    """Fetch the most recent persisted drift report from the database."""
    with get_session(database_url) as session:
        rec = session.query(DriftReportRecord).order_by(DriftReportRecord.id.desc()).first()
        if rec is None:
            return {
                "checked_at": None,
                "window_size": 0,
                "status": "INSUFFICIENT_DATA",
                "dataset_drift_detected": False,
                "drifted_features_count": 0,
                "total_monitored_features": 0,
                "drifted_features_share": 0.0,
                "drifted_features": [],
                "layer_disagreement_rate": 0.0,
                "data_quality": {},
                "quadrant_breakdown": {},
                "verified_performance": {},
                "retraining_recommendation": {"recommended": False, "urgency": "NONE", "auto_retrain_enabled": False},
                "report_html_path": "",
                "details": {"message": "No drift checks have been executed yet."},
            }
        details = json.loads(rec.details_json)
        return {
            "checked_at": rec.checked_at,
            "window_size": rec.window_size,
            "status": rec.status,
            "dataset_drift_detected": rec.dataset_drift_detected,
            "drifted_features_count": rec.drifted_features_count,
            "total_monitored_features": rec.total_monitored_features,
            "drifted_features_share": rec.drifted_features_share,
            "drifted_features": json.loads(rec.drifted_features_json),
            "layer_disagreement_rate": rec.layer_disagreement_rate,
            "data_quality": details.get("data_quality", {}),
            "quadrant_breakdown": details.get("quadrant_breakdown", {}),
            "verified_performance": details.get("verified_performance", {}),
            "retraining_recommendation": details.get(
                "retraining_recommendation",
                {"recommended": bool(getattr(rec, "retrain_recommended", False)), "auto_retrain_enabled": False},
            ),
            "window_fingerprint": getattr(rec, "window_fingerprint", None),
            "is_independent_window": bool(getattr(rec, "is_independent_window", True)),
            "window_metadata": details.get("window_metadata", {}),
            "report_html_path": rec.report_html_path,
            "details": details,
        }


def get_drift_history(limit: int = 30, database_url: str | None = None) -> list[dict[str, Any]]:
    """Return recent drift check history for trend visualization."""
    with get_session(database_url) as session:
        recs = (
            session.query(DriftReportRecord)
            .order_by(DriftReportRecord.id.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "checked_at": r.checked_at.isoformat(),
                "window_size": r.window_size,
                "status": r.status,
                "quality_status": json.loads(getattr(r, "data_quality_json", "{}") or "{}").get("status", "OK"),
                "retrain_recommended": bool(
                    json.loads(getattr(r, "retraining_recommendation_json", "{}") or "{}").get("recommended", False)
                ),
                "dataset_drift_detected": r.dataset_drift_detected,
                "drifted_features_count": r.drifted_features_count,
                "drifted_features_share": r.drifted_features_share,
                "layer_disagreement_rate": r.layer_disagreement_rate,
                "window_fingerprint": getattr(r, "window_fingerprint", None),
                "is_independent_window": bool(getattr(r, "is_independent_window", False)),
                "drifted_features": json.loads(r.drifted_features_json),
            }
            for r in reversed(recs)
        ]
