"""Phase 7C experimental suite: Causal v2 generation, LOAO unseen fraud, and Legitimate Anomaly Stress Tests."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".cache" / "matplotlib"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from scam_guard.config import get_project_root, load_model_config, load_thresholds_config
from scam_guard.data.challenge_legit import CHALLENGE_SCENARIOS, generate_legitimate_challenge_dataset
from scam_guard.data.generate_v2 import FRAUD_ARCHETYPES, generate_causal_v2_dataset
from scam_guard.features.transformer import FeatureTransformer
from scam_guard.inference.fusion import fuse_batch
from scam_guard.training.evaluate import compute_binary_metrics, select_threshold_for_fpr
from scam_guard.training.train_anomaly import normalize_anomaly_scores
from scam_guard.training.train_xgb import _calibrate_prefit

SEEDS = [101, 202, 303]


def _compute_cost_with_realism(
    y_true: np.ndarray,
    decisions: np.ndarray,
    cost_cfg: dict[str, float],
    step_up_effectiveness: float = 1.0,
    manual_review_effectiveness: float = 1.0,
) -> float:
    """Compute business cost distinguishing intervention from fraud prevention effectiveness."""
    missed_cost = float(cost_cfg.get("missed_fraud_cost", 500.0))
    block_cost = float(cost_cfg.get("false_block_cost", 120.0))
    rev_cost = float(cost_cfg.get("manual_review_cost", 25.0))
    step_cost = float(cost_cfg.get("step_up_auth_cost", 5.0))

    fraud_approved = int(((y_true == 1) & (decisions == "APPROVE")).sum())
    fraud_step_up = int(((y_true == 1) & (decisions == "STEP_UP_AUTH")).sum())
    fraud_review = int(((y_true == 1) & (decisions == "MANUAL_REVIEW")).sum())

    legit_blocked = int(((y_true == 0) & (decisions == "HARD_BLOCK")).sum())
    total_review = int((decisions == "MANUAL_REVIEW").sum())
    total_step_up = int((decisions == "STEP_UP_AUTH").sum())

    effective_missed = (
        fraud_approved
        + fraud_step_up * (1.0 - step_up_effectiveness)
        + fraud_review * (1.0 - manual_review_effectiveness)
    )
    return round(
        effective_missed * missed_cost
        + legit_blocked * block_cost
        + total_review * rev_cost
        + total_step_up * step_cost,
        2,
    )


def _cluster_bootstrap_recall_ci(
    account_ids: np.ndarray,
    y_true: np.ndarray,
    caught_mask: np.ndarray,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, float]:
    """Customer-clustered bootstrap 95% CI for fraud recall."""
    fraud_idx = np.where(y_true == 1)[0]
    if len(fraud_idx) == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    rng = np.random.default_rng(seed)
    fraud_accts = account_ids[fraud_idx]
    unique_accts = np.unique(fraud_accts)
    acct_to_indices = {a: fraud_idx[fraud_accts == a] for a in unique_accts}
    n_clusters = len(unique_accts)

    recalls = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sampled_accts = rng.choice(unique_accts, size=n_clusters, replace=True)
        chosen_idx = np.concatenate([acct_to_indices[a] for a in sampled_accts])
        recalls[b] = float(caught_mask[chosen_idx].mean())

    return {
        "mean": round(float(caught_mask[fraud_idx].mean()), 5),
        "ci_low": round(float(np.quantile(recalls, 0.025)), 5),
        "ci_high": round(float(np.quantile(recalls, 0.975)), 5),
    }


def _train_and_score_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_thr: np.ndarray,
    y_thr: np.ndarray,
    model_cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Train XGBoost (cal + thr) and Isolation Forest (PCA vs no-PCA, pure val PR-AUC choice)."""
    xgb_cfg = model_cfg["supervised"]["xgboost"]
    target_fpr = float(model_cfg["supervised"]["target_fpr"])
    spw = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    xgb_raw = XGBClassifier(
        n_estimators=int(xgb_cfg["n_estimators"]),
        max_depth=int(xgb_cfg["max_depth"]),
        learning_rate=float(xgb_cfg["learning_rate"]),
        subsample=float(xgb_cfg["subsample"]),
        colsample_bytree=float(xgb_cfg["colsample_bytree"]),
        min_child_weight=int(xgb_cfg["min_child_weight"]),
        reg_lambda=float(xgb_cfg["reg_lambda"]),
        scale_pos_weight=spw,
        eval_metric=str(xgb_cfg["eval_metric"]),
        n_jobs=-1,
        random_state=seed,
        tree_method="hist",
    )
    xgb_raw.fit(X_train, y_train, eval_set=[(X_cal, y_cal)], verbose=False)
    xgb_cal = _calibrate_prefit(xgb_raw, X_cal, y_cal, method="sigmoid")
    xgb_thr_prob = xgb_cal.predict_proba(X_thr)[:, 1]
    xgb_thr = select_threshold_for_fpr(y_thr, xgb_thr_prob, target_fpr=target_fpr)

    # Layer 2: Isolation Forest trained strictly on legitimate training rows
    X_train_legit = X_train[y_train == 0]
    anom_cfg = model_cfg["unsupervised"]

    def _fit_iso(use_pca: bool) -> dict[str, Any]:
        steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]
        if use_pca:
            steps.append(("pca", PCA(n_components=float(anom_cfg["pca_variance"]), random_state=seed)))
        steps.append(
            (
                "isoforest",
                IsolationForest(
                    n_estimators=int(anom_cfg["n_estimators"]),
                    contamination=float(anom_cfg["contamination"]),
                    max_samples=anom_cfg["max_samples"],
                    random_state=seed,
                    n_jobs=-1,
                ),
            )
        )
        pipe = Pipeline(steps)
        pipe.fit(X_train_legit)
        cal_raw = -pipe.decision_function(X_cal)
        cal_legit = cal_raw[y_cal == 0]
        s_low = float(np.quantile(cal_legit, float(anom_cfg["score_quantile_low"])))
        s_high = float(np.quantile(cal_legit, float(anom_cfg["score_quantile_high"])))

        thr_scores = normalize_anomaly_scores(-pipe.decision_function(X_thr), s_low, s_high)
        iso_thr = float(np.quantile(thr_scores[y_thr == 0], float(anom_cfg["threshold_quantile"])))
        val_pr_auc = float(average_precision_score(y_thr, thr_scores)) if len(np.unique(y_thr)) > 1 else 0.0
        return {
            "variant": "with_pca" if use_pca else "without_pca",
            "pipe": pipe,
            "score_low": s_low,
            "score_high": s_high,
            "threshold": iso_thr,
            "val_pr_auc": val_pr_auc,
        }

    iso_no = _fit_iso(False)
    iso_pca = _fit_iso(True)
    # Task 8: Remove arbitrary 0.005 PCA tie-breaker bias; pick strictly on validation PR-AUC
    chosen_iso = iso_pca if iso_pca["val_pr_auc"] > iso_no["val_pr_auc"] else iso_no

    return {
        "xgb_raw": xgb_raw,
        "xgb_cal": xgb_cal,
        "xgb_threshold": xgb_thr,
        "iso_no_pca": iso_no,
        "iso_with_pca": iso_pca,
        "chosen_iso": chosen_iso,
    }


def _evaluate_slice(
    name: str,
    df_slice: pd.DataFrame,
    X_slice: np.ndarray,
    models: dict[str, Any],
    thr_cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Evaluate XGBoost-only, Isolation Forest-only, and Existing Hybrid Fusion on a slice."""
    y = df_slice["is_fraud"].to_numpy(dtype=int)
    accts = df_slice["account_id"].astype(str).to_numpy()
    cost_cfg = thr_cfg["business_costs"]
    dmap = thr_cfg["decisions"]
    mr_ratio = float(thr_cfg["fusion"]["xgb_manual_review_ratio"])

    t0 = time.perf_counter()
    xgb_probs = models["xgb_cal"].predict_proba(X_slice)[:, 1]
    xgb_ms = (time.perf_counter() - t0) * 1000.0

    iso_info = models["chosen_iso"]
    t1 = time.perf_counter()
    iso_scores = normalize_anomaly_scores(
        -iso_info["pipe"].decision_function(X_slice),
        iso_info["score_low"],
        iso_info["score_high"],
    )
    iso_ms = (time.perf_counter() - t1) * 1000.0

    xgb_thr = float(models["xgb_threshold"])
    iso_thr = float(iso_info["threshold"])

    xgb_metrics = compute_binary_metrics(y, xgb_probs, xgb_thr)
    iso_metrics = compute_binary_metrics(y, iso_scores, iso_thr)

    fused = fuse_batch(xgb_probs, iso_scores, xgb_thr, iso_thr, mr_ratio, dmap)
    decs = fused["decisions"]
    quads = fused["quadrants"]

    xgb_flagged = fused["xgb_flagged"]
    iso_flagged = fused["iso_flagged"]
    intervened = np.isin(decs, ["HARD_BLOCK", "MANUAL_REVIEW", "STEP_UP_AUTH"])
    hard_blocked = decs == "HARD_BLOCK"

    action_table = {}
    for act in ["APPROVE", "STEP_UP_AUTH", "MANUAL_REVIEW", "HARD_BLOCK"]:
        m = decs == act
        action_table[act] = {
            "total": int(m.sum()),
            "confirmed_fraud": int(((y == 1) & m).sum()),
            "confirmed_legit": int(((y == 0) & m).sum()),
        }

    fraud_mask = y == 1
    legit_mask = y == 0
    n_fraud = int(fraud_mask.sum())
    n_legit = int(legit_mask.sum())

    additional_by_iso = int((fraud_mask & (~xgb_flagged) & iso_flagged).sum())
    missed_by_both = int((fraud_mask & (~xgb_flagged) & (~iso_flagged)).sum())

    # Confidence intervals (clustered by account)
    xgb_ci = _cluster_bootstrap_recall_ci(accts, y, xgb_flagged, seed=seed)
    hyb_ci = _cluster_bootstrap_recall_ci(accts, y, intervened, seed=seed)

    # Standalone decisions for cost comparison
    xgb_only_decs = np.where(xgb_flagged, "HARD_BLOCK", "APPROVE")
    iso_only_decs = np.where(iso_flagged, "HARD_BLOCK", "APPROVE")

    return {
        "slice": name,
        "rows": int(len(y)),
        "fraud_count": n_fraud,
        "legit_count": n_legit,
        "latency_ms_total": round(xgb_ms + iso_ms, 3),
        "latency_ms_per_1k": round((xgb_ms + iso_ms) / max(len(y) / 1000.0, 1e-6), 3),
        "xgb_only": {
            **xgb_metrics,
            "recall_ci95": xgb_ci,
            "cost_100pct_eff": _compute_cost_with_realism(y, xgb_only_decs, cost_cfg),
        },
        "iso_only": {
            **iso_metrics,
            "variant": iso_info["variant"],
            "cost_100pct_eff": _compute_cost_with_realism(y, iso_only_decs, cost_cfg),
        },
        "hybrid_existing": {
            "strict_block_recall": round(float((fraud_mask & hard_blocked).sum() / max(n_fraud, 1)), 5),
            "intervened_recall": round(float((fraud_mask & intervened).sum() / max(n_fraud, 1)), 5),
            "intervened_recall_ci95": hyb_ci,
            "hard_block_precision": round(float((fraud_mask & hard_blocked).sum() / max(int(hard_blocked.sum()), 1)), 5),
            "intervened_precision": round(float((fraud_mask & intervened).sum() / max(int(intervened.sum()), 1)), 5),
            "false_block_rate": round(float((legit_mask & hard_blocked).sum() / max(n_legit, 1)), 5),
            "total_intervention_rate": round(float((legit_mask & intervened).sum() / max(n_legit, 1)), 5),
            "step_up_volume": action_table["STEP_UP_AUTH"]["total"],
            "manual_review_volume": action_table["MANUAL_REVIEW"]["total"],
            "hard_block_volume": action_table["HARD_BLOCK"]["total"],
            "additional_fraud_caught_by_iso": additional_by_iso,
            "fraud_missed_by_both": missed_by_both,
            "action_breakdown": action_table,
            "quadrant_counts": {q: int((quads == q).sum()) for q in ["HIGH_XGB_HIGH_ISO", "HIGH_XGB_LOW_ISO", "LOW_XGB_HIGH_ISO", "LOW_XGB_LOW_ISO"]},
            "cost_optimistic_100pct_eff": _compute_cost_with_realism(y, decs, cost_cfg, 1.0, 1.0),
            "cost_realistic_75pct_stepup_90pct_rev": _compute_cost_with_realism(y, decs, cost_cfg, 0.75, 0.90),
        },
    }


def _evaluate_challenge_dataset(
    challenge_df: pd.DataFrame,
    transformer: FeatureTransformer,
    models: dict[str, Any],
    thr_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate false-block & intervention friction across the 10 legit anomaly scenarios + control."""
    X_chg = transformer.transform_dataframe(challenge_df)
    xgb_probs = models["xgb_cal"].predict_proba(X_chg)[:, 1]
    iso_info = models["chosen_iso"]
    iso_scores = normalize_anomaly_scores(
        -iso_info["pipe"].decision_function(X_chg),
        iso_info["score_low"],
        iso_info["score_high"],
    )
    xgb_thr = float(models["xgb_threshold"])
    iso_thr = float(iso_info["threshold"])
    mr_ratio = float(thr_cfg["fusion"]["xgb_manual_review_ratio"])
    dmap = thr_cfg["decisions"]

    fused = fuse_batch(xgb_probs, iso_scores, xgb_thr, iso_thr, mr_ratio, dmap)
    decs = fused["decisions"]

    scenario_stats: dict[str, Any] = {}
    for scen in CHALLENGE_SCENARIOS:
        mask = (challenge_df["scenario"] == scen).to_numpy()
        n_s = int(mask.sum())
        if n_s == 0:
            continue
        s_decs = decs[mask]
        s_xgb_flag = fused["xgb_flagged"][mask]
        s_iso_flag = fused["iso_flagged"][mask]
        counts = {act: int((s_decs == act).sum()) for act in ["APPROVE", "STEP_UP_AUTH", "MANUAL_REVIEW", "HARD_BLOCK"]}
        intervened_n = n_s - counts["APPROVE"]
        scenario_stats[scen] = {
            "count": n_s,
            "xgb_only_block_rate": round(float(s_xgb_flag.mean()), 5),
            "iso_only_flag_rate": round(float(s_iso_flag.mean()), 5),
            "hybrid_decisions": counts,
            "hybrid_false_block_rate": round(counts["HARD_BLOCK"] / n_s, 5),
            "hybrid_total_intervention_rate": round(intervened_n / n_s, 5),
            "mean_iso_score": round(float(iso_scores[mask].mean()), 5),
            "mean_xgb_prob": round(float(xgb_probs[mask].mean()), 5),
        }
    return scenario_stats


def _generate_phase7c_plots(
    loao_summary: dict[str, Any],
    challenge_summary: dict[str, Any],
    rep_scores: dict[str, np.ndarray],
    out_dir: Path,
) -> dict[str, str]:
    paths: dict[str, str] = {}

    # 1. Unseen Fraud Recall by Archetype (XGBoost vs Isolation Forest vs Hybrid)
    archs = list(FRAUD_ARCHETYPES)
    xgb_rec = [loao_summary[a]["xgb_unseen_recall_mean"] for a in archs]
    iso_rec = [loao_summary[a]["iso_unseen_recall_mean"] for a in archs]
    hyb_rec = [loao_summary[a]["hybrid_unseen_recall_mean"] for a in archs]

    x = np.arange(len(archs))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar(x - w, xgb_rec, width=w, label="XGBoost Only", color="#2563eb")
    ax.bar(x, iso_rec, width=w, label="Isolation Forest Only", color="#f59e0b")
    ax.bar(x + w, hyb_rec, width=w, label="Existing Hybrid (Intervened)", color="#16a34a")
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("_", "\n") for a in archs], fontsize=9)
    ax.set_ylabel("Unseen Fraud Recall (Mean across 3 seeds)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Leave-One-Archetype-Out: Unseen Fraud Recall Comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    p1 = out_dir / "loao_unseen_recall.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths["loao_unseen_recall"] = str(p1)

    # 2. Legitimate Anomaly Intervention & False-Block Rates by Scenario
    scens = [s for s in CHALLENGE_SCENARIOS if s in challenge_summary]
    xgb_blk = [challenge_summary[s]["xgb_false_block_rate_mean"] for s in scens]
    hyb_int = [challenge_summary[s]["hybrid_intervention_rate_mean"] for s in scens]
    y_pos = np.arange(len(scens))
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    ax.barh(y_pos - 0.18, hyb_int, height=0.36, label="Hybrid Total Intervention Rate (Step-Up + Review + Block)", color="#f97316")
    ax.barh(y_pos + 0.18, xgb_blk, height=0.36, label="XGBoost / Hybrid Hard-Block Rate", color="#dc2626")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([s.replace("_", " ") for s in scens], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Rate (Mean across 3 seeds)")
    ax.set_title("Legitimate Anomaly Stress Test: Customer Friction vs. Hard Blocks")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    p2 = out_dir / "legit_anomaly_interventions.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    paths["legit_anomaly_interventions"] = str(p2)

    # 3. Anomaly Score Distributions (Legit Control vs Known Fraud vs Unseen Fraud vs Legit Challenge)
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    for label, key, color in [
        ("Holdout Legitimate", "legit_holdout", "#3b82f6"),
        ("Legit Anomaly Challenge", "legit_challenge", "#f59e0b"),
        ("Known Fraud (4 archetypes)", "known_fraud", "#10b981"),
        ("Unseen Held-Out Fraud", "unseen_fraud", "#dc2626"),
    ]:
        arr = rep_scores.get(key)
        if arr is not None and len(arr) > 0:
            ax.hist(arr, bins=35, density=True, histtype="step", linewidth=2.0, label=label, color=color)
    ax.set_xlabel("Normalized Layer 2 Anomaly Score [0, 1]")
    ax.set_ylabel("Density")
    ax.set_title("Layer 2 Anomaly Score Distributions (Example Seed 101: account_takeover held out)")
    ax.grid(alpha=0.25)
    ax.legend()
    p3 = out_dir / "anomaly_score_distributions_v2.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    paths["anomaly_score_distributions_v2"] = str(p3)

    return paths


def run_phase7c_experiments() -> dict[str, Any]:
    root = get_project_root()
    model_cfg = load_model_config()
    thr_cfg = load_thresholds_config()
    transformer = FeatureTransformer()

    data_v2_dir = root / "data" / "synthetic_v2"
    art_7c_dir = root / "artifacts" / "experiments" / "phase7c"
    rep_7c_dir = root / "reports" / "phase7c"
    data_v2_dir.mkdir(parents=True, exist_ok=True)
    art_7c_dir.mkdir(parents=True, exist_ok=True)
    rep_7c_dir.mkdir(parents=True, exist_ok=True)

    dataset_stats: dict[str, Any] = {}
    full_model_eval: dict[str, Any] = {}
    loao_runs: list[dict[str, Any]] = []
    challenge_runs: list[dict[str, Any]] = []
    rep_scores_for_plot: dict[str, np.ndarray] = {}

    for seed in SEEDS:
        print(f"\n=== Seed {seed}: Generating causal v2 dataset & fresh holdout ===")
        # Months 0-5 (Train 0-3, Cal 4, Thr 5) + independent seed offset for Months 6-7 final holdout
        # Wait: generating continuous 8 months with persistent accounts AND independent seed noise gives realistic continuity
        df = generate_causal_v2_dataset(
            n_months=8,
            base_events_per_month=9000,
            n_accounts=2400,
            fraud_incidents_per_month=125,
            seed=seed,
        )
        seed_dir = data_v2_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(seed_dir / "transactions_v2.parquet", index=False)

        train_df = df[df["month"].isin([0, 1, 2, 3])].reset_index(drop=True)
        cal_df = df[df["month"] == 4].reset_index(drop=True)
        thr_df = df[df["month"] == 5].reset_index(drop=True)
        test_df = df[df["month"].isin([6, 7])].reset_index(drop=True)

        dataset_stats[str(seed)] = {
            "total_rows": len(df),
            "unique_accounts": int(df["account_id"].nunique()),
            "total_fraud": int((df["is_fraud"] == 1).sum()),
            "fraud_rate": round(float(df["is_fraud"].mean()), 5),
            "archetype_counts": {k: int((df["fraud_archetype"] == k).sum()) for k in ("legit", *FRAUD_ARCHETYPES)},
            "splits": {
                "train_m0_3": {"rows": len(train_df), "fraud": int((train_df["is_fraud"] == 1).sum())},
                "cal_m4": {"rows": len(cal_df), "fraud": int((cal_df["is_fraud"] == 1).sum())},
                "thr_m5": {"rows": len(thr_df), "fraud": int((thr_df["is_fraud"] == 1).sum())},
                "test_m6_7": {"rows": len(test_df), "fraud": int((test_df["is_fraud"] == 1).sum())},
            },
        }

        X_train_all = transformer.transform_dataframe(train_df)
        y_train_all = train_df["is_fraud"].to_numpy(dtype=int)
        X_cal_all = transformer.transform_dataframe(cal_df)
        y_cal_all = cal_df["is_fraud"].to_numpy(dtype=int)
        X_thr_all = transformer.transform_dataframe(thr_df)
        y_thr_all = thr_df["is_fraud"].to_numpy(dtype=int)
        X_test_all = transformer.transform_dataframe(test_df)

        # A. Full-archetype baseline run (for ordinary evaluation + Legitimate Anomaly Challenge)
        full_models = _train_and_score_models(
            X_train_all, y_train_all, X_cal_all, y_cal_all, X_thr_all, y_thr_all, model_cfg, seed
        )
        full_eval = _evaluate_slice(f"full_seed_{seed}", test_df, X_test_all, full_models, thr_cfg, seed)
        full_model_eval[str(seed)] = {
            "chosen_iso_variant": full_models["chosen_iso"]["variant"],
            "iso_no_pca_val_prauc": round(full_models["iso_no_pca"]["val_pr_auc"], 5),
            "iso_with_pca_val_prauc": round(full_models["iso_with_pca"]["val_pr_auc"], 5),
            **full_eval,
        }

        if seed == 101:
            joblib.dump(full_models["xgb_raw"], art_7c_dir / "xgb_raw_v2_seed101.joblib")
            joblib.dump(full_models["xgb_cal"], art_7c_dir / "xgb_cal_v2_seed101.joblib")
            joblib.dump(full_models["chosen_iso"]["pipe"], art_7c_dir / "anomaly_v2_seed101.joblib")

        # Legitimate Anomaly Challenge Evaluation
        chg_df = generate_legitimate_challenge_dataset(events_per_scenario=350, control_events=1500, seed=seed)
        if seed == 101:
            chg_df.to_parquet(seed_dir / "legit_challenge.parquet", index=False)
        chg_stats = _evaluate_challenge_dataset(chg_df, transformer, full_models, thr_cfg)
        challenge_runs.append({"seed": seed, "scenarios": chg_stats})

        # B. Leave-One-Fraud-Archetype-Out (LOAO) across all 5 archetypes
        for arch in FRAUD_ARCHETYPES:
            m_tr = (train_df["fraud_archetype"] != arch).to_numpy()
            m_ca = (cal_df["fraud_archetype"] != arch).to_numpy()
            m_th = (thr_df["fraud_archetype"] != arch).to_numpy()

            # Sanity verify zero excluded archetype in train/cal/thr
            assert arch not in set(train_df.loc[m_tr, "fraud_archetype"])
            assert arch not in set(cal_df.loc[m_ca, "fraud_archetype"])
            assert arch not in set(thr_df.loc[m_th, "fraud_archetype"])

            loao_models = _train_and_score_models(
                X_train_all[m_tr],
                y_train_all[m_tr],
                X_cal_all[m_ca],
                y_cal_all[m_ca],
                X_thr_all[m_th],
                y_thr_all[m_th],
                model_cfg,
                seed,
            )

            # Unseen slice = excluded archetype + legit holdout
            unseen_mask = ((test_df["fraud_archetype"] == arch) | (test_df["is_fraud"] == 0)).to_numpy()
            known_mask = ((test_df["fraud_archetype"] != arch) | (test_df["is_fraud"] == 0)).to_numpy()

            unseen_eval = _evaluate_slice(
                f"unseen_{arch}",
                test_df.loc[unseen_mask].reset_index(drop=True),
                X_test_all[unseen_mask],
                loao_models,
                thr_cfg,
                seed,
            )
            known_eval = _evaluate_slice(
                f"known_excl_{arch}",
                test_df.loc[known_mask].reset_index(drop=True),
                X_test_all[known_mask],
                loao_models,
                thr_cfg,
                seed,
            )

            loao_runs.append(
                {
                    "seed": seed,
                    "excluded_archetype": arch,
                    "chosen_iso_variant": loao_models["chosen_iso"]["variant"],
                    "unseen_eval": unseen_eval,
                    "known_eval": known_eval,
                }
            )

            if seed == 101 and arch == "account_takeover":
                iso_i = loao_models["chosen_iso"]
                test_iso = normalize_anomaly_scores(
                    -iso_i["pipe"].decision_function(X_test_all),
                    iso_i["score_low"],
                    iso_i["score_high"],
                )
                rep_scores_for_plot["legit_holdout"] = test_iso[(test_df["is_fraud"] == 0).to_numpy()]
                rep_scores_for_plot["unseen_fraud"] = test_iso[(test_df["fraud_archetype"] == arch).to_numpy()]
                rep_scores_for_plot["known_fraud"] = test_iso[((test_df["is_fraud"] == 1) & (test_df["fraud_archetype"] != arch)).to_numpy()]
                X_chg_101 = transformer.transform_dataframe(chg_df[chg_df["scenario"] != "ordinary_control"])
                rep_scores_for_plot["legit_challenge"] = normalize_anomaly_scores(
                    -iso_i["pipe"].decision_function(X_chg_101),
                    iso_i["score_low"],
                    iso_i["score_high"],
                )

    # Aggregate LOAO across seeds per archetype
    loao_summary: dict[str, Any] = {}
    for arch in FRAUD_ARCHETYPES:
        sub = [r for r in loao_runs if r["excluded_archetype"] == arch]
        xgb_recs = [r["unseen_eval"]["xgb_only"]["recall"] for r in sub]
        iso_recs = [r["unseen_eval"]["iso_only"]["recall"] for r in sub]
        hyb_recs = [r["unseen_eval"]["hybrid_existing"]["intervened_recall"] for r in sub]
        add_cnts = [r["unseen_eval"]["hybrid_existing"]["additional_fraud_caught_by_iso"] for r in sub]
        missed_both = [r["unseen_eval"]["hybrid_existing"]["fraud_missed_by_both"] for r in sub]
        fprs = [r["unseen_eval"]["hybrid_existing"]["false_block_rate"] for r in sub]
        int_rates = [r["unseen_eval"]["hybrid_existing"]["total_intervention_rate"] for r in sub]
        xgb_costs = [r["unseen_eval"]["xgb_only"]["cost_100pct_eff"] for r in sub]
        hyb_costs_opt = [r["unseen_eval"]["hybrid_existing"]["cost_optimistic_100pct_eff"] for r in sub]
        hyb_costs_real = [r["unseen_eval"]["hybrid_existing"]["cost_realistic_75pct_stepup_90pct_rev"] for r in sub]

        loao_summary[arch] = {
            "xgb_unseen_recall_mean": round(float(np.mean(xgb_recs)), 4),
            "xgb_unseen_recall_std": round(float(np.std(xgb_recs)), 4),
            "iso_unseen_recall_mean": round(float(np.mean(iso_recs)), 4),
            "iso_unseen_recall_std": round(float(np.std(iso_recs)), 4),
            "hybrid_unseen_recall_mean": round(float(np.mean(hyb_recs)), 4),
            "hybrid_unseen_recall_std": round(float(np.std(hyb_recs)), 4),
            "additional_unseen_fraud_mean": round(float(np.mean(add_cnts)), 2),
            "missed_by_both_mean": round(float(np.mean(missed_both)), 2),
            "false_block_rate_mean": round(float(np.mean(fprs)), 5),
            "total_intervention_rate_mean": round(float(np.mean(int_rates)), 5),
            "xgb_cost_mean": round(float(np.mean(xgb_costs)), 1),
            "hybrid_cost_optimistic_mean": round(float(np.mean(hyb_costs_opt)), 1),
            "hybrid_cost_realistic_mean": round(float(np.mean(hyb_costs_real)), 1),
        }

    # Aggregate Legitimate Challenge across seeds
    challenge_summary: dict[str, Any] = {}
    for scen in CHALLENGE_SCENARIOS:
        sub = [r["scenarios"][scen] for r in challenge_runs if scen in r["scenarios"]]
        if not sub:
            continue
        challenge_summary[scen] = {
            "count_per_seed": sub[0]["count"],
            "xgb_false_block_rate_mean": round(float(np.mean([s["xgb_only_block_rate"] for s in sub])), 5),
            "iso_flag_rate_mean": round(float(np.mean([s["iso_only_flag_rate"] for s in sub])), 5),
            "hybrid_false_block_rate_mean": round(float(np.mean([s["hybrid_false_block_rate"] for s in sub])), 5),
            "hybrid_intervention_rate_mean": round(float(np.mean([s["hybrid_total_intervention_rate"] for s in sub])), 5),
            "hybrid_intervention_rate_std": round(float(np.std([s["hybrid_total_intervention_rate"] for s in sub])), 5),
            "mean_iso_score": round(float(np.mean([s["mean_iso_score"] for s in sub])), 4),
            "mean_xgb_prob": round(float(np.mean([s["mean_xgb_prob"] for s in sub])), 4),
            "seed101_decisions": sub[0]["hybrid_decisions"],
        }

    plot_paths = _generate_phase7c_plots(loao_summary, challenge_summary, rep_scores_for_plot, rep_7c_dir)

    final_out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seeds": SEEDS,
        "dataset_stats": dataset_stats,
        "full_v2_baseline_eval": full_model_eval,
        "loao_summary": loao_summary,
        "loao_runs": loao_runs,
        "challenge_summary": challenge_summary,
        "challenge_runs": challenge_runs,
        "plot_paths": plot_paths,
    }
    with (rep_7c_dir / "phase7c_results.json").open("w", encoding="utf-8") as fh:
        json.dump(final_out, fh, indent=2)

    return final_out


if __name__ == "__main__":
    res = run_phase7c_experiments()
    print("\n=== Phase 7C Full v2 Baseline (All 5 Archetypes Included) ===")
    for s, v in res["full_v2_baseline_eval"].items():
        print(
            f"  Seed {s} ({v['chosen_iso_variant']}): XGB PR-AUC={v['xgb_only']['pr_auc']:.4f} | "
            f"XGB Rec={v['xgb_only']['recall']:.4f} | Hybrid IntervRec={v['hybrid_existing']['intervened_recall']:.4f} | "
            f"FBR={v['hybrid_existing']['false_block_rate']:.4f} | "
            f"XGB Cost={v['xgb_only']['cost_100pct_eff']:.1f} vs Hyb(100%)={v['hybrid_existing']['cost_optimistic_100pct_eff']:.1f} "
            f"vs Hyb(75%/90%)={v['hybrid_existing']['cost_realistic_75pct_stepup_90pct_rev']:.1f}"
        )

    print("\n=== Phase 7C LOAO Summary (Mean across 3 seeds) ===")
    for arch, s in res["loao_summary"].items():
        print(
            f"  {arch:28s}: XGB={s['xgb_unseen_recall_mean']:.3f}±{s['xgb_unseen_recall_std']:.3f} | "
            f"ISO={s['iso_unseen_recall_mean']:.3f} | HYB={s['hybrid_unseen_recall_mean']:.3f} | "
            f"+ISO_caught={s['additional_unseen_fraud_mean']:.1f} | MissedBoth={s['missed_by_both_mean']:.1f} | "
            f"Cost XGB={s['xgb_cost_mean']:.0f} vs Hyb(100%)={s['hybrid_cost_optimistic_mean']:.0f} vs Hyb(real)={s['hybrid_cost_realistic_mean']:.0f}"
        )

    print("\n=== Phase 7C Legitimate Anomaly Challenge (Mean across 3 seeds) ===")
    for scen, s in res["challenge_summary"].items():
        print(
            f"  {scen:36s}: XGB_blk={s['xgb_false_block_rate_mean']:.3f} | "
            f"Hyb_blk={s['hybrid_false_block_rate_mean']:.3f} | "
            f"Hyb_interv={s['hybrid_intervention_rate_mean']:.3f} (ISO_flag={s['iso_flag_rate_mean']:.3f})"
        )
