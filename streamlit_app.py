"""Standalone Streamlit Community Cloud portfolio demo for Dual-Layer Scam & Drift Guard."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
CLOUD_BUNDLE_DIR = ROOT / "cloud_artifacts" / "v1.0.0"

PRESETS: dict[str, dict[str, Any]] = {
    "Normal UPI grocery": {
        "transaction_id": "DEMO_NORM_001",
        "account_id": "ACCT_DEMO_101",
        "amount": 420.0,
        "avg_amount_30d": 450.0,
        "channel": "UPI",
        "merchant_category": "groceries",
        "device_id": "DEV_ANDROID_882",
        "ip_country": "IN",
        "location": "Bengaluru",
        "tx_count_10m": 1,
        "tx_count_24h": 2,
        "seconds_since_last_tx": 14400.0,
        "account_age_days": 540.0,
        "is_new_device": 0,
        "is_geo_jump": 0,
    },
    "Suspicious cross-border burst": {
        "transaction_id": "DEMO_SCAM_001",
        "account_id": "ACCT_DEMO_909",
        "amount": 98500.0,
        "avg_amount_30d": 350.0,
        "channel": "CARD_ECOM",
        "merchant_category": "transfers",
        "device_id": "DEV_UNKNOWN_999",
        "ip_country": "NG",
        "location": "Lagos",
        "tx_count_10m": 14,
        "tx_count_24h": 42,
        "seconds_since_last_tx": 8.0,
        "account_age_days": 1.0,
        "is_new_device": 1,
        "is_geo_jump": 1,
    },
    "Novel behavioral anomaly": {
        "transaction_id": "DEMO_ANOM_001",
        "account_id": "ACCT_DEMO_305",
        "amount": 65000.0,
        "avg_amount_30d": 1800.0,
        "channel": "NETBANKING",
        "merchant_category": "jewelry",
        "device_id": "DEV_IOS_441",
        "ip_country": "IN",
        "location": "Mumbai",
        "tx_count_10m": 1,
        "tx_count_24h": 3,
        "seconds_since_last_tx": 18000.0,
        "account_age_days": 220.0,
        "is_new_device": 0,
        "is_geo_jump": 1,
    },
}

DECISION_LABELS: dict[str, tuple[str, str]] = {
    "APPROVE": ("APPROVE — Cleared", ":green-badge[:material/check_circle: APPROVE]"),
    "STEP_UP_AUTH": ("STEP_UP_AUTH — Challenge", ":orange-badge[:material/verified_user: STEP_UP_AUTH]"),
    "MANUAL_REVIEW": ("MANUAL_REVIEW — Analyst Queue", ":orange-badge[:material/manage_search: MANUAL_REVIEW]"),
    "HARD_BLOCK": ("HARD_BLOCK — Blocked", ":red-badge[:material/gpp_bad: HARD_BLOCK]"),
}

CROSS_DATASET_SUMMARY: list[dict[str, Any]] = [
    {
        "Dataset Cohort": "Synthetic UPI v1 Holdout (N=12,500, 150 fraud)",
        "Model / Policy": "Hybrid Champion v1.0.0 (Policy C)",
        "Strict Block Recall": "0.9267",
        "Intervened Recall": "0.9400",
        "False Block Rate": "0.0011",
        "Simulated Cost": "7,335.0",
        "Notes": "Primary frozen champion deployed in this interactive demo",
    },
    {
        "Dataset Cohort": "PaySim Config P2 (N=347,903)",
        "Model / Policy": "Hybrid 4-Quadrant (Policy C)",
        "Strict Block Recall": "0.4243",
        "Intervened Recall": "0.5263",
        "False Block Rate": "0.0014",
        "Simulated Cost": "851,565.0",
        "Notes": "External public mobile-money benchmark; calibrated XGB PR-AUC 0.6117",
    },
    {
        "Dataset Cohort": "Feedzai BAF Base (N=205,011)",
        "Model / Policy": "Calibrated XGBoost (Preferred on BAF)",
        "Strict Block Recall": "0.2453",
        "Intervened Recall": "0.2453",
        "False Block Rate": "0.0096",
        "Simulated Cost": "1,319,880.0",
        "Notes": "Static tabular account-opening data; Isolation Forest near random (PR-AUC 0.0155)",
    },
    {
        "Dataset Cohort": "Causal v2 Fresh [404, 505, 606] (Mean)",
        "Model / Policy": "D_conservative_additive (v2 Candidate)",
        "Strict Block Recall": "0.7094",
        "Intervened Recall": "0.7545",
        "False Block Rate": "0.0033",
        "Simulated Cost": "65,914.6",
        "Notes": "Unseen account_takeover recall 0.9533 vs 0.3067 for XGB-only",
    },
]


@st.cache_resource(max_entries=1, show_spinner="Loading frozen champion v1.0.0 models and TreeSHAP explainer...")
def load_cloud_engine() -> Any:
    """Load the frozen v1.0.0 bundle once per app process with SHA-256 checksum verification."""
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "scam_guard_mpl"))
    src_str = str(SRC_DIR)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)

    from scam_guard.inference.engine import DualLayerInferenceEngine
    from scam_guard.inference.loader import load_model_bundle

    bundle = load_model_bundle(artifacts_dir=CLOUD_BUNDLE_DIR)
    return DualLayerInferenceEngine(bundle)


@st.cache_data(max_entries=1)
def load_evaluation_report() -> dict[str, Any]:
    """Load the offline holdout evaluation report bundled with champion v1.0.0."""
    report_path = CLOUD_BUNDLE_DIR / "evaluation_report.json"
    if not report_path.exists():
        return {}
    return json.loads(report_path.read_text(encoding="utf-8"))


def _apply_preset(preset_name: str) -> None:
    preset = PRESETS[preset_name]
    for field, val in preset.items():
        st.session_state[f"inp_{field}"] = val
    st.session_state["inp_timestamp_iso"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _init_session_state() -> None:
    if "inp_transaction_id" not in st.session_state:
        _apply_preset("Normal UPI grocery")
        st.session_state["selected_preset"] = "Normal UPI grocery"
        st.session_state["last_result"] = None
        st.session_state["last_error"] = None


def _build_payload_from_state() -> dict[str, Any]:
    return {
        "transaction_id": str(st.session_state["inp_transaction_id"]),
        "account_id": str(st.session_state["inp_account_id"]),
        "timestamp": str(st.session_state["inp_timestamp_iso"]),
        "amount": float(st.session_state["inp_amount"]),
        "channel": str(st.session_state["inp_channel"]),
        "merchant_category": str(st.session_state["inp_merchant_category"]),
        "device_id": str(st.session_state["inp_device_id"]),
        "ip_country": str(st.session_state["inp_ip_country"]),
        "avg_amount_30d": float(st.session_state["inp_avg_amount_30d"]),
        "tx_count_10m": int(st.session_state["inp_tx_count_10m"]),
        "tx_count_24h": int(st.session_state["inp_tx_count_24h"]),
        "seconds_since_last_tx": float(st.session_state["inp_seconds_since_last_tx"]),
        "account_age_days": float(st.session_state["inp_account_age_days"]),
        "is_new_device": int(st.session_state["inp_is_new_device"]),
        "is_geo_jump": int(st.session_state["inp_is_geo_jump"]),
        "location": str(st.session_state["inp_location"]),
        "traffic_mode": "live",
    }


def _score_current_state(engine: Any) -> None:
    try:
        payload = _build_payload_from_state()
        result = engine.score_transaction(payload, explain=True)
        st.session_state["last_result"] = result
        st.session_state["last_error"] = None
    except ValueError as exc:
        st.session_state["last_error"] = str(exc)


st.set_page_config(
    page_title="Dual-Layer Scam & Drift Guard — Interactive Demo",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

_init_session_state()

try:
    engine = load_cloud_engine()
except Exception as exc:
    st.error(
        f"Could not initialize the frozen model bundle in `{CLOUD_BUNDLE_DIR}`: {exc}",
        title="Model Initialization Error",
    )
    st.stop()

eval_report = load_evaluation_report()
policy_state = engine.get_policy_state()

if st.session_state["last_result"] is None and st.session_state["last_error"] is None:
    _score_current_state(engine)

with st.sidebar:
    st.title("Scam & Drift Guard")
    st.caption("Standalone Cloud Portfolio Demonstration")
    st.success(
        f"Champion `{engine.bundle.model_version}` loaded (SHA-256 verified)",
        icon=":material/verified:",
    )
    st.markdown(
        f"**Active Policy:** `{policy_state['policy_version']}`  \n"
        f"**Layer 1 Threshold (XGBoost):** `{policy_state['xgb_threshold']:.4f}`  \n"
        f"**Layer 2 Threshold (IsoForest):** `{policy_state['iso_threshold']:.4f}`  \n"
        "**Mode:** In-process inference only (no admin mutations)"
    )
    st.divider()
    st.markdown(
        "**Inference Stack**\n"
        "- **Validation:** Strict Pydantic v2 schema + unseen-category preservation\n"
        "- **Features:** Stateless 27-feature vector\n"
        "- **Layer 1:** Calibrated XGBoost + TreeSHAP\n"
        "- **Layer 2:** Legit-only PCA(21) + Isolation Forest\n"
        "- **Fusion:** 4-Quadrant Policy C"
    )
    st.divider()
    st.caption(
        "Full-stack components (FastAPI, PostgreSQL/SQLite WAL, MLflow, drift worker, "
        "and lifecycle APIs) are omitted in this free Streamlit Community Cloud demo and "
        "available in the repository's Docker Compose stack."
    )

st.title("Dual-Layer Scam & Drift Guard")
st.caption(
    "Interactive ML engineering demonstration combining calibrated supervised fraud classification "
    "(XGBoost), unsupervised anomaly detection (Isolation Forest), 4-quadrant decision fusion, "
    "and local TreeSHAP explanations."
)

st.info(
    "This hosted app is a lightweight, read-only inference demonstration of the frozen "
    "`v1.0.0` champion pipeline running in-process without external servers or databases. "
    "Transactions scored here are evaluated transiently in memory and are not persisted.",
    title="Lightweight Cloud Portfolio Demo",
    icon=":material/info:",
)

tab_score, tab_benchmarks, tab_arch = st.tabs(
    [
        ":material/bolt: Live Transaction Scorer",
        ":material/analytics: Verified Benchmarks",
        ":material/hub: Architecture & Scope",
    ]
)

with tab_score:
    st.subheader("Interactive Transaction Scoring & TreeSHAP Explanation")

    chosen_preset = st.segmented_control(
        "Load a sample transaction scenario",
        options=list(PRESETS.keys()),
        selection_mode="single",
        key="preset_control",
        default="Normal UPI grocery",
    )
    if chosen_preset and chosen_preset != st.session_state.get("selected_preset"):
        st.session_state["selected_preset"] = chosen_preset
        _apply_preset(chosen_preset)
        _score_current_state(engine)
        st.rerun()

    col_form, col_output = st.columns([1.05, 1.15], gap="large")

    with col_form:
        with st.form("tx_scoring_form", border=True):
            st.markdown("**Transaction & Behavioral Inputs**")
            r1c1, r1c2 = st.columns(2)
            r1c1.text_input("Transaction ID", key="inp_transaction_id")
            r1c2.text_input("Account ID", key="inp_account_id")

            r2c1, r2c2 = st.columns(2)
            r2c1.number_input("Amount (INR)", min_value=0.0, max_value=10_000_000.0, step=100.0, key="inp_amount")
            r2c2.number_input("30-Day Avg Amount (INR)", min_value=0.0, max_value=10_000_000.0, step=100.0, key="inp_avg_amount_30d")

            r3c1, r3c2 = st.columns(2)
            r3c1.text_input(
                "Channel",
                key="inp_channel",
                help="Known training channels: UPI, CARD_ECOM, CARD_POS, NETBANKING, WALLET. Unseen channels are preserved safely.",
            )
            r3c2.text_input(
                "Merchant Category",
                key="inp_merchant_category",
                help="Known categories: groceries, electronics, travel, utilities, jewelry, gaming, transfers, dining.",
            )

            r4c1, r4c2, r4c3 = st.columns(3)
            r4c1.text_input("Device ID", key="inp_device_id")
            r4c2.text_input("IP Country (ISO-2)", key="inp_ip_country")
            r4c3.text_input("Location", key="inp_location")

            r5c1, r5c2 = st.columns(2)
            r5c1.number_input("Tx Count (Last 10m)", min_value=0, max_value=10_000, step=1, key="inp_tx_count_10m")
            r5c2.number_input("Tx Count (Last 24h)", min_value=0, max_value=100_000, step=1, key="inp_tx_count_24h")

            r6c1, r6c2 = st.columns(2)
            r6c1.number_input(
                "Seconds Since Last Tx",
                min_value=0.0,
                max_value=100_000_000.0,
                step=60.0,
                key="inp_seconds_since_last_tx",
            )
            r6c2.number_input(
                "Account Age (Days)",
                min_value=0.0,
                max_value=50_000.0,
                step=10.0,
                key="inp_account_age_days",
            )

            r7c1, r7c2 = st.columns(2)
            r7c1.selectbox(
                "New Device Flag",
                options=[0, 1],
                format_func=lambda v: "1 (New device)" if v == 1 else "0 (Known device)",
                key="inp_is_new_device",
            )
            r7c2.selectbox(
                "Geo Jump Flag",
                options=[0, 1],
                format_func=lambda v: "1 (Geo jump)" if v == 1 else "0 (Normal location)",
                key="inp_is_geo_jump",
            )

            st.text_input("Timestamp (ISO-8601 UTC)", key="inp_timestamp_iso")
            submitted = st.form_submit_button(
                "Score Transaction",
                type="primary",
                icon=":material/play_arrow:",
                width="stretch",
            )
            if submitted:
                _score_current_state(engine)

    with col_output:
        if st.session_state["last_error"]:
            st.error(
                st.session_state["last_error"],
                title="Input Validation Rejected",
                icon=":material/error:",
            )
        elif st.session_state["last_result"]:
            res = st.session_state["last_result"]
            scores = res["scores"]
            dec = res["decision"]
            dec_text, dec_badge = DECISION_LABELS.get(dec, (dec, dec))

            with st.container(border=True):
                st.markdown(f"**Decision Outcome:** {dec_badge}")
                st.caption(
                    f"Transaction `{res['transaction_id']}` | Model `{res['model_version']}` | "
                    f"Policy `{res['policy_version']}` | Latency `{res['latency_ms']:.2f} ms`"
                )

                m1, m2 = st.columns(2)
                m1.metric(
                    "Final Decision",
                    dec,
                    dec_text,
                    border=True,
                )
                m2.metric(
                    "Risk Quadrant",
                    res["quadrant"],
                    "Disagreement" if scores["layer_disagreement"] else "Aligned layers",
                    border=True,
                )

                m3, m4 = st.columns(2)
                m3.metric(
                    "Layer 1: XGBoost Fraud Prob",
                    f"{scores['xgb_probability']:.4f}",
                    f"Thr {scores['xgb_threshold']:.4f} ({scores['xgb_risk_category']})",
                    border=True,
                )
                m4.metric(
                    "Layer 2: Isolation Forest Score",
                    f"{scores['iso_anomaly_score']:.4f}",
                    f"Thr {scores['iso_threshold']:.4f} ({'Flagged' if scores['iso_flagged'] else 'Normal'})",
                    border=True,
                )

                st.info(res["reason_summary"], title="Policy C Rationale")

            drivers = res.get("top_risk_drivers", [])
            if drivers:
                drv_df = pd.DataFrame(drivers)
                chart_df = drv_df.assign(
                    label=[f"{r['feature']} ({r['feature_value']})" for _, r in drv_df.iterrows()]
                ).iloc[::-1]

                st.markdown("**Top-3 Local Risk Drivers (TreeSHAP Log-Odds Contribution)**")
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": "35%", "right": "10%", "top": "12%", "bottom": "16%"},
                        "xAxis": {"type": "value", "name": "SHAP impact"},
                        "yAxis": {"type": "category", "data": chart_df["label"].tolist()},
                        "series": [
                            {
                                "type": "bar",
                                "data": [
                                    {
                                        "value": round(float(row["shap_impact"]), 5),
                                        "itemStyle": {
                                            "color": "#dc2626"
                                            if row["direction"] == "INCREASES_RISK"
                                            else "#2563eb"
                                        },
                                    }
                                    for _, row in chart_df.iterrows()
                                ],
                            }
                        ],
                    },
                    height=220,
                    alt="Horizontal bar chart of top-3 TreeSHAP feature contributions for the scored transaction",
                )
                st.dataframe(
                    drv_df.rename(
                        columns={
                            "feature": "Feature",
                            "feature_value": "Transformed Value",
                            "shap_impact": "SHAP Impact",
                            "direction": "Risk Direction",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                    alt="Table of top-3 local TreeSHAP feature attributions",
                )

            with st.expander("Context indicators & simulated action costs"):
                c_left, c_right = st.columns(2)
                ctx_rows = [{"Indicator": k, "Value": v} for k, v in res.get("context_indicators", {}).items()]
                cost_rows = [{"Action": k, "Expected Cost (Simulated)": v} for k, v in res.get("action_expected_costs", {}).items()]
                c_left.dataframe(
                    pd.DataFrame(ctx_rows),
                    width="stretch",
                    hide_index=True,
                    alt="Pre-transaction contextual risk indicators",
                )
                c_right.dataframe(
                    pd.DataFrame(cost_rows),
                    width="stretch",
                    hide_index=True,
                    alt="Simulated expected operational costs by action",
                )

with tab_benchmarks:
    st.subheader("Verified Offline Evaluation Metrics")
    st.caption(
        "Cross-dataset warning: Synthetic UPI holdout, PaySim, Feedzai BAF, and Causal v2 cohorts "
        "evaluate on distinct schemas and fraud distributions; do not compare metrics directly across datasets."
    )

    if eval_report:
        sup = eval_report.get("supervised_models", {})
        anom = eval_report.get("anomaly_experiment", {})
        hyb = eval_report.get("hybrid_fusion", {}).get("test", {})

        st.markdown("**1. Primary Synthetic UPI Holdout (Months 6–7, N=12,500, 150 Fraud)**")
        if hyb:
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("Strict Block Recall", f"{hyb['fraud_recall_strict_block']:.2%}", border=True)
            h2.metric("Intervened Recall", f"{hyb['fraud_recall_with_step_up_or_review']:.2%}", border=True)
            h3.metric("False Block Rate", f"{hyb['false_block_rate']:.2%}", border=True)
            h4.metric("Simulated Cost", f"{hyb['estimated_business_cost']:,.1f}", border=True)

        holdout_rows: list[dict[str, Any]] = []
        for key, label in [
            ("logistic_regression", "Baseline: Logistic Regression"),
            ("random_forest", "Baseline: Random Forest"),
            ("xgboost_calibrated", "Layer 1: Calibrated XGBoost (v1.0.0)"),
        ]:
            if key in sup:
                t = sup[key]["test"]
                holdout_rows.append(
                    {
                        "Model": label,
                        "PR-AUC": t["pr_auc"],
                        "ROC-AUC": t["roc_auc"],
                        "Recall@2%FPR": t["recall_at_2pct_fpr"],
                        "Precision": t["precision"],
                        "Recall": t["recall"],
                        "FPR": t["fpr"],
                        "Simulated Cost": sup[key]["test_business_cost"],
                    }
                )
        for key, label in [
            ("without_pca", "Layer 2: Isolation Forest (No PCA)"),
            ("with_pca", "Layer 2: Isolation Forest + PCA(21)"),
        ]:
            if key in anom:
                t = anom[key]["test"]
                holdout_rows.append(
                    {
                        "Model": label,
                        "PR-AUC": t["pr_auc"],
                        "ROC-AUC": t["roc_auc"],
                        "Recall@2%FPR": t["recall_at_2pct_fpr"],
                        "Precision": t["precision"],
                        "Recall": t["recall"],
                        "FPR": t["fpr"],
                        "Simulated Cost": anom[key]["test_business_cost"],
                    }
                )
        st.dataframe(
            pd.DataFrame(holdout_rows),
            width="stretch",
            hide_index=True,
            alt="Holdout Months 6-7 classification and anomaly metrics table",
        )

        g_shap = eval_report.get("global_shap_importance", {})
        if g_shap:
            top_items = sorted(g_shap.items(), key=lambda kv: kv[1], reverse=True)[:12][::-1]
            st.markdown("**2. Global Layer 1 Feature Importance (Top-12 Mean |SHAP|)**")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": "28%", "right": "8%", "top": "8%", "bottom": "14%"},
                    "xAxis": {"type": "value", "name": "Mean |SHAP|"},
                    "yAxis": {"type": "category", "data": [k for k, _ in top_items]},
                    "series": [
                        {
                            "type": "bar",
                            "data": [round(float(v), 5) for _, v in top_items],
                            "itemStyle": {"color": "#0f172a"},
                        }
                    ],
                },
                height=340,
                alt="Horizontal bar chart of top-12 global TreeSHAP feature importances for XGBoost v1.0.0",
            )

    st.markdown("**3. External Public Benchmarks & Causal v2 Policy Comparison**")
    st.dataframe(
        pd.DataFrame(CROSS_DATASET_SUMMARY),
        width="stretch",
        hide_index=True,
        alt="Summary of Synthetic UPI, PaySim, Feedzai BAF, and Causal v2 evaluation metrics",
    )

with tab_arch:
    st.subheader("System Architecture & Cloud Demo Scope")
    st.markdown(
        "**Dual-Layer Scam & Drift Guard** combines calibrated supervised classification with "
        "legitimate-only unsupervised anomaly detection behind a strict Pydantic v2 validation boundary:"
    )
    st.markdown(
        "1. **Strict Input Boundary (`validate_transaction_payload`):** Rejects empty/whitespace IDs, "
        "Swagger `'string'` placeholders, non-finite numbers, boolean coercions, and invalid country codes "
        "before inference—while preserving genuine unfamiliar channels, merchants, and device IDs.\n"
        "2. **Stateless 27-Feature Engineering (`FeatureTransformer`):** Builds exact train/serve parity "
        "log-scaled amount ratios, burst velocity ratios, temporal encodings, and OHE channels/merchants.\n"
        "3. **Dual-Layer Scoring + Policy C:** Evaluates calibrated XGBoost (`v1.0.0`) + PCA(21) Isolation "
        "Forest, maps into the 4 risk quadrants (`APPROVE`, `STEP_UP_AUTH`, `MANUAL_REVIEW`, `HARD_BLOCK`), "
        "and computes top-3 local TreeSHAP drivers via preloaded `TreeExplainer`."
    )

    scope_df = pd.DataFrame(
        [
            {"Capability": "Real-time Dual-Layer Scoring & TreeSHAP", "Cloud Demo (This App)": "Active (In-Process)", "Full Stack (GitHub / Docker)": "Active (FastAPI --workers 1)"},
            {"Capability": "Strict Pydantic Validation & Unseen Categories", "Cloud Demo (This App)": "Active", "Full Stack (GitHub / Docker)": "Active (HTTP 422)"},
            {"Capability": "SHA-256 Verified Champion Bundle (v1.0.0)", "Cloud Demo (This App)": "Active (cloud_artifacts/)", "Full Stack (GitHub / Docker)": "Active (ModelLifecycleManager)"},
            {"Capability": "SQLite WAL / PostgreSQL Persistence & Idempotency", "Cloud Demo (This App)": "Omitted (Stateless ₹0 Demo)", "Full Stack (GitHub / Docker)": "Active"},
            {"Capability": "7-State Covariate Drift Worker & Cooldown Alerts", "Cloud Demo (This App)": "Omitted (Not Fabricated)", "Full Stack (GitHub / Docker)": "Active (BH-FDR + Evidently)"},
            {"Capability": "Champion–Challenger Promotion / Rollback Admin API", "Cloud Demo (This App)": "Disabled (Public Read-Only)", "Full Stack (GitHub / Docker)": "Active (X-Admin-Key Protected)"},
        ]
    )
    st.dataframe(
        scope_df,
        width="stretch",
        hide_index=True,
        alt="Comparison between the lightweight Streamlit Community Cloud demo and full Docker stack",
    )
