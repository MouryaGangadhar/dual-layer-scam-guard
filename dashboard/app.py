"""Clean, minimalist Streamlit Operations Console for Dual-Layer Scam & Drift Guard."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Dual-Layer Scam & Drift Guard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimalist, formal analytical styling
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 6px;
            padding: 12px 14px;
        }
        .status-pill {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.85rem;
        }
        .status-HEALTHY { background: #dcfce7; color: #166534; }
        .status-WARNING { background: #fef9c3; color: #854d0e; }
        .status-DATA_DRIFT_DETECTED { background: #fef9c3; color: #854d0e; }
        .status-DISAGREEMENT_ALERT { background: #ffedd5; color: #9a3412; }
        .status-INVESTIGATION_REQUIRED { background: #fed7aa; color: #9a3412; }
        .status-PERFORMANCE_DEGRADED { background: #fecaca; color: #991b1b; }
        .status-RETRAIN_RECOMMENDED { background: #fee2e2; color: #991b1b; }
        .status-RETRAIN_REQUIRED { background: #fee2e2; color: #991b1b; }
        .status-INSUFFICIENT_DATA { background: #e2e8f0; color: #334155; }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(path: str, params: dict[str, Any] | None = None) -> Any:
    resp = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, json_body: dict[str, Any] | None = None) -> Any:
    resp = requests.post(f"{API_BASE_URL}{path}", json=json_body, timeout=60)
    resp.raise_for_status()
    return resp.json()


# Sidebar Header & Health Check
st.sidebar.title("Scam & Drift Guard")
st.sidebar.caption("Explainable Hybrid Fraud & Drift Operations Console")

try:
    health = api_get("/v1/health")
    st.sidebar.success(
        f"API: {health['status'].upper()} | Model: {health.get('active_model_version', 'N/A')}"
    )
    api_available = True
except Exception as exc:
    st.sidebar.error(f"FastAPI unreachable at {API_BASE_URL}")
    st.sidebar.caption(str(exc))
    api_available = False

if st.sidebar.button("Refresh Console", width="stretch"):
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Architecture**\n"
    "- **Layer 1:** Calibrated XGBoost + TreeSHAP\n"
    "- **Layer 2:** Legit-only Isolation Forest\n"
    "- **Fusion:** 4-Quadrant Risk Engine\n"
    "- **Monitor:** Covariate Drift + Layer Disagreement"
)

st.title("Dual-Layer Scam & Drift Guard")
st.caption(
    "Real-time hybrid fraud scoring combining supervised pattern recognition (XGBoost), "
    "unsupervised anomaly detection (Isolation Forest), TreeSHAP attribution, and covariate drift monitoring."
)

if not api_available:
    st.warning(
        f"Start the FastAPI backend first (`uvicorn scam_guard.api.main:app --host 127.0.0.1 --port 8000`) "
        f"so the console can query live predictions and monitoring endpoints at `{API_BASE_URL}`."
    )
    st.stop()

# Fetch core live payloads
try:
    metrics_payload = api_get("/v1/metrics")
    drift_latest = api_get("/v1/monitoring/drift/latest")
    recent_txs = api_get("/v1/predictions/recent", params={"limit": 200})
    try:
        lifecycle_models = api_get("/v1/lifecycle/models")
    except Exception:
        lifecycle_models = {}
except Exception as exc:
    st.error(f"Failed to fetch live telemetry from API: {exc}")
    st.stop()

live_ops = metrics_payload.get("live_operations", {})
eval_report = metrics_payload.get("evaluation_report", {})
active_pol_info = live_ops.get("active_policy", {})
st.caption(
    f"Active Champion: **{health.get('active_model_version', 'N/A')}** | "
    f"Policy: **{active_pol_info.get('policy_version', health.get('active_policy_version', 'N/A'))}** | "
    f"Shadow Challenger: **{lifecycle_models.get('shadow_challenger_version') or 'None'}** "
    "*(All simulated waves & business costs reflect synthetic/assumed cost models)*"
)

tab_overview, tab_inspector, tab_models, tab_simulator, tab_drift, tab_system = st.tabs(
    [
        "Live Overview",
        "Transaction & SHAP Inspector",
        "Model Benchmarks",
        "Chaos Simulator",
        "Drift & Disagreement Monitor",
        "System & Governance",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: LIVE OVERVIEW
# ---------------------------------------------------------------------------
with tab_overview:
    total_scored = int(live_ops.get("total_scored", 0))
    dec_counts = live_ops.get("decision_counts", {})
    quad_counts = live_ops.get("quadrant_counts", {})

    approve_cnt = int(dec_counts.get("APPROVE", 0))
    step_up_cnt = int(dec_counts.get("STEP_UP_AUTH", 0))
    review_cnt = int(dec_counts.get("MANUAL_REVIEW", 0))
    block_cnt = int(dec_counts.get("HARD_BLOCK", 0))
    denom = max(total_scored, 1)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Scored", f"{total_scored:,}")
    c2.metric("Approved", f"{approve_cnt / denom:.1%}", f"{approve_cnt} tx")
    c3.metric("Step-Up Auth", f"{step_up_cnt / denom:.1%}", f"{step_up_cnt} tx")
    c4.metric("Hard Blocked", f"{block_cnt / denom:.1%}", f"{block_cnt} tx")
    c5.metric("Avg Latency", f"{live_ops.get('avg_latency_ms', 0.0):.2f} ms")
    drift_status = drift_latest.get("status", "INSUFFICIENT_DATA")
    c6.markdown(
        f"**Drift Status**<br><span class='status-pill status-{drift_status}'>{drift_status}</span>",
        unsafe_allow_html=True,
    )

    if total_scored == 0:
        st.info("No transactions scored yet. Use the **Chaos Simulator** tab to generate live traffic waves.")
    else:
        col_left, col_right = st.columns(2)
        with col_left:
            dec_df = pd.DataFrame(
                [
                    {"Decision": k, "Count": int(dec_counts.get(k, 0))}
                    for k in ["APPROVE", "STEP_UP_AUTH", "MANUAL_REVIEW", "HARD_BLOCK"]
                ]
            )
            fig_dec = px.bar(
                dec_df,
                x="Decision",
                y="Count",
                color="Decision",
                color_discrete_map={
                    "APPROVE": "#16a34a",
                    "STEP_UP_AUTH": "#eab308",
                    "MANUAL_REVIEW": "#f97316",
                    "HARD_BLOCK": "#dc2626",
                },
                title="Live Hybrid Decision Distribution",
            )
            fig_dec.update_layout(showlegend=False, plot_bgcolor="white", height=340)
            st.plotly_chart(fig_dec, width="stretch")

        with col_right:
            q_matrix = pd.DataFrame(
                [
                    [
                        int(quad_counts.get("HIGH_XGB_LOW_ISO", 0)),
                        int(quad_counts.get("HIGH_XGB_HIGH_ISO", 0)),
                    ],
                    [
                        int(quad_counts.get("LOW_XGB_LOW_ISO", 0)),
                        int(quad_counts.get("LOW_XGB_HIGH_ISO", 0)),
                    ],
                ],
                index=["XGB Flagged (High)", "XGB Normal (Low)"],
                columns=["Isolation Normal", "Isolation Anomalous"],
            )
            fig_q = px.imshow(
                q_matrix,
                text_auto=True,
                color_continuous_scale="Blues",
                title="4-Quadrant Risk Fusion Matrix (Live Counts)",
                aspect="auto",
            )
            fig_q.update_layout(height=340)
            st.plotly_chart(fig_q, width="stretch")

        st.subheader("Recent Flagged & Disagreement Events")
        flagged_rows = [
            tx for tx in recent_txs if tx["decision"] != "APPROVE" or tx["layer_disagreement"]
        ][:15]
        if flagged_rows:
            disp = pd.DataFrame(
                [
                    {
                        "transaction_id": r["transaction_id"],
                        "amount_inr": r["amount"],
                        "channel": r["channel"],
                        "merchant": r["merchant_category"],
                        "xgb_prob": round(r["xgb_probability"], 4),
                        "iso_score": round(r["iso_anomaly_score"], 4),
                        "disagreement": r["layer_disagreement"],
                        "quadrant": r["quadrant"],
                        "decision": r["decision"],
                        "shadow_decision": r.get("shadow_decision"),
                        "policy": r.get("policy_version", "N/A"),
                        "mode": r["traffic_mode"],
                    }
                    for r in flagged_rows
                ]
            )
            st.dataframe(disp, width="stretch", hide_index=True)
        else:
            st.caption("All recent transactions were approved with zero disagreements.")

# ---------------------------------------------------------------------------
# TAB 2: TRANSACTION & SHAP INSPECTOR
# ---------------------------------------------------------------------------
with tab_inspector:
    st.subheader("Transaction Investigation & TreeSHAP Local Attribution")
    if not recent_txs:
        st.info("No transactions in database yet. Fire a wave from the **Chaos Simulator** tab first.")
    else:
        col_f1, col_f2 = st.columns([1, 2])
        with col_f1:
            decision_filter = st.selectbox(
                "Filter by Decision",
                options=["ALL", "HARD_BLOCK", "MANUAL_REVIEW", "STEP_UP_AUTH", "APPROVE"],
            )
        filtered = (
            recent_txs
            if decision_filter == "ALL"
            else [t for t in recent_txs if t["decision"] == decision_filter]
        )

        with col_f2:
            tx_options = [t["transaction_id"] for t in filtered]
            selected_tx_id = st.selectbox("Select Transaction ID", options=tx_options) if tx_options else None

        if filtered:
            summary_df = pd.DataFrame(
                [
                    {
                        "transaction_id": t["transaction_id"],
                        "timestamp": t["timestamp"],
                        "amount": t["amount"],
                        "channel": t["channel"],
                        "merchant": t["merchant_category"],
                        "xgb_prob": round(t["xgb_probability"], 4),
                        "iso_score": round(t["iso_anomaly_score"], 4),
                        "decision": t["decision"],
                        "disagreement": t["layer_disagreement"],
                    }
                    for t in filtered[:50]
                ]
            )
            st.dataframe(summary_df, width="stretch", hide_index=True, height=220)

        if selected_tx_id:
            detail = api_get(f"/v1/predictions/{selected_tx_id}")
            pred = detail["prediction"]
            feats = detail["features"]

            st.markdown("---")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Final Decision", pred["decision"])
            m2.metric("Layer 1 (XGBoost Prob)", f"{pred['xgb_probability']:.4f}", pred["xgb_risk_category"])
            m3.metric("Layer 2 (Anomaly Score)", f"{pred['iso_anomaly_score']:.4f}", "Flagged" if pred["iso_flagged"] else "Normal")
            m4.metric("Layer Disagreement", "YES" if pred["layer_disagreement"] else "NO")

            st.info(f"**Decision Rationale:** {pred['reason_summary']}")

            c_left, c_right = st.columns([1.3, 1.0])
            with c_left:
                drivers = pred.get("top_risk_drivers", [])
                if drivers:
                    drv_df = pd.DataFrame(drivers)
                    fig_shap = go.Figure(
                        go.Bar(
                            x=drv_df["shap_impact"],
                            y=[f"{r['feature']} ({r['feature_value']})" for _, r in drv_df.iterrows()],
                            orientation="h",
                            marker_color=[
                                "#dc2626" if d == "INCREASES_RISK" else "#2563eb"
                                for d in drv_df["direction"]
                            ],
                        )
                    )
                    fig_shap.update_layout(
                        title="Top-3 Layer 1 Risk Drivers (TreeSHAP Impact)",
                        xaxis_title="SHAP Value (Log-Odds Contribution)",
                        yaxis=dict(autorange="reversed"),
                        plot_bgcolor="white",
                        height=280,
                    )
                    st.plotly_chart(fig_shap, width="stretch")

            with c_right:
                st.markdown("**Transaction Context Features**")
                ctx_df = pd.DataFrame(
                    [{"Feature": k, "Value": str(v)} for k, v in feats.items()]
                )
                st.dataframe(ctx_df, width="stretch", hide_index=True, height=250)

            # Verified Analyst Feedback
            with st.expander("Submit Verified Investigation Outcome"):
                with st.form(key=f"fb_form_{selected_tx_id}"):
                    fb_status = st.selectbox(
                        "Verified Outcome",
                        options=[
                            "CONFIRMED_FRAUD",
                            "CONFIRMED_LEGIT",
                            "PENDING_INVESTIGATION",
                            "UNDER_INVESTIGATION",
                            "UNKNOWN",
                        ],
                    )
                    fb_notes = st.text_input("Investigation Notes", value="")
                    fb_submit = st.form_submit_button("Record Verified Outcome")
                    if fb_submit:
                        api_post(
                            "/v1/feedback",
                            json_body={
                                "transaction_id": selected_tx_id,
                                "verified_status": fb_status,
                                "notes": fb_notes,
                                "submitted_by": "ops_console",
                            },
                        )
                        st.success(f"Verified outcome '{fb_status}' recorded for {selected_tx_id}.")
                        st.rerun()

            if detail.get("feedback"):
                st.markdown("**Recorded Investigation Feedback**")
                st.dataframe(pd.DataFrame(detail["feedback"]), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# TAB 3: MODEL BENCHMARKS
# ---------------------------------------------------------------------------
with tab_models:
    st.subheader("Offline Chronological Evaluation (Holdout Months 6–7)")
    if not eval_report:
        st.warning("Evaluation report not found. Run `python -m scam_guard.training.run_pipeline`.")
    else:
        sup = eval_report.get("supervised_models", {})
        anom = eval_report.get("anomaly_experiment", {})
        hyb = eval_report.get("hybrid_fusion", {}).get("test", {})

        rows = []
        for name, label in [
            ("logistic_regression", "Baseline: Logistic Regression"),
            ("random_forest", "Baseline: Random Forest"),
            ("xgboost_calibrated", "Layer 1: XGBoost (Calibrated)"),
        ]:
            if name in sup:
                t = sup[name]["test"]
                rows.append(
                    {
                        "Model": label,
                        "PR-AUC": t["pr_auc"],
                        "ROC-AUC": t["roc_auc"],
                        "Recall@2%FPR": t["recall_at_2pct_fpr"],
                        "Precision": t["precision"],
                        "Recall": t["recall"],
                        "FPR": t["fpr"],
                        "Business Cost": sup[name]["test_business_cost"],
                    }
                )
        for key, label in [
            ("without_pca", "Layer 2: Isolation Forest (No PCA)"),
            ("with_pca", "Layer 2: Isolation Forest (With PCA)"),
        ]:
            if key in anom:
                t = anom[key]["test"]
                rows.append(
                    {
                        "Model": label,
                        "PR-AUC": t["pr_auc"],
                        "ROC-AUC": t["roc_auc"],
                        "Recall@2%FPR": t["recall_at_2pct_fpr"],
                        "Precision": t["precision"],
                        "Recall": t["recall"],
                        "FPR": t["fpr"],
                        "Business Cost": anom[key]["test_business_cost"],
                    }
                )

        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(
            f"Selected Anomaly Variant: **{anom.get('selected_variant', 'N/A')}**. "
            "Note: Layer 2 was trained exclusively on legitimate transactions (unsupervised); "
            "anomaly scores reflect unusualness relative to normal behavior, not probability of fraud."
        )

        if hyb:
            tot_tx = max(int(hyb.get("total_transactions", 1)), 1)
            fraud_tot = int(hyb.get("fraud_total", 0))
            legit_tot = max(tot_tx - fraud_tot, 1)
            int_all = (
                int(hyb.get("decision_counts", {}).get("HARD_BLOCK", 0))
                + int(hyb.get("manual_review_volume", 0))
                + int(hyb.get("step_up_auth_volume", 0))
            )
            overall_int_rate = int_all / tot_tx
            st.markdown("**Hybrid 4-Quadrant Engine (v1.0.0 Test Set — Simulated Costs)**")
            h1, h2, h3, h4, h5 = st.columns(5)
            h1.metric("Strict Block Recall", f"{hyb['fraud_recall_strict_block']:.2%}")
            h2.metric("Total Intervened Recall", f"{hyb['fraud_recall_with_step_up_or_review']:.2%}")
            h3.metric("False Block Rate", f"{hyb['false_block_rate']:.2%}")
            h4.metric("Overall Intervention Rate", f"{overall_int_rate:.2%}")
            h5.metric("Simulated Business Cost", f"{hyb['estimated_business_cost']:,.1f}")

        p7d_rep_path = Path("reports/phase7d/phase7d_results.json")
        if p7d_rep_path.exists():
            import json as _json

            p7d_data = _json.loads(p7d_rep_path.read_text(encoding="utf-8"))
            p7d_sum = p7d_data.get("fresh_final_summary", {})
            if p7d_sum:
                st.markdown("**Phase 7D Candidate Policy Comparison (Causal v2 Cohort, 3 Fresh Final Seeds [404, 505, 606] Mean)**")
                st.caption(
                    "Note: `Legit Intervention Rate` excludes confirmed fraud; `Total Intervened Recall` includes STEP_UP_AUTH "
                    "and MANUAL_REVIEW (assumed 75% / 90% effective in simulated cost model, not guaranteed prevention)."
                )
                pol_rows = [
                    {
                        "Strategy": k,
                        "Strict Block Recall": v["hard_block_recall_mean"],
                        "Total Intervened Recall": v["intervened_recall_mean"],
                        "False Block Rate": v["false_block_rate_mean"],
                        "Legit Intervention Rate": v["total_intervention_rate_mean"],
                        "Manual Review Rate": v["manual_review_rate_mean"],
                        "Simulated Cost (Mean)": v["realized_cost_mean"],
                    }
                    for k, v in p7d_sum.items()
                ]
                st.dataframe(pd.DataFrame(pol_rows), width="stretch", hide_index=True)

        plot_paths = eval_report.get("plot_paths", {})
        pcols = st.columns(4)
        for idx, (title, key_or_path) in enumerate(
            [
                ("Precision-Recall Curves", plot_paths.get("pr_curve", "")),
                ("Anomaly Score Distribution", plot_paths.get("anomaly_scores", "")),
                ("Global TreeSHAP Importance", plot_paths.get("shap_summary", "")),
                ("Calibration Reliability (Phase 7D)", "reports/phase7d/calibration_curves.png"),
            ]
        ):
            if key_or_path and Path(key_or_path).exists():
                pcols[idx].image(key_or_path, caption=title, width="stretch")

# ---------------------------------------------------------------------------
# TAB 4: CHAOS SIMULATOR
# ---------------------------------------------------------------------------
with tab_simulator:
    st.subheader("Live Chaos & Scenario Simulator")
    st.write(
        "Inject controlled transaction waves directly into `POST /v1/score` to observe how "
        "Layer 1, Layer 2, the 4-Quadrant Fusion Engine, and the Drift Monitor respond in real time."
    )

    sim_count = st.slider("Batch Size (Transactions per Wave)", min_value=20, max_value=200, value=60, step=10)
    b1, b2, b3, b4 = st.columns(4)

    sim_result: dict[str, Any] | None = None
    if b1.button("Send Normal Traffic", width="stretch"):
        with st.spinner("Scoring normal traffic wave..."):
            sim_result = api_post("/v1/simulate", json_body={"mode": "normal", "count": sim_count})
    if b2.button("Send Zero-Day Attack Wave", width="stretch"):
        with st.spinner("Scoring zero-day evasion wave..."):
            sim_result = api_post("/v1/simulate", json_body={"mode": "zero_day", "count": sim_count})
    if b3.button("Send Distribution Shift Event", width="stretch"):
        with st.spinner("Scoring macro distribution shift wave..."):
            sim_result = api_post("/v1/simulate", json_body={"mode": "drift", "count": sim_count})
    if b4.button("Run Drift Check Now", type="primary", width="stretch"):
        with st.spinner("Running statistical & Evidently drift analysis..."):
            drift_res = api_post("/v1/monitoring/drift/run")
        st.success(
            f"Drift Check Complete -> Status: **{drift_res['status']}** | "
            f"Drifted Features: {drift_res['drifted_features_count']}/{drift_res['total_monitored_features']} | "
            f"Disagreement Rate: {drift_res['layer_disagreement_rate']:.2%}"
        )

    if sim_result is not None:
        st.success(
            f"Simulated **{sim_result['count']}** `{sim_result['mode']}` transactions | "
            f"Layer Disagreement Rate: **{sim_result['layer_disagreement_rate']:.1%}**"
        )
        st.json({"decision_counts": sim_result["decision_counts"]})
        if sim_result.get("sample_results"):
            sample_rows = [
                {
                    "transaction_id": r["transaction_id"],
                    "decision": r["decision"],
                    "quadrant": r["quadrant"],
                    "xgb_prob": r["scores"]["xgb_probability"],
                    "iso_score": r["scores"]["iso_anomaly_score"],
                    "disagreement": r["scores"]["layer_disagreement"],
                    "top_driver": r["top_risk_drivers"][0]["feature"] if r["top_risk_drivers"] else "",
                }
                for r in sim_result["sample_results"]
            ]
            st.dataframe(pd.DataFrame(sample_rows), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# TAB 5: DRIFT & DISAGREEMENT MONITOR
# ---------------------------------------------------------------------------
with tab_drift:
    st.subheader("Covariate Data Drift & Layer Disagreement Monitor")
    d_col1, d_col2 = st.columns([3, 1])
    with d_col1:
        st.markdown(
            f"Current Status: <span class='status-pill status-{drift_status}'>{drift_status}</span> "
            f"| Window Size: **{drift_latest.get('window_size', 0)}** "
            f"| Drifted Features: **{drift_latest.get('drifted_features_count', 0)} / {drift_latest.get('total_monitored_features', 0)}** "
            f"| Disagreement Rate: **{drift_latest.get('layer_disagreement_rate', 0.0):.2%}**",
            unsafe_allow_html=True,
        )
    with d_col2:
        if st.button("Trigger Drift Report", width="stretch"):
            api_post("/v1/monitoring/drift/run")
            st.rerun()

    st.caption(
        "Distinction: **Data Drift** (Benjamini-Hochberg FDR + PSI/Cohen's d) measures input shifts vs. reference; "
        "**Data Quality** detects schema/null/out-of-range issues; "
        "**Layer Disagreement** tracks all 4 quadrants; "
        "**Performance Degraded** & **Retrain Recommended** require confirmed outcomes or sustained multi-signal evidence."
    )

    dq = drift_latest.get("data_quality", {})
    retrain_rec = drift_latest.get("retraining_recommendation", {})
    col_q, col_r = st.columns(2)
    with col_q:
        st.markdown("**Data Quality Assessment**")
        st.json(dq if dq else {"status": "N/A"})
    with col_r:
        st.markdown("**Retraining Advisory (No Auto-Retrain)**")
        st.json(retrain_rec if retrain_rec else {"recommended": False, "auto_retrain_enabled": False})

    alerts_list = api_get("/v1/monitoring/alerts", params={"limit": 20})
    st.markdown("**Monitoring Alert Lifecycle (Deduplicated & Cooldown-Gated)**")
    if alerts_list:
        st.dataframe(pd.DataFrame(alerts_list), width="stretch", hide_index=True)
        active_alerts = [a for a in alerts_list if a["state"] == "OPEN"]
        if active_alerts:
            ack_id = st.selectbox("Acknowledge Active Alert ID", options=[a["id"] for a in active_alerts])
            if st.button("Acknowledge Alert", key="ack_alert_btn"):
                api_post(f"/v1/monitoring/alerts/{ack_id}/acknowledge", json_body={"actor": "ops_console"})
                st.rerun()
    else:
        st.caption("No monitoring alerts recorded.")

    feat_details = drift_latest.get("details", {}).get("features", {})
    if feat_details:
        f_rows = [{"feature": fname, **finfo} for fname, finfo in feat_details.items()]
        st.dataframe(pd.DataFrame(f_rows), width="stretch", hide_index=True)

    drift_hist = api_get("/v1/monitoring/drift/history", params={"limit": 30})
    if drift_hist:
        hdf = pd.DataFrame(drift_hist)
        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=hdf["checked_at"],
                y=hdf["drifted_features_share"],
                mode="lines+markers",
                name="Drifted Features Share",
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=hdf["checked_at"],
                y=hdf["layer_disagreement_rate"],
                mode="lines+markers",
                name="Layer Disagreement Rate",
            )
        )
        fig_trend.update_layout(
            title="Drift & Disagreement Trend Over Monitoring Runs",
            yaxis_title="Rate [0, 1]",
            plot_bgcolor="white",
            height=300,
        )
        st.plotly_chart(fig_trend, width="stretch")

    html_path = drift_latest.get("report_html_path", "")
    if html_path and Path(html_path).exists():
        with st.expander("Interactive Evidently Data Drift Report", expanded=False):
            html_content = Path(html_path).read_text(encoding="utf-8", errors="ignore")
            components.html(html_content, height=750, scrolling=True)

# ---------------------------------------------------------------------------
# TAB 6: SYSTEM & GOVERNANCE
# ---------------------------------------------------------------------------
with tab_system:
    st.subheader("Model Metadata, Thresholds & Verified Feedback Metrics")
    models_info = api_get("/v1/models")
    c_s1, c_s2 = st.columns(2)
    with c_s1:
        st.markdown("**Active Fusion Thresholds & Policy Metadata**")
        st.json(models_info.get("active_thresholds", {}))
        st.json(models_info.get("active_policy", {}))
        st.markdown("**Verified Outcome Performance & Label Bias Audit**")
        vp = metrics_payload.get("verified_feedback_performance", {})
        eval_st = vp.get("evaluation_status", "INSUFFICIENT_EVIDENCE" if not vp.get("sufficient_for_perf_gate", False) else ("DEGRADED" if vp.get("degraded") else "HEALTHY"))
        if eval_st == "INSUFFICIENT_EVIDENCE":
            reasons_txt = "; ".join(vp.get("insufficient_evidence_reasons", [])) or "Insufficient confirmed labels."
            st.info(f"Performance Gate: **INSUFFICIENT_EVIDENCE** — {reasons_txt} Do not interpret as healthy or degraded.")
        elif eval_st == "DEGRADED":
            st.error(f"Performance Gate: **DEGRADED** — {'; '.join(vp.get('degradation_reasons', []))}")
        else:
            st.success("Performance Gate: **HEALTHY** on mature verified feedback.")
        if vp.get("selection_bias_warning"):
            st.warning(
                f"Selection bias risk: {vp.get('intervened_share_of_labels', 0.0):.1%} of confirmed labels "
                "come from intervened decisions; random-audit feedback on approved traffic is needed for unbiased recall."
            )
        st.json(vp)
    with c_s2:
        st.markdown("**Active Model Metadata, Lifecycle Registry & Provenance**")
        st.json(models_info.get("active_metadata", {}))
        if lifecycle_models.get("models"):
            st.markdown("**Immutable Registry Bundles (Champion & Candidates)**")
            st.dataframe(pd.DataFrame(lifecycle_models["models"]), width="stretch", hide_index=True)
        mlf_path = Path("reports/phase7f/mlflow_verification.json")
        if mlf_path.exists():
            import json as _json

            mlf = _json.loads(mlf_path.read_text(encoding="utf-8"))
            st.markdown("**Verified Local MLflow Runs**")
            st.caption(f"Tracking URI: `{mlf.get('tracking_uri', 'N/A')}`")
            st.json({k: {"run_id": v["run_id"], "metrics": v["logged_metrics"]} for k, v in mlf.get("runs", {}).items()})
