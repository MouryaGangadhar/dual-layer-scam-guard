"""FastAPI route definitions for durable atomic scoring, idempotency, versioned feedback, and 7-state monitoring."""

import json
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import func, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from scam_guard.api.dependencies import get_inference_engine, verify_admin_key
from scam_guard.api.idempotency import compute_payload_hash
from scam_guard.api.schemas import (
    AlertAckRequest,
    BatchScoreRequest,
    BatchScoreResponse,
    DriftStatusResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ModelPromoteRequest,
    ModelRollbackRequest,
    PolicyUpdateRequest,
    RecentPredictionItem,
    ScoreResponse,
    ShadowChallengerRequest,
    SimulateRequest,
    ThresholdUpdateRequest,
    TransactionDetailResponse,
    TransactionRequest,
)
from scam_guard.config import get_settings, load_drift_config, load_model_config
from scam_guard.features.history_store import (
    OutOfOrderEventError,
    SQLiteTransactionHistoryStore,
    normalize_utc_timestamp,
)
from scam_guard.inference.engine import DualLayerInferenceEngine
from scam_guard.inference.loader import BundleCompatibilityError, BundleIntegrityError
from scam_guard.lifecycle.registry import ModelLifecycleManager
from scam_guard.monitoring.alerts import acknowledge_alert, list_alerts
from scam_guard.monitoring.db import (
    AdminAuditEventRecord,
    DatabaseUnavailableError,
    FeedbackRecord,
    ModelRegistryRecord,
    PredictionLog,
    TransactionRecord,
    get_session,
    run_with_db_retry,
)
from scam_guard.monitoring.drift_job import (
    evaluate_verified_performance,
    get_drift_history,
    get_latest_drift_report,
    run_drift_analysis,
)
from scam_guard.monitoring.quality import evaluate_data_quality
from scam_guard.simulation import generate_simulation_batch

router = APIRouter()


class IdempotencyConflictError(Exception):
    """Raised when the same transaction_id arrives with a materially different payload."""


def _prediction_row_to_score_response(
    row: PredictionLog,
    xgb_threshold: float,
    iso_threshold: float,
    replayed: bool = True,
) -> ScoreResponse:
    return ScoreResponse(
        transaction_id=row.transaction_id,
        decision=row.decision,
        quadrant=row.quadrant,
        reason_summary=row.reason_summary,
        scores={
            "xgb_probability": row.xgb_probability,
            "xgb_threshold": xgb_threshold,
            "xgb_risk_category": row.xgb_risk_category,
            "xgb_flagged": row.xgb_flagged,
            "iso_anomaly_score": row.iso_anomaly_score,
            "iso_threshold": iso_threshold,
            "iso_flagged": row.iso_flagged,
            "layer_disagreement": row.layer_disagreement,
        },
        top_risk_drivers=json.loads(row.top_risk_drivers_json),
        model_version=row.model_version,
        policy_version=getattr(row, "policy_version", "C_original_four_quadrant:v1.0"),
        threshold_config_version=getattr(row, "threshold_config_version", "thresholds-yaml-v1"),
        shadow_decision=getattr(row, "shadow_decision", None),
        idempotency_replayed=replayed,
        context_indicators=json.loads(getattr(row, "context_indicators_json", "{}") or "{}"),
        action_expected_costs=json.loads(getattr(row, "action_expected_costs_json", "{}") or "{}"),
        latency_ms=row.latency_ms,
        traffic_mode=row.traffic_mode,
        scored_at=row.scored_at,
    )


def _score_and_persist_atomically(
    payload_dict: dict[str, Any],
    engine: DualLayerInferenceEngine,
    database_url: str | None = None,
) -> ScoreResponse:
    """Atomically score + enforce idempotency + update history + persist ledger."""
    tx_id = str(payload_dict["transaction_id"])
    payload_hash = compute_payload_hash(payload_dict)
    utc_ts = normalize_utc_timestamp(payload_dict["timestamp"])
    use_history = bool(payload_dict.get("use_persistent_history", False))
    late_policy = str(payload_dict.get("late_event_policy", "reject"))
    location = str(payload_dict.get("location", "UNKNOWN"))

    def _op() -> ScoreResponse:
        with get_session(database_url) as session:
            existing_tx = (
                session.query(TransactionRecord)
                .filter(TransactionRecord.transaction_id == tx_id)
                .first()
            )
            if existing_tx is not None:
                if existing_tx.payload_hash != payload_hash:
                    raise IdempotencyConflictError(
                        f"Transaction '{tx_id}' already exists with a different payload."
                    )
                existing_pred = (
                    session.query(PredictionLog)
                    .filter(PredictionLog.transaction_id == tx_id)
                    .first()
                )
                if existing_pred is not None:
                    return _prediction_row_to_score_response(
                        existing_pred,
                        xgb_threshold=engine.xgb_threshold,
                        iso_threshold=engine.iso_threshold,
                        replayed=True,
                    )

            effective_payload = dict(payload_dict)
            effective_payload["timestamp"] = utc_ts
            hist_store = SQLiteTransactionHistoryStore(
                database_url=database_url,
                late_event_policy=late_policy,
            )

            if use_history:
                ctx = hist_store.compute_behavioral_context_in_session(
                    session=session,
                    account_id=str(effective_payload["account_id"]),
                    timestamp=utc_ts,
                    device_id=str(effective_payload["device_id"]),
                    ip_country=str(effective_payload["ip_country"]),
                    location=location,
                    default_avg_amount=float(effective_payload.get("avg_amount_30d", 1500.0)),
                )
                effective_payload.update(ctx)

            scored = engine.score_transaction(
                effective_payload,
                traffic_mode=str(effective_payload.get("traffic_mode", "live")),
            )
            scores = scored["scores"]

            # Always record canonical transaction & flush before child FK writes
            session.add(
                TransactionRecord(
                    transaction_id=tx_id,
                    account_id=str(effective_payload["account_id"]),
                    event_timestamp=utc_ts,
                    payload_hash=payload_hash,
                    amount=float(effective_payload["amount"]),
                    channel=str(effective_payload["channel"]),
                    merchant_category=str(effective_payload["merchant_category"]),
                    device_id=str(effective_payload["device_id"]),
                    ip_country=str(effective_payload["ip_country"]),
                    location=location,
                    traffic_mode=str(effective_payload.get("traffic_mode", "live")),
                )
            )
            session.flush()

            hist_store.record_event_in_session(
                session=session,
                transaction_id=tx_id,
                account_id=str(effective_payload["account_id"]),
                timestamp=utc_ts,
                amount=float(effective_payload["amount"]),
                device_id=str(effective_payload["device_id"]),
                ip_country=str(effective_payload["ip_country"]),
                location=location,
                decision_outcome=str(scored["decision"]),
                quarantine_late_event=(late_policy == "quarantine"),
            )

            session.add(
                PredictionLog(
                    transaction_id=tx_id,
                    account_id=str(effective_payload["account_id"]),
                    timestamp=utc_ts.replace(tzinfo=None),
                    event_timestamp=utc_ts,
                    processing_timestamp=scored["scored_at"],
                    payload_hash=payload_hash,
                    amount=float(effective_payload["amount"]),
                    channel=str(effective_payload["channel"]),
                    merchant_category=str(effective_payload["merchant_category"]),
                    device_id=str(effective_payload["device_id"]),
                    ip_country=str(effective_payload["ip_country"]),
                    avg_amount_30d=float(effective_payload["avg_amount_30d"]),
                    tx_count_10m=int(effective_payload["tx_count_10m"]),
                    tx_count_24h=int(effective_payload["tx_count_24h"]),
                    seconds_since_last_tx=float(effective_payload["seconds_since_last_tx"]),
                    account_age_days=float(effective_payload["account_age_days"]),
                    is_new_device=int(effective_payload["is_new_device"]),
                    is_geo_jump=int(effective_payload["is_geo_jump"]),
                    xgb_probability=float(scores["xgb_probability"]),
                    xgb_risk_category=str(scores["xgb_risk_category"]),
                    iso_anomaly_score=float(scores["iso_anomaly_score"]),
                    xgb_flagged=bool(scores["xgb_flagged"]),
                    iso_flagged=bool(scores["iso_flagged"]),
                    layer_disagreement=bool(scores["layer_disagreement"]),
                    quadrant=str(scored["quadrant"]),
                    decision=str(scored["decision"]),
                    reason_summary=str(scored["reason_summary"]),
                    top_risk_drivers_json=json.dumps(scored["top_risk_drivers"]),
                    model_version=str(scored["model_version"]),
                    policy_version=str(scored["policy_version"]),
                    threshold_config_version=str(scored["threshold_config_version"]),
                    shadow_decision=scored.get("shadow_decision"),
                    context_indicators_json=json.dumps(scored.get("context_indicators", {})),
                    action_expected_costs_json=json.dumps(scored.get("action_expected_costs", {})),
                    latency_ms=float(scored["latency_ms"]),
                    traffic_mode=str(scored.get("traffic_mode", "live")),
                    scored_at=scored["scored_at"],
                )
            )
            session.flush()
            return ScoreResponse(**scored, idempotency_replayed=False)

    try:
        return run_with_db_retry(_op)
    except IdempotencyConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except OutOfOrderEventError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except IntegrityError:
        # Handle concurrent duplicate submission race safely without creating partial rows
        with get_session(database_url) as session:
            existing_tx = (
                session.query(TransactionRecord)
                .filter(TransactionRecord.transaction_id == tx_id)
                .first()
            )
            if existing_tx is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Concurrent persistence conflict; transaction not committed.",
                )
            if existing_tx.payload_hash != payload_hash:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Transaction '{tx_id}' already exists with a different payload.",
                )
            existing_pred = (
                session.query(PredictionLog)
                .filter(PredictionLog.transaction_id == tx_id)
                .first()
            )
            if existing_pred is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Transaction exists without prediction record; retry scoring.",
                )
            return _prediction_row_to_score_response(
                existing_pred,
                xgb_threshold=engine.xgb_threshold,
                iso_threshold=engine.iso_threshold,
                replayed=True,
            )
    except (DatabaseUnavailableError, SQLAlchemyError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Durable persistence failed after retries: {exc}",
        ) from exc


def _row_to_recent_item(row: PredictionLog) -> RecentPredictionItem:
    return RecentPredictionItem(
        transaction_id=row.transaction_id,
        account_id=row.account_id,
        timestamp=row.timestamp,
        amount=row.amount,
        channel=row.channel,
        merchant_category=row.merchant_category,
        xgb_probability=row.xgb_probability,
        xgb_risk_category=row.xgb_risk_category,
        iso_anomaly_score=row.iso_anomaly_score,
        xgb_flagged=row.xgb_flagged,
        iso_flagged=row.iso_flagged,
        layer_disagreement=row.layer_disagreement,
        quadrant=row.quadrant,
        decision=row.decision,
        reason_summary=row.reason_summary,
        top_risk_drivers=json.loads(row.top_risk_drivers_json),
        model_version=row.model_version,
        policy_version=getattr(row, "policy_version", "C_original_four_quadrant:v1.0"),
        threshold_config_version=getattr(row, "threshold_config_version", "thresholds-yaml-v1"),
        shadow_decision=getattr(row, "shadow_decision", None),
        latency_ms=row.latency_ms,
        traffic_mode=row.traffic_mode,
        scored_at=row.scored_at,
    )


@router.get("/", tags=["System"])
def root() -> dict[str, str]:
    return {
        "service": "Dual-Layer Scam & Drift Guard",
        "status": "running",
        "docs": "/docs",
        "health": "/v1/health",
    }


@router.get("/v1/health", response_model=HealthResponse, tags=["System"])
def health_check(request: Request) -> HealthResponse:
    engine: DualLayerInferenceEngine | None = getattr(request.app.state, "engine", None)
    db_ok = False
    history_ok = False
    try:
        with get_session() as session:
            session.execute(text("SELECT 1"))
            session.execute(text("SELECT COUNT(*) FROM account_state"))
            db_ok = True
            history_ok = True
    except Exception:
        db_ok = False
        history_ok = False

    policy_ver = engine.get_policy_state()["policy_version"] if engine else None
    return HealthResponse(
        status="ok" if (engine is not None and db_ok and history_ok) else "degraded",
        models_loaded=engine is not None,
        db_connected=db_ok,
        history_store_ready=history_ok,
        active_model_version=engine.bundle.model_version if engine else None,
        active_policy_version=policy_ver,
    )


@router.post("/v1/score", response_model=ScoreResponse, tags=["Scoring"])
def score_transaction(
    payload: TransactionRequest,
    engine: DualLayerInferenceEngine = Depends(get_inference_engine),
) -> ScoreResponse:
    return _score_and_persist_atomically(payload.model_dump(), engine=engine)


@router.post("/v1/score/batch", response_model=BatchScoreResponse, tags=["Scoring"])
def score_batch(
    batch: BatchScoreRequest,
    engine: DualLayerInferenceEngine = Depends(get_inference_engine),
) -> BatchScoreResponse:
    results: list[ScoreResponse] = []
    for tx in batch.transactions:
        results.append(_score_and_persist_atomically(tx.model_dump(), engine=engine))
    return BatchScoreResponse(count=len(results), results=results)


@router.get("/v1/predictions/recent", response_model=list[RecentPredictionItem], tags=["Transactions"])
def get_recent_predictions(
    limit: int = Query(default=50, ge=1, le=500),
    decision: str | None = Query(default=None),
) -> list[RecentPredictionItem]:
    with get_session() as session:
        q = session.query(PredictionLog)
        if decision:
            q = q.filter(PredictionLog.decision == decision)
        rows = q.order_by(PredictionLog.scored_at.desc(), PredictionLog.id.desc()).limit(limit).all()
        return [_row_to_recent_item(r) for r in rows]


@router.get("/v1/predictions/{transaction_id}", response_model=TransactionDetailResponse, tags=["Transactions"])
def get_transaction_detail(transaction_id: str) -> TransactionDetailResponse:
    with get_session() as session:
        row = (
            session.query(PredictionLog)
            .filter(PredictionLog.transaction_id == transaction_id)
            .first()
        )
        if row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Transaction '{transaction_id}' not found.",
            )
        fb_rows = (
            session.query(FeedbackRecord)
            .filter(FeedbackRecord.transaction_id == transaction_id)
            .order_by(FeedbackRecord.feedback_version.desc(), FeedbackRecord.id.desc())
            .all()
        )
        return TransactionDetailResponse(
            prediction=_row_to_recent_item(row),
            features={
                "device_id": row.device_id,
                "ip_country": row.ip_country,
                "avg_amount_30d": row.avg_amount_30d,
                "tx_count_10m": row.tx_count_10m,
                "tx_count_24h": row.tx_count_24h,
                "seconds_since_last_tx": row.seconds_since_last_tx,
                "account_age_days": row.account_age_days,
                "is_new_device": row.is_new_device,
                "is_geo_jump": row.is_geo_jump,
            },
            feedback=[
                FeedbackResponse(
                    id=fb.id,
                    transaction_id=fb.transaction_id,
                    feedback_version=getattr(fb, "feedback_version", 1),
                    verified_status=fb.verified_status,
                    outcome_source=getattr(fb, "outcome_source", "analyst_review"),
                    intervention_outcome=getattr(fb, "intervention_outcome", "NOT_APPLICABLE"),
                    notes=fb.notes,
                    submitted_by=fb.submitted_by,
                    supersedes_feedback_id=getattr(fb, "supersedes_feedback_id", None),
                    created_at=fb.created_at,
                )
                for fb in fb_rows
            ],
        )


@router.get("/v1/metrics", tags=["Monitoring"])
def get_metrics(engine: DualLayerInferenceEngine = Depends(get_inference_engine)) -> dict[str, Any]:
    with get_session() as session:
        total = int(session.query(func.count(PredictionLog.id)).scalar() or 0)
        dec_rows = (
            session.query(PredictionLog.decision, func.count(PredictionLog.id))
            .group_by(PredictionLog.decision)
            .all()
        )
        quad_rows = (
            session.query(PredictionLog.quadrant, func.count(PredictionLog.id))
            .group_by(PredictionLog.quadrant)
            .all()
        )
        avg_lat = float(session.query(func.avg(PredictionLog.latency_ms)).scalar() or 0.0)
        disagreement_cnt = int(
            session.query(func.count(PredictionLog.id))
            .filter(PredictionLog.layer_disagreement.is_(True))
            .scalar()
            or 0
        )

    verified_perf = evaluate_verified_performance()
    return {
        "live_operations": {
            "total_scored": total,
            "avg_latency_ms": round(avg_lat, 3),
            "layer_disagreement_count": disagreement_cnt,
            "layer_disagreement_rate": round(disagreement_cnt / max(total, 1), 5),
            "decision_counts": {d: int(c) for d, c in dec_rows},
            "quadrant_counts": {q: int(c) for q, c in quad_rows},
            "active_policy": engine.get_policy_state(),
        },
        "verified_feedback_performance": verified_perf,
        "evaluation_report": engine.bundle.evaluation_report,
    }


@router.get("/v1/models", tags=["System"])
def get_models(engine: DualLayerInferenceEngine = Depends(get_inference_engine)) -> dict[str, Any]:
    with get_session() as session:
        rows = session.query(ModelRegistryRecord).order_by(ModelRegistryRecord.id.desc()).limit(20).all()
        history = [
            {
                "model_version": r.model_version,
                "trained_at": r.trained_at,
                "dataset_type": r.dataset_type,
                "xgb_threshold": r.xgb_threshold,
                "iso_threshold": r.iso_threshold,
                "selected_anomaly_variant": r.selected_anomaly_variant,
                "metrics": json.loads(r.metrics_json),
            }
            for r in rows
        ]
    return {
        "active_thresholds": {
            "xgb_threshold": engine.xgb_threshold,
            "iso_threshold": engine.iso_threshold,
            "manual_review_ratio": engine.manual_review_ratio,
        },
        "active_policy": engine.get_policy_state(),
        "active_metadata": engine.bundle.metadata,
        "registry": history,
    }


@router.post("/v1/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED, tags=["Feedback"])
def submit_feedback(payload: FeedbackRequest) -> FeedbackResponse:
    def _op() -> FeedbackResponse:
        with get_session() as session:
            exists = (
                session.query(PredictionLog.id)
                .filter(PredictionLog.transaction_id == payload.transaction_id)
                .first()
            )
            if exists is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Cannot submit feedback: transaction '{payload.transaction_id}' not found.",
                )
            prev = (
                session.query(FeedbackRecord)
                .filter(FeedbackRecord.transaction_id == payload.transaction_id)
                .order_by(FeedbackRecord.feedback_version.desc(), FeedbackRecord.id.desc())
                .first()
            )
            next_ver = (int(prev.feedback_version) + 1) if prev is not None else 1
            prev_id = prev.id if prev is not None else None

            rec = FeedbackRecord(
                transaction_id=payload.transaction_id,
                feedback_version=next_ver,
                verified_status=payload.verified_status,
                outcome_source=payload.outcome_source,
                intervention_outcome=payload.intervention_outcome,
                notes=payload.notes,
                submitted_by=payload.submitted_by,
                supersedes_feedback_id=prev_id,
            )
            session.add(rec)
            session.flush()
            return FeedbackResponse(
                id=rec.id,
                transaction_id=rec.transaction_id,
                feedback_version=rec.feedback_version,
                verified_status=rec.verified_status,
                outcome_source=rec.outcome_source,
                intervention_outcome=rec.intervention_outcome,
                notes=rec.notes,
                submitted_by=rec.submitted_by,
                supersedes_feedback_id=rec.supersedes_feedback_id,
                created_at=rec.created_at,
            )

    try:
        return run_with_db_retry(_op)
    except HTTPException:
        raise
    except (DatabaseUnavailableError, SQLAlchemyError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to persist feedback: {exc}",
        ) from exc


@router.put("/v1/admin/thresholds", tags=["Admin"])
def update_thresholds(
    req: ThresholdUpdateRequest,
    engine: DualLayerInferenceEngine = Depends(get_inference_engine),
    admin_key: str = Depends(verify_admin_key),
) -> dict[str, float]:
    updated = engine.update_thresholds(
        xgb_threshold=req.xgb_threshold,
        iso_threshold=req.iso_threshold,
        manual_review_ratio=req.manual_review_ratio,
    )
    with get_session() as session:
        session.add(
            AdminAuditEventRecord(
                event_type="THRESHOLDS_UPDATED",
                actor="admin",
                details_json=json.dumps(updated),
            )
        )
    return updated


@router.put("/v1/admin/policy", tags=["Admin"])
def update_policy(
    req: PolicyUpdateRequest,
    engine: DualLayerInferenceEngine = Depends(get_inference_engine),
    admin_key: str = Depends(verify_admin_key),
) -> dict[str, Any]:
    try:
        state = engine.set_policy(
            policy_name=req.policy_name,
            shadow_policy_name=req.shadow_policy_name,
            actor="admin",
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {
        "policy_name": state.policy_name,
        "policy_version": state.policy_version,
        "threshold_config_version": state.threshold_config_version,
        "shadow_policy_name": state.shadow_policy_name,
    }


@router.post("/v1/monitoring/drift/run", response_model=DriftStatusResponse, tags=["Monitoring"])
def trigger_drift_check() -> DriftStatusResponse:
    report = run_drift_analysis()
    return DriftStatusResponse(**report)


@router.get("/v1/monitoring/drift/latest", response_model=DriftStatusResponse, tags=["Monitoring"])
def latest_drift() -> DriftStatusResponse:
    report = get_latest_drift_report()
    return DriftStatusResponse(**report)


@router.get("/v1/monitoring/drift/history", tags=["Monitoring"])
def drift_history(limit: int = Query(default=30, ge=1, le=200)) -> list[dict[str, Any]]:
    return get_drift_history(limit=limit)


@router.get("/v1/monitoring/alerts", tags=["Monitoring"])
def monitoring_alerts(
    state: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[dict[str, Any]]:
    return list_alerts(state=state, limit=limit)


@router.post("/v1/monitoring/alerts/{alert_id}/acknowledge", tags=["Monitoring"])
def monitoring_alert_acknowledge(alert_id: int, req: AlertAckRequest | None = None) -> dict[str, Any]:
    actor = req.actor if req is not None else "analyst"
    res = acknowledge_alert(alert_id=alert_id, actor=actor)
    if res is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Alert {alert_id} not found.")
    return res


@router.get("/v1/monitoring/quality", tags=["Monitoring"])
def monitoring_quality(limit: int = Query(default=200, ge=10, le=1000)) -> dict[str, Any]:
    settings = get_settings()
    model_cfg = load_model_config()
    ref_path = settings.resolve_path(model_cfg["data"]["reference_path"])
    ref_df = pd.read_parquet(ref_path) if ref_path.exists() else None
    with get_session() as session:
        rows = session.query(PredictionLog).order_by(PredictionLog.id.desc()).limit(limit).all()
    if not rows:
        return {"status": "INSUFFICIENT_DATA", "severity": "NONE", "issues": [], "row_count": 0}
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
                "timestamp": r.timestamp,
            }
            for r in rows
        ]
    )
    return evaluate_data_quality(cur_df, reference_df=ref_df)


@router.get("/v1/monitoring/feedback-stats", tags=["Monitoring"])
def monitoring_feedback_stats() -> dict[str, Any]:
    drift_cfg = load_drift_config()
    t_sec = drift_cfg["thresholds"]
    return evaluate_verified_performance(
        min_confirmed_samples=int(t_sec.get("min_confirmed_feedback_samples", 20)),
        min_confirmed_positives=int(t_sec.get("min_confirmed_fraud_positives", 5)),
        maturity_hours=int(t_sec.get("feedback_maturity_hours", 24)),
        min_precision=float(t_sec.get("min_verified_precision", 0.35)),
        min_recall=float(t_sec.get("min_verified_recall", 0.45)),
    )


@router.get("/v1/lifecycle/models", tags=["Lifecycle"])
def lifecycle_list_models() -> dict[str, Any]:
    return ModelLifecycleManager().list_models()


@router.get("/v1/lifecycle/models/{model_version}", tags=["Lifecycle"])
def lifecycle_inspect_model(model_version: str) -> dict[str, Any]:
    try:
        return ModelLifecycleManager().inspect_model(model_version)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/v1/lifecycle/compare/{candidate_version}", tags=["Lifecycle"])
def lifecycle_compare(candidate_version: str) -> dict[str, Any]:
    try:
        return ModelLifecycleManager().compare_with_champion(candidate_version)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.put("/v1/admin/models/shadow", tags=["Admin", "Lifecycle"])
def set_shadow_challenger(
    req: ShadowChallengerRequest,
    engine: DualLayerInferenceEngine = Depends(get_inference_engine),
    _admin: str = Depends(verify_admin_key),
) -> dict[str, Any]:
    mgr = ModelLifecycleManager()
    try:
        status_res = mgr.set_shadow_challenger(req.challenger_version, actor="admin")
        sh_bundle = mgr.load_shadow_bundle()
        engine.set_shadow_bundle(sh_bundle)
        return status_res
    except (KeyError, ValueError, BundleIntegrityError, BundleCompatibilityError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/v1/admin/models/promote", tags=["Admin", "Lifecycle"])
def promote_model(
    req: ModelPromoteRequest,
    engine: DualLayerInferenceEngine = Depends(get_inference_engine),
    _admin: str = Depends(verify_admin_key),
) -> dict[str, Any]:
    mgr = ModelLifecycleManager()
    try:
        status_res = mgr.promote_candidate(
            candidate_version=req.candidate_version,
            actor="admin",
            approval_reason=req.approval_reason,
        )
        engine.reload_bundle(mgr.load_active_bundle(), shadow_bundle=mgr.load_shadow_bundle())
        return status_res
    except (KeyError, ValueError, BundleIntegrityError, BundleCompatibilityError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/v1/admin/models/rollback", tags=["Admin", "Lifecycle"])
def rollback_model(
    req: ModelRollbackRequest,
    engine: DualLayerInferenceEngine = Depends(get_inference_engine),
    _admin: str = Depends(verify_admin_key),
) -> dict[str, Any]:
    mgr = ModelLifecycleManager()
    try:
        status_res = mgr.rollback_to_previous(
            actor="admin",
            reason=req.reason,
            target_version=req.target_version,
        )
        engine.reload_bundle(mgr.load_active_bundle(), shadow_bundle=mgr.load_shadow_bundle())
        return status_res
    except (KeyError, ValueError, RuntimeError, BundleIntegrityError, BundleCompatibilityError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/v1/simulate", tags=["Simulation"])
def simulate_traffic(
    req: SimulateRequest,
    engine: DualLayerInferenceEngine = Depends(get_inference_engine),
) -> dict[str, Any]:
    events = [TransactionRequest.model_validate(ev).model_dump() for ev in generate_simulation_batch(mode=req.mode, count=req.count)]
    decision_counts: dict[str, int] = {}
    disagreements = 0
    sample_results: list[dict[str, Any]] = []

    for ev in events:
        res = _score_and_persist_atomically(ev, engine=engine)
        scored_dict = res.model_dump()
        dec = scored_dict["decision"]
        decision_counts[dec] = decision_counts.get(dec, 0) + 1
        if scored_dict["scores"]["layer_disagreement"]:
            disagreements += 1
        if len(sample_results) < 10:
            sample_results.append(scored_dict)

    return {
        "mode": req.mode,
        "count": len(events),
        "decision_counts": decision_counts,
        "layer_disagreement_count": disagreements,
        "layer_disagreement_rate": round(disagreements / max(len(events), 1), 4),
        "sample_results": sample_results,
    }
