"""Strict Pydantic v2 request and response schemas for Dual-Layer Scam & Drift Guard."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

_SWAGGER_PLACEHOLDERS = frozenset({"string"})
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_COUNTRY_ALPHA2_RE = re.compile(r"^[A-Z]{2}$")
_CATEGORY_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _\-/&.]*$")
_INTERNAL_CONTEXT_KEYS = frozenset({"prior_tx_count_30d", "is_out_of_order"})


def _validate_clean_text(
    value: str,
    *,
    field_name: str,
    reject_placeholders: bool = True,
    require_alnum: bool = True,
) -> str:
    if _CONTROL_CHAR_RE.search(value):
        raise ValueError(f"{field_name} must not contain control characters.")
    if reject_placeholders and value.lower() in _SWAGGER_PLACEHOLDERS:
        raise ValueError(f"{field_name} must not be the OpenAPI/Swagger placeholder 'string'.")
    if require_alnum and not any(ch.isalnum() for ch in value):
        raise ValueError(f"{field_name} must contain at least one alphanumeric character.")
    return value


class TransactionRequest(BaseModel):
    """Strict online scoring contract rejecting unexpected fields and invalid placeholders."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

    transaction_id: str = Field(..., min_length=1, max_length=64)
    account_id: str = Field(..., min_length=1, max_length=64)
    timestamp: datetime
    amount: float = Field(..., gt=0.0, le=10_000_000.0)
    channel: str = Field(..., min_length=1, max_length=32)
    merchant_category: str = Field(..., min_length=1, max_length=32)
    device_id: str = Field(..., min_length=1, max_length=64)
    ip_country: str = Field(default="IN", min_length=2, max_length=2)
    avg_amount_30d: float = Field(..., ge=0.0, le=10_000_000.0)
    tx_count_10m: int = Field(..., ge=0, le=10_000)
    tx_count_24h: int = Field(..., ge=0, le=100_000)
    seconds_since_last_tx: float = Field(..., ge=0.0, le=100_000_000.0)
    account_age_days: float = Field(..., ge=0.0, le=50_000.0)
    is_new_device: int = Field(default=0, ge=0, le=1)
    is_geo_jump: int = Field(default=0, ge=0, le=1)
    traffic_mode: Literal["live", "sim_normal", "sim_zero_day", "sim_drift"] = Field(default="live")
    location: str = Field(default="UNKNOWN", min_length=1, max_length=64)
    use_persistent_history: bool = Field(default=False)
    late_event_policy: Literal["reject", "quarantine"] = Field(default="reject")

    @field_validator("timestamp", mode="before")
    @classmethod
    def reject_numeric_or_bool_timestamp(cls, v: Any) -> Any:
        if isinstance(v, (bool, int, float)):
            raise ValueError("timestamp must be a valid ISO-8601 string or datetime, not a numeric or boolean value.")
        return v

    @field_validator(
        "amount",
        "avg_amount_30d",
        "seconds_since_last_tx",
        "account_age_days",
        mode="before",
    )
    @classmethod
    def reject_bool_and_nonfinite_float(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("numeric field must not be a boolean.")
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError("numeric field must be finite (NaN/Infinity rejected).")
        return v

    @field_validator("tx_count_10m", "tx_count_24h", "is_new_device", "is_geo_jump", mode="before")
    @classmethod
    def reject_bool_for_int_fields(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("integer indicator/count field must be an integer, not a boolean.")
        return v

    @field_validator("transaction_id", "account_id", "device_id")
    @classmethod
    def validate_identifiers(cls, v: str, info: Any) -> str:
        return _validate_clean_text(v, field_name=info.field_name)

    @field_validator("location")
    @classmethod
    def validate_location(cls, v: str) -> str:
        return _validate_clean_text(v, field_name="location")

    @field_validator("channel", "merchant_category")
    @classmethod
    def validate_categorical_tokens(cls, v: str, info: Any) -> str:
        _validate_clean_text(v, field_name=info.field_name)
        if not _CATEGORY_TOKEN_RE.fullmatch(v):
            raise ValueError(
                f"{info.field_name} contains unsupported characters or formatting."
            )
        return v

    @field_validator("ip_country")
    @classmethod
    def uppercase_country(cls, v: str) -> str:
        _validate_clean_text(v, field_name="ip_country")
        upper = v.upper()
        if not _COUNTRY_ALPHA2_RE.fullmatch(upper):
            raise ValueError("ip_country must be a 2-letter alphabetic country code (ISO alpha-2 format).")
        return upper


def validate_transaction_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate raw Python transaction dict against TransactionRequest while preserving internal history keys."""
    if not isinstance(payload, dict):
        raise ValueError("Transaction payload must be a dictionary.")
    preserved_internal = {k: payload[k] for k in _INTERNAL_CONTEXT_KEYS if k in payload}
    candidate = {k: v for k, v in payload.items() if k not in _INTERNAL_CONTEXT_KEYS}
    try:
        validated = TransactionRequest.model_validate(candidate).model_dump()
    except ValidationError as exc:
        raise ValueError(f"Invalid transaction payload: {exc}") from exc
    validated.update(preserved_internal)
    return validated


class BatchScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[TransactionRequest] = Field(..., min_length=1, max_length=500)


class LayerScores(BaseModel):
    xgb_probability: float
    xgb_threshold: float
    xgb_risk_category: Literal["LOW", "MEDIUM", "HIGH"]
    xgb_flagged: bool
    iso_anomaly_score: float
    iso_threshold: float
    iso_flagged: bool
    layer_disagreement: bool


class ShapDriver(BaseModel):
    feature: str
    feature_value: float
    shap_impact: float
    direction: Literal["INCREASES_RISK", "DECREASES_RISK"]


class ScoreResponse(BaseModel):
    transaction_id: str
    decision: Literal["APPROVE", "STEP_UP_AUTH", "MANUAL_REVIEW", "HARD_BLOCK"]
    quadrant: Literal[
        "HIGH_XGB_HIGH_ISO",
        "HIGH_XGB_LOW_ISO",
        "LOW_XGB_HIGH_ISO",
        "LOW_XGB_LOW_ISO",
    ]
    reason_summary: str
    scores: LayerScores
    top_risk_drivers: list[ShapDriver]
    model_version: str
    policy_version: str = "C_original_four_quadrant:v1.0"
    threshold_config_version: str = "thresholds-yaml-v1"
    shadow_decision: str | None = None
    shadow_model_version: str | None = None
    idempotency_replayed: bool = False
    context_indicators: dict[str, float] = Field(default_factory=dict)
    action_expected_costs: dict[str, float] = Field(default_factory=dict)
    latency_ms: float
    traffic_mode: str = "live"
    scored_at: datetime


class BatchScoreResponse(BaseModel):
    count: int
    results: list[ScoreResponse]


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    db_connected: bool
    history_store_ready: bool = True
    active_model_version: str | None = None
    active_policy_version: str | None = None


class RecentPredictionItem(BaseModel):
    transaction_id: str
    account_id: str
    timestamp: datetime
    amount: float
    channel: str
    merchant_category: str
    xgb_probability: float
    xgb_risk_category: str
    iso_anomaly_score: float
    xgb_flagged: bool
    iso_flagged: bool
    layer_disagreement: bool
    quadrant: str
    decision: str
    reason_summary: str
    top_risk_drivers: list[ShapDriver]
    model_version: str
    policy_version: str = "C_original_four_quadrant:v1.0"
    threshold_config_version: str = "thresholds-yaml-v1"
    shadow_decision: str | None = None
    latency_ms: float
    traffic_mode: str
    scored_at: datetime


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    transaction_id: str = Field(..., min_length=1, max_length=64)
    verified_status: Literal[
        "CONFIRMED_FRAUD",
        "CONFIRMED_LEGIT",
        "PENDING_INVESTIGATION",
        "UNDER_INVESTIGATION",
        "UNKNOWN",
    ]
    notes: str = Field(default="", max_length=500)
    submitted_by: str = Field(default="analyst", max_length=64)
    outcome_source: str = Field(default="analyst_review", max_length=64)
    intervention_outcome: str = Field(default="NOT_APPLICABLE", max_length=64)


class FeedbackResponse(BaseModel):
    id: int
    transaction_id: str
    feedback_version: int = 1
    verified_status: str
    outcome_source: str = "analyst_review"
    intervention_outcome: str = "NOT_APPLICABLE"
    notes: str
    submitted_by: str
    supersedes_feedback_id: int | None = None
    created_at: datetime


class TransactionDetailResponse(BaseModel):
    prediction: RecentPredictionItem
    features: dict[str, Any]
    feedback: list[FeedbackResponse]


class DriftStatusResponse(BaseModel):
    checked_at: datetime | None = None
    window_size: int = 0
    status: Literal[
        "HEALTHY",
        "INSUFFICIENT_DATA",
        "DATA_DRIFT_DETECTED",
        "DISAGREEMENT_ALERT",
        "INVESTIGATION_REQUIRED",
        "PERFORMANCE_DEGRADED",
        "RETRAIN_RECOMMENDED",
        "WARNING",
        "RETRAIN_REQUIRED",
    ]
    dataset_drift_detected: bool = False
    drifted_features_count: int = 0
    total_monitored_features: int = 0
    drifted_features_share: float = 0.0
    drifted_features: list[str] = Field(default_factory=list)
    layer_disagreement_rate: float = 0.0
    data_quality: dict[str, Any] = Field(default_factory=dict)
    quadrant_breakdown: dict[str, Any] = Field(default_factory=dict)
    verified_performance: dict[str, Any] = Field(default_factory=dict)
    retraining_recommendation: dict[str, Any] = Field(default_factory=dict)
    alert_sync: dict[str, Any] = Field(default_factory=dict)
    window_fingerprint: str | None = None
    is_independent_window: bool = True
    window_metadata: dict[str, Any] = Field(default_factory=dict)
    report_html_path: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class ThresholdUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    xgb_threshold: float | None = Field(default=None, ge=0.01, le=0.99)
    iso_threshold: float | None = Field(default=None, ge=0.01, le=0.99)
    manual_review_ratio: float | None = Field(default=None, ge=0.1, le=0.99)


class PolicyUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy_name: str = Field(..., min_length=1, max_length=64)
    shadow_policy_name: str | None = Field(default=None, max_length=64)


class AlertAckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actor: str = Field(default="analyst", max_length=64)


class ModelPromoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_version: str = Field(..., min_length=1, max_length=64)
    approval_reason: str = Field(default="explicit_api_promotion", max_length=256)


class ModelRollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_version: str | None = Field(default=None, max_length=64)
    reason: str = Field(default="explicit_api_rollback", max_length=256)


class ShadowChallengerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    challenger_version: str | None = Field(default=None, max_length=64)


class SimulateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["normal", "zero_day", "drift"] = "normal"
    count: int = Field(default=60, ge=1, le=300)
