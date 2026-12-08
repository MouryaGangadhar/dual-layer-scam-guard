"""SQLAlchemy 2.0 durable database models, SQLite WAL/FK pragmas, and retryable transactions."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Callable, Generator, TypeVar

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    event,
    inspect,
    text,
)
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from scam_guard.config import get_settings

T = TypeVar("T")


class DatabaseUnavailableError(RuntimeError):
    """Raised when durable transaction persistence fails after bounded retries."""


class Base(DeclarativeBase):
    """SQLAlchemy ORM declarative base."""


class TransactionRecord(Base):
    """Canonical transaction submission ledger with unique transaction_id & payload hash."""

    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    account_id: Mapped[str] = mapped_column(String(64), index=True)
    event_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    processing_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    payload_hash: Mapped[str] = mapped_column(String(64), index=True)
    amount: Mapped[float] = mapped_column(Float)
    channel: Mapped[str] = mapped_column(String(32))
    merchant_category: Mapped[str] = mapped_column(String(32))
    device_id: Mapped[str] = mapped_column(String(64))
    ip_country: Mapped[str] = mapped_column(String(16))
    location: Mapped[str] = mapped_column(String(32), default="UNKNOWN")
    traffic_mode: Mapped[str] = mapped_column(String(32), default="live")


class PredictionLog(Base):
    """Persisted scored transaction features, dual-layer outputs, and versioned decision."""

    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    account_id: Mapped[str] = mapped_column(String(64), index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=False), index=True)
    event_timestamp: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    processing_timestamp: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    payload_hash: Mapped[str] = mapped_column(String(64), default="")
    feature_schema_version: Mapped[str] = mapped_column(String(32), default="v1.0")
    policy_version: Mapped[str] = mapped_column(String(32), default="C_original_four_quadrant:v1")
    threshold_config_version: Mapped[str] = mapped_column(String(32), default="default-v1")

    amount: Mapped[float] = mapped_column(Float)
    channel: Mapped[str] = mapped_column(String(32), index=True)
    merchant_category: Mapped[str] = mapped_column(String(32), index=True)
    device_id: Mapped[str] = mapped_column(String(64))
    ip_country: Mapped[str] = mapped_column(String(16))
    avg_amount_30d: Mapped[float] = mapped_column(Float)
    tx_count_10m: Mapped[int] = mapped_column(Integer)
    tx_count_24h: Mapped[int] = mapped_column(Integer)
    seconds_since_last_tx: Mapped[float] = mapped_column(Float)
    account_age_days: Mapped[float] = mapped_column(Float)
    is_new_device: Mapped[int] = mapped_column(Integer)
    is_geo_jump: Mapped[int] = mapped_column(Integer)

    xgb_probability: Mapped[float] = mapped_column(Float)
    xgb_risk_category: Mapped[str] = mapped_column(String(16))
    iso_anomaly_score: Mapped[float] = mapped_column(Float)
    fusion_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    xgb_flagged: Mapped[bool] = mapped_column(Boolean)
    iso_flagged: Mapped[bool] = mapped_column(Boolean)
    layer_disagreement: Mapped[bool] = mapped_column(Boolean, index=True)
    quadrant: Mapped[str] = mapped_column(String(32), index=True)
    decision: Mapped[str] = mapped_column(String(32), index=True)
    shadow_decision: Mapped[str | None] = mapped_column(String(32), nullable=True)
    reason_summary: Mapped[str] = mapped_column(Text)
    top_risk_drivers_json: Mapped[str] = mapped_column(Text)
    action_expected_costs_json: Mapped[str] = mapped_column(Text, default="{}")
    context_indicators_json: Mapped[str] = mapped_column(Text, default="{}")
    model_version: Mapped[str] = mapped_column(String(32))
    latency_ms: Mapped[float] = mapped_column(Float)
    traffic_mode: Mapped[str] = mapped_column(String(32), default="live")
    scored_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )


class AccountStateRecord(Base):
    """Per-account chronological boundary state for atomic ordering and age tracking."""

    __tablename__ = "account_state"

    account_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    account_open_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    last_event_timestamp: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_country: Mapped[str | None] = mapped_column(String(16), nullable=True)
    last_location: Mapped[str | None] = mapped_column(String(32), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class TransactionHistoryRecord(Base):
    """Persistent chronological transaction history (explicitly separating attempted vs completed)."""

    __tablename__ = "transaction_history"
    __table_args__ = (
        Index("ix_tx_history_acct_ts", "account_id", "event_timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("transactions.transaction_id", ondelete="CASCADE"),
        unique=True,
        index=True,
    )
    account_id: Mapped[str] = mapped_column(String(64), index=True)
    event_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    amount: Mapped[float] = mapped_column(Float)
    device_id: Mapped[str] = mapped_column(String(64))
    ip_country: Mapped[str] = mapped_column(String(16))
    location: Mapped[str] = mapped_column(String(32), default="UNKNOWN")
    decision_outcome: Mapped[str] = mapped_column(String(32), default="APPROVE")
    is_completed_payment: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class FeedbackRecord(Base):
    """Append-only versioned feedback ledger (never overwrites prior investigation events)."""

    __tablename__ = "feedback_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("prediction_logs.transaction_id", ondelete="CASCADE"),
        index=True,
    )
    feedback_version: Mapped[int] = mapped_column(Integer, default=1)
    verified_status: Mapped[str] = mapped_column(String(32), index=True)
    label_status: Mapped[str] = mapped_column(String(32), default="VERIFIED")
    outcome_source: Mapped[str] = mapped_column(String(64), default="ops_analyst")
    intervention_outcome: Mapped[str] = mapped_column(String(64), default="NOT_APPLICABLE")
    notes: Mapped[str] = mapped_column(Text, default="")
    submitted_by: Mapped[str] = mapped_column(String(64), default="analyst")
    supersedes_feedback_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    event_timestamp: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )


class DriftReportRecord(Base):
    """Persisted covariate drift, data quality, disagreement, and verified-performance monitoring run."""

    __tablename__ = "drift_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    checked_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )
    window_size: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(32), index=True)
    seven_state_status: Mapped[str] = mapped_column(String(32), default="HEALTHY", index=True)
    reference_version: Mapped[str] = mapped_column(String(32), default="month5-ref-v1")
    dataset_drift_detected: Mapped[bool] = mapped_column(Boolean)
    drifted_features_count: Mapped[int] = mapped_column(Integer)
    total_monitored_features: Mapped[int] = mapped_column(Integer)
    drifted_features_share: Mapped[float] = mapped_column(Float)
    drifted_features_json: Mapped[str] = mapped_column(Text)
    layer_disagreement_rate: Mapped[float] = mapped_column(Float)
    window_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    min_prediction_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_prediction_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    min_scored_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    max_scored_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    new_rows_count: Mapped[int] = mapped_column(Integer, default=0)
    is_independent_window: Mapped[bool] = mapped_column(Boolean, default=True)
    report_html_path: Mapped[str] = mapped_column(Text, default="")
    details_json: Mapped[str] = mapped_column(Text, default="{}")
    signals_json: Mapped[str] = mapped_column(Text, default="{}")
    data_quality_json: Mapped[str] = mapped_column(Text, default="{}")
    disagreement_metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    verified_perf_json: Mapped[str] = mapped_column(Text, default="{}")
    retraining_recommendation_json: Mapped[str] = mapped_column(Text, default="{}")


class MonitoringAlertRecord(Base):
    """Persistent alert lifecycle table with deduplication, cooldown, and recovery."""

    __tablename__ = "monitoring_alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_key: Mapped[str] = mapped_column(String(128), index=True)
    alert_type: Mapped[str] = mapped_column(String(64), index=True)
    severity: Mapped[str] = mapped_column(String(16), index=True)
    state: Mapped[str] = mapped_column(String(24), default="OPEN", index=True)
    consecutive_windows: Mapped[int] = mapped_column(Integer, default=1)
    title: Mapped[str] = mapped_column(String(256))
    explanation_json: Mapped[str] = mapped_column(Text)
    first_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    last_observed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    acknowledged_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    cooldown_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ModelRegistryRecord(Base):
    """Metadata registry for trained model versions."""

    __tablename__ = "model_registry"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version: Mapped[str] = mapped_column(String(32), index=True)
    trained_at: Mapped[str] = mapped_column(String(64))
    dataset_type: Mapped[str] = mapped_column(String(32))
    feature_schema_version: Mapped[str] = mapped_column(String(32), default="v1.0")
    xgb_threshold: Mapped[float] = mapped_column(Float)
    iso_threshold: Mapped[float] = mapped_column(Float)
    selected_anomaly_variant: Mapped[str] = mapped_column(String(64))
    metrics_json: Mapped[str] = mapped_column(Text)
    dependency_info_json: Mapped[str] = mapped_column(Text, default="{}")
    registered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )


class PolicyMetadataRecord(Base):
    """Versioned decision policy configuration history."""

    __tablename__ = "policy_registry"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    policy_name: Mapped[str] = mapped_column(String(64), index=True)
    policy_version: Mapped[str] = mapped_column(String(32))
    threshold_config_version: Mapped[str] = mapped_column(String(32))
    config_json: Mapped[str] = mapped_column(Text)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class AdminAuditEventRecord(Base):
    """Audit trail for administrative policy, threshold, and alert actions (never logs secrets)."""

    __tablename__ = "admin_audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_type: Mapped[str] = mapped_column(String(64), index=True)
    actor: Mapped[str] = mapped_column(String(64), default="admin")
    details_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True
    )


_ENGINE_CACHE: dict[str, Any] = {}


def _configure_sqlite_connection(dbapi_conn: Any, _connection_record: Any) -> None:
    if isinstance(dbapi_conn, sqlite3.Connection):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.execute("PRAGMA busy_timeout=5000;")
        try:
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
        except sqlite3.OperationalError:
            pass
        cursor.close()


def get_engine(database_url: str | None = None):
    """Create or retrieve cached SQLAlchemy Engine for SQLite or PostgreSQL."""
    url = database_url or get_settings().resolved_database_url
    if url not in _ENGINE_CACHE:
        connect_args = (
            {"check_same_thread": False, "timeout": 5.0}
            if url.startswith("sqlite")
            else {}
        )
        engine = create_engine(
            url,
            connect_args=connect_args,
            pool_pre_ping=True,
            future=True,
        )
        if url.startswith("sqlite"):
            event.listen(engine, "connect", _configure_sqlite_connection)
        _ENGINE_CACHE[url] = engine
    return _ENGINE_CACHE[url]


def dispose_engines() -> None:
    """Dispose all cached SQLAlchemy engines cleanly (useful for shutdown and test cleanup)."""
    for eng in _ENGINE_CACHE.values():
        eng.dispose()
    _ENGINE_CACHE.clear()


def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    engine = get_engine(database_url)
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def migrate_db_schema(engine: Any) -> list[str]:
    """Non-destructive, idempotent schema migration for existing drift_reports tables."""
    inspector = inspect(engine)
    if "drift_reports" not in inspector.get_table_names():
        return []

    existing_cols = {col["name"] for col in inspector.get_columns("drift_reports")}
    # Note: legacy rows receive NULL window_fingerprint and is_independent_window=0
    # so un-fingerprinted historical rows are never assumed to represent independent windows.
    migrations = [
        ("window_fingerprint", "VARCHAR(64)"),
        ("min_prediction_id", "INTEGER"),
        ("max_prediction_id", "INTEGER"),
        ("min_scored_at", "DATETIME"),
        ("max_scored_at", "DATETIME"),
        ("new_rows_count", "INTEGER DEFAULT 0 NOT NULL"),
        ("is_independent_window", "BOOLEAN DEFAULT 0 NOT NULL"),
    ]
    applied: list[str] = []
    with engine.begin() as conn:
        for col_name, col_ddl in migrations:
            if col_name not in existing_cols:
                conn.execute(text(f"ALTER TABLE drift_reports ADD COLUMN {col_name} {col_ddl}"))
                applied.append(col_name)
        if "window_fingerprint" in applied or "window_fingerprint" in existing_cols:
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_drift_reports_window_fingerprint "
                    "ON drift_reports (window_fingerprint)"
                )
            )
    return applied


def init_db(database_url: str | None = None) -> None:
    """Create database tables if they do not exist and run non-destructive migrations."""
    engine = get_engine(database_url)
    Base.metadata.create_all(bind=engine)
    migrate_db_schema(engine)


@contextmanager
def get_session(database_url: str | None = None) -> Generator[Session, None, None]:
    factory = get_session_factory(database_url)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def run_with_db_retry(
    operation: Callable[[], T],
    max_retries: int = 4,
    base_delay_sec: float = 0.05,
) -> T:
    """Execute a DB operation with bounded exponential backoff on transient SQLite lock errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return operation()
        except OperationalError as exc:
            last_exc = exc
            msg = str(exc).lower()
            if "locked" in msg or "busy" in msg:
                time.sleep(base_delay_sec * (2 ** attempt))
                continue
            raise DatabaseUnavailableError(f"Database operational failure: {exc}") from exc
        except sqlite3.OperationalError as exc:
            last_exc = exc
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                time.sleep(base_delay_sec * (2 ** attempt))
                continue
            raise DatabaseUnavailableError(f"SQLite operational failure: {exc}") from exc
    raise DatabaseUnavailableError(
        f"Database remained locked or unavailable after {max_retries} attempts: {last_exc}"
    )


def register_model_metadata(
    metadata: dict[str, Any],
    eval_report: dict[str, Any],
    database_url: str | None = None,
) -> None:
    """Record active model metadata into model_registry if not already registered."""
    with get_session(database_url) as session:
        existing = (
            session.query(ModelRegistryRecord)
            .filter(
                ModelRegistryRecord.model_version == metadata["model_version"],
                ModelRegistryRecord.trained_at == metadata["trained_at"],
            )
            .first()
        )
        if existing is None:
            session.add(
                ModelRegistryRecord(
                    model_version=str(metadata["model_version"]),
                    trained_at=str(metadata["trained_at"]),
                    dataset_type=str(metadata.get("dataset_type", "synthetic_upi")),
                    feature_schema_version=str(metadata.get("feature_schema_version", "v1.0")),
                    xgb_threshold=float(metadata["xgb_threshold"]),
                    iso_threshold=float(metadata["iso_threshold"]),
                    selected_anomaly_variant=str(metadata.get("selected_anomaly_variant", "with_pca")),
                    metrics_json=json.dumps(eval_report.get("hybrid_fusion", {}).get("test", {})),
                )
            )
