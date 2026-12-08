"""Configurable customer transaction history stores (InMemory demo + persistent SQLite).

Note:
- InMemoryHistoryStore is preserved for non-durable standalone simulation.
- SQLiteTransactionHistoryStore provides persistent chronological rolling-window retrieval
  and atomic session integration for single-node SQLite/PostgreSQL deployments.
- For multi-worker deployments, SQLiteTransactionHistoryStore relies on database-level
  transaction locks (BEGIN IMMEDIATE / busy_timeout) and unique constraints rather than
  in-process Python locks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Deque

from sqlalchemy import text
from sqlalchemy.orm import Session

from scam_guard.monitoring.db import (
    AccountStateRecord,
    TransactionHistoryRecord,
    get_session,
    init_db,
)

COLD_START_DEFAULT_AVG_AMOUNT = 1500.0
COLD_START_SECONDS_CAP = 604800.0


class OutOfOrderEventError(ValueError):
    """Raised when an incoming event precedes the account's latest persisted event under reject policy."""


def normalize_utc_timestamp(ts: datetime | str) -> datetime:
    """Normalize naive or tz-aware datetime/ISO strings deterministically to UTC."""
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _ensure_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


@dataclass(frozen=True)
class HistoricalEvent:
    timestamp: datetime
    amount: float
    device_id: str
    ip_country: str
    location: str = "UNKNOWN"
    is_completed_payment: bool = True


class TransactionHistoryStore(ABC):
    """Abstract interface for rolling customer transaction history lookup."""

    @abstractmethod
    def compute_behavioral_context(
        self,
        account_id: str,
        timestamp: datetime,
        device_id: str,
        ip_country: str,
        default_avg_amount: float = COLD_START_DEFAULT_AVG_AMOUNT,
    ) -> dict[str, float | int]:
        """Return rolling velocity, average spend, device change, and geo jump signals."""

    @abstractmethod
    def record_event(
        self,
        account_id: str,
        timestamp: datetime,
        amount: float,
        device_id: str,
        ip_country: str,
    ) -> None:
        """Persist a processed event into the customer's rolling window."""


class InMemoryHistoryStore(TransactionHistoryStore):
    """Thread-local/single-process in-memory rolling window store (demo only)."""

    def __init__(self, max_events_per_account: int = 200) -> None:
        self._events: dict[str, Deque[HistoricalEvent]] = defaultdict(
            lambda: deque(maxlen=max_events_per_account)
        )

    def compute_behavioral_context(
        self,
        account_id: str,
        timestamp: datetime,
        device_id: str,
        ip_country: str,
        default_avg_amount: float = COLD_START_DEFAULT_AVG_AMOUNT,
    ) -> dict[str, float | int]:
        ts = normalize_utc_timestamp(timestamp)
        history = self._events.get(account_id)
        if not history:
            return {
                "avg_amount_30d": float(default_avg_amount),
                "tx_count_10m": 0,
                "tx_count_24h": 0,
                "seconds_since_last_tx": COLD_START_SECONDS_CAP,
                "is_new_device": 0,
                "is_geo_jump": 0,
                "prior_tx_count_30d": 0,
                "account_age_days": 0.0,
                "is_out_of_order": 0,
            }

        t_10m = ts - timedelta(minutes=10)
        t_24h = ts - timedelta(hours=24)
        t_30d = ts - timedelta(days=30)

        recent_30d = [e for e in history if t_30d <= _ensure_utc(e.timestamp) <= ts and e.is_completed_payment]
        avg_30d = (
            sum(e.amount for e in recent_30d) / len(recent_30d)
            if recent_30d
            else float(default_avg_amount)
        )
        cnt_10m = sum(1 for e in history if t_10m <= _ensure_utc(e.timestamp) <= ts)
        cnt_24h = sum(1 for e in history if t_24h <= _ensure_utc(e.timestamp) <= ts)

        last_event = history[-1]
        delta_sec = max(0.0, min(COLD_START_SECONDS_CAP, (ts - _ensure_utc(last_event.timestamp)).total_seconds()))
        known_devices = {e.device_id for e in history}
        is_new_dev = 0 if device_id in known_devices else 1
        is_geo = 1 if ip_country.upper() != last_event.ip_country.upper() else 0

        return {
            "avg_amount_30d": round(float(avg_30d), 2),
            "tx_count_10m": int(cnt_10m),
            "tx_count_24h": int(cnt_24h),
            "seconds_since_last_tx": round(float(delta_sec), 1),
            "is_new_device": int(is_new_dev),
            "is_geo_jump": int(is_geo),
            "prior_tx_count_30d": len(recent_30d),
            "account_age_days": round(max(0.0, (ts - _ensure_utc(history[0].timestamp)).total_seconds() / 86400.0), 2),
            "is_out_of_order": 0,
        }

    def record_event(
        self,
        account_id: str,
        timestamp: datetime,
        amount: float,
        device_id: str,
        ip_country: str,
    ) -> None:
        self._events[account_id].append(
            HistoricalEvent(
                timestamp=normalize_utc_timestamp(timestamp),
                amount=float(amount),
                device_id=device_id,
                ip_country=ip_country,
            )
        )


class SQLiteTransactionHistoryStore(TransactionHistoryStore):
    """Persistent chronological rolling history store backed by SQLAlchemy (SQLite/PostgreSQL).

    Semantics:
    - Attempted activity (all non-quarantined attempts) contributes to short-term velocity counts
      (tx_count_10m, tx_count_24h, seconds_since_last_tx) so rapid attacker retries are detected.
    - Confirmed/non-blocked activity (is_completed_payment=True) contributes to avg_amount_30d so
      blocked fraud attempts do not corrupt a victim's historical baseline spend.
    """

    def __init__(
        self,
        database_url: str | None = None,
        late_event_policy: str = "reject",
        velocity_scope: str = "attempted",
    ) -> None:
        if late_event_policy not in {"reject", "quarantine"}:
            raise ValueError("late_event_policy must be 'reject' or 'quarantine'.")
        if velocity_scope not in {"attempted", "completed_only"}:
            raise ValueError("velocity_scope must be 'attempted' or 'completed_only'.")
        self.database_url = database_url
        self.late_event_policy = late_event_policy
        self.velocity_scope = velocity_scope

    def ensure_initialized(self) -> None:
        init_db(self.database_url)

    def compute_behavioral_context_in_session(
        self,
        session: Session,
        account_id: str,
        timestamp: datetime | str,
        device_id: str,
        ip_country: str,
        location: str = "UNKNOWN",
        default_avg_amount: float = COLD_START_DEFAULT_AVG_AMOUNT,
    ) -> dict[str, float | int]:
        """Retrieve strictly causal rolling context inside an active atomic DB transaction."""
        ts = normalize_utc_timestamp(timestamp)
        ctry = ip_country.strip().upper()
        loc = location.strip()

        acct_state = session.query(AccountStateRecord).filter(AccountStateRecord.account_id == account_id).first()
        is_out_of_order = 0
        if acct_state is not None and acct_state.last_event_timestamp is not None:
            last_ts = _ensure_utc(acct_state.last_event_timestamp)
            if ts < last_ts:
                if self.late_event_policy == "reject":
                    raise OutOfOrderEventError(
                        f"Out-of-order event for account '{account_id}': "
                        f"event_timestamp={ts.isoformat()} precedes last_event_timestamp={last_ts.isoformat()}."
                    )
                is_out_of_order = 1

        t_30d = ts - timedelta(days=30)
        t_24h = ts - timedelta(hours=24)
        t_10m = ts - timedelta(minutes=10)

        # Query indexed window [t_30d, ts] strictly <= ts; current tx has not been inserted yet
        rows = (
            session.query(TransactionHistoryRecord)
            .filter(
                TransactionHistoryRecord.account_id == account_id,
                TransactionHistoryRecord.event_timestamp <= ts,
            )
            .order_by(TransactionHistoryRecord.event_timestamp.asc(), TransactionHistoryRecord.transaction_id.asc())
            .all()
        )

        if not rows:
            open_ts = _ensure_utc(acct_state.account_open_timestamp) if acct_state is not None else ts
            age_days = max(0.0, (ts - open_ts).total_seconds() / 86400.0)
            return {
                "avg_amount_30d": float(default_avg_amount),
                "tx_count_10m": 0,
                "tx_count_24h": 0,
                "seconds_since_last_tx": COLD_START_SECONDS_CAP,
                "is_new_device": 0,
                "is_geo_jump": 0,
                "prior_tx_count_30d": 0,
                "account_age_days": round(age_days, 2),
                "is_out_of_order": is_out_of_order,
            }

        completed_30d = [
            r for r in rows if _ensure_utc(r.event_timestamp) >= t_30d and r.is_completed_payment
        ]
        avg_30d = (
            round(sum(float(r.amount) for r in completed_30d) / len(completed_30d), 2)
            if completed_30d
            else float(default_avg_amount)
        )

        vel_rows = rows if self.velocity_scope == "attempted" else [r for r in rows if r.is_completed_payment]
        cnt_10m = sum(1 for r in vel_rows if _ensure_utc(r.event_timestamp) >= t_10m)
        cnt_24h = sum(1 for r in vel_rows if _ensure_utc(r.event_timestamp) >= t_24h)

        last_row = vel_rows[-1] if vel_rows else rows[-1]
        last_row_ts = _ensure_utc(last_row.event_timestamp)
        delta_sec = max(0.0, min(COLD_START_SECONDS_CAP, (ts - last_row_ts).total_seconds()))

        seen_devices = {r.device_id for r in rows}
        is_new_dev = 0 if device_id in seen_devices else 1

        last_ctry = str(last_row.ip_country).upper()
        last_loc = str(last_row.location)
        if ctry != last_ctry or (loc != "UNKNOWN" and last_loc != "UNKNOWN" and loc != last_loc and delta_sec < 21600.0):
            is_geo = 1
        else:
            is_geo = 0

        open_ts = _ensure_utc(acct_state.account_open_timestamp) if acct_state is not None else _ensure_utc(rows[0].event_timestamp)
        age_days = max(0.0, (ts - open_ts).total_seconds() / 86400.0)

        return {
            "avg_amount_30d": float(avg_30d),
            "tx_count_10m": int(cnt_10m),
            "tx_count_24h": int(cnt_24h),
            "seconds_since_last_tx": round(float(delta_sec), 1),
            "is_new_device": int(is_new_dev),
            "is_geo_jump": int(is_geo),
            "prior_tx_count_30d": len(completed_30d),
            "account_age_days": round(age_days, 2),
            "is_out_of_order": is_out_of_order,
        }

    def record_event_in_session(
        self,
        session: Session,
        transaction_id: str,
        account_id: str,
        timestamp: datetime | str,
        amount: float,
        device_id: str,
        ip_country: str,
        location: str = "UNKNOWN",
        decision_outcome: str = "APPROVE",
        is_completed_payment: bool | None = None,
        quarantine_late_event: bool = False,
    ) -> None:
        """Persist event into transaction_history and update account_state atomically."""
        ts = normalize_utc_timestamp(timestamp)
        ctry = ip_country.strip().upper()
        loc = location.strip()
        completed = (decision_outcome == "APPROVE") if is_completed_payment is None else bool(is_completed_payment)

        acct_state = session.query(AccountStateRecord).filter(AccountStateRecord.account_id == account_id).first()
        if (
            acct_state is not None
            and acct_state.last_event_timestamp is not None
            and ts < _ensure_utc(acct_state.last_event_timestamp)
            and not quarantine_late_event
            and self.late_event_policy == "reject"
        ):
            raise OutOfOrderEventError(
                f"Out-of-order event for account '{account_id}': "
                f"event_timestamp={ts.isoformat()} precedes last_event_timestamp={_ensure_utc(acct_state.last_event_timestamp).isoformat()}."
            )
        if acct_state is None:
            session.add(
                AccountStateRecord(
                    account_id=account_id,
                    account_open_timestamp=ts,
                    last_event_timestamp=ts,
                    last_country=ctry,
                    last_location=loc,
                )
            )
        elif not quarantine_late_event:
            if acct_state.last_event_timestamp is None or ts >= _ensure_utc(acct_state.last_event_timestamp):
                acct_state.last_event_timestamp = ts
                acct_state.last_country = ctry
                acct_state.last_location = loc
                acct_state.updated_at = datetime.now(timezone.utc)

        if not quarantine_late_event:
            session.add(
                TransactionHistoryRecord(
                    transaction_id=transaction_id,
                    account_id=account_id,
                    event_timestamp=ts,
                    amount=float(amount),
                    device_id=device_id,
                    ip_country=ctry,
                    location=loc,
                    decision_outcome=decision_outcome,
                    is_completed_payment=completed,
                )
            )
        session.flush()

    def compute_behavioral_context(
        self,
        account_id: str,
        timestamp: datetime,
        device_id: str,
        ip_country: str,
        default_avg_amount: float = COLD_START_DEFAULT_AVG_AMOUNT,
    ) -> dict[str, float | int]:
        self.ensure_initialized()
        with get_session(self.database_url) as session:
            return self.compute_behavioral_context_in_session(
                session=session,
                account_id=account_id,
                timestamp=timestamp,
                device_id=device_id,
                ip_country=ip_country,
                default_avg_amount=default_avg_amount,
            )

    def record_event(
        self,
        account_id: str,
        timestamp: datetime,
        amount: float,
        device_id: str,
        ip_country: str,
        transaction_id: str | None = None,
        decision_outcome: str = "APPROVE",
    ) -> None:
        import uuid

        self.ensure_initialized()
        tx_id = transaction_id or f"HIST_{uuid.uuid4().hex[:12].upper()}"
        with get_session(self.database_url) as session:
            if session.bind and session.bind.dialect.name == "sqlite":
                session.execute(text("SELECT 1"))
            self.record_event_in_session(
                session=session,
                transaction_id=tx_id,
                account_id=account_id,
                timestamp=timestamp,
                amount=amount,
                device_id=device_id,
                ip_country=ip_country,
                decision_outcome=decision_outcome,
            )
