"""Persistent monitoring alert lifecycle with deduplication, cooldown, and recovery."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from scam_guard.monitoring.db import AdminAuditEventRecord, MonitoringAlertRecord, get_session


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def sync_monitoring_alerts(
    active_signals: dict[str, dict[str, Any]],
    cooldown_minutes: int = 15,
    database_url: str | None = None,
    advance_window_counter: bool = True,
) -> dict[str, Any]:
    """Create, deduplicate, suppress, or resolve persistent monitoring alerts.

    Note: `advance_window_counter` separates observation-window independence from
    notification cooldown. Identical or non-qualifying overlapping checks do not
    increment `consecutive_windows`.
    """
    now = datetime.now(timezone.utc)
    created_ids: list[int] = []
    updated_ids: list[int] = []
    suppressed_ids: list[int] = []
    resolved_ids: list[int] = []

    with get_session(database_url) as session:
        open_alerts = (
            session.query(MonitoringAlertRecord)
            .filter(MonitoringAlertRecord.state.in_(["OPEN", "ACKNOWLEDGED"]))
            .all()
        )
        by_key = {a.alert_key: a for a in open_alerts}

        # 1. Process currently firing signals
        for alert_key, sig in active_signals.items():
            if not sig.get("triggered", False):
                continue
            existing = by_key.get(alert_key)
            if existing is not None:
                if advance_window_counter:
                    existing.consecutive_windows += 1
                existing.last_observed_at = now
                cd_until = _ensure_utc(existing.cooldown_until)
                if cd_until is not None and now < cd_until:
                    suppressed_ids.append(existing.id)
                else:
                    existing.severity = str(sig.get("severity", existing.severity))
                    existing.explanation_json = json.dumps(sig.get("explanation", {}))
                    existing.cooldown_until = now + timedelta(minutes=cooldown_minutes)
                    updated_ids.append(existing.id)
            else:
                new_alert = MonitoringAlertRecord(
                    alert_key=alert_key,
                    alert_type=str(sig.get("alert_type", alert_key)),
                    severity=str(sig.get("severity", "WARNING")),
                    state="OPEN",
                    consecutive_windows=1,
                    title=str(sig.get("title", alert_key)),
                    explanation_json=json.dumps(sig.get("explanation", {})),
                    first_seen_at=now,
                    last_observed_at=now,
                    cooldown_until=now + timedelta(minutes=cooldown_minutes),
                )
                session.add(new_alert)
                session.flush()
                created_ids.append(new_alert.id)

        # 2. Recovery detection: resolve alerts whose condition is no longer triggered
        for key, alert in by_key.items():
            sig = active_signals.get(key)
            if sig is None or not sig.get("triggered", False):
                alert.state = "RESOLVED"
                alert.resolved_at = now
                resolved_ids.append(alert.id)

    return {
        "created_alert_ids": created_ids,
        "updated_alert_ids": updated_ids,
        "suppressed_alert_ids": suppressed_ids,
        "resolved_alert_ids": resolved_ids,
    }


def acknowledge_alert(
    alert_id: int,
    actor: str = "admin",
    database_url: str | None = None,
) -> dict[str, Any] | None:
    """Acknowledge an open alert and record an administrative audit event."""
    now = datetime.now(timezone.utc)
    with get_session(database_url) as session:
        rec = session.query(MonitoringAlertRecord).filter(MonitoringAlertRecord.id == alert_id).first()
        if rec is None:
            return None
        rec.state = "ACKNOWLEDGED"
        rec.acknowledged_at = now
        rec.acknowledged_by = actor
        session.add(
            AdminAuditEventRecord(
                event_type="ALERT_ACKNOWLEDGED",
                actor=actor,
                details_json=json.dumps({"alert_id": alert_id, "alert_key": rec.alert_key}),
            )
        )
        return {
            "id": rec.id,
            "alert_key": rec.alert_key,
            "state": rec.state,
            "acknowledged_at": now.isoformat(),
            "acknowledged_by": actor,
        }


def list_alerts(
    state: str | None = None,
    limit: int = 50,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    with get_session(database_url) as session:
        q = session.query(MonitoringAlertRecord)
        if state:
            q = q.filter(MonitoringAlertRecord.state == state)
        rows = q.order_by(MonitoringAlertRecord.id.desc()).limit(limit).all()
        return [
            {
                "id": r.id,
                "alert_key": r.alert_key,
                "alert_type": r.alert_type,
                "severity": r.severity,
                "state": r.state,
                "consecutive_windows": r.consecutive_windows,
                "title": r.title,
                "explanation": json.loads(r.explanation_json),
                "first_seen_at": r.first_seen_at.isoformat(),
                "last_observed_at": r.last_observed_at.isoformat(),
                "acknowledged_at": r.acknowledged_at.isoformat() if r.acknowledged_at else None,
                "resolved_at": r.resolved_at.isoformat() if r.resolved_at else None,
            }
            for r in rows
        ]
