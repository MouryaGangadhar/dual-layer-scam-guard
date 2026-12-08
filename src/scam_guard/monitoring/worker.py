"""Scheduled polling worker for continuous drift and disagreement monitoring with graceful shutdown."""

from __future__ import annotations

import logging
import signal
import threading

from scam_guard.config import get_settings
from scam_guard.monitoring.db import dispose_engines, init_db
from scam_guard.monitoring.drift_job import run_drift_analysis

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("scam_guard.worker")

_STOP_EVENT = threading.Event()


def _handle_shutdown(signum: int, _frame: object) -> None:
    logger.info("Received signal %s; initiating graceful worker shutdown...", signum)
    _STOP_EVENT.set()


def main() -> None:
    signal.signal(signal.SIGINT, _handle_shutdown)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_shutdown)

    settings = get_settings()
    init_db()
    poll_sec = max(1, int(settings.drift_poll_seconds))
    logger.info("Starting drift monitoring worker (poll_seconds=%s)...", poll_sec)

    while not _STOP_EVENT.is_set():
        try:
            report = run_drift_analysis()
            logger.info(
                "Drift check complete: status=%s window=%s drifted=%s/%s disagreement=%.3f",
                report["status"],
                report["window_size"],
                report["drifted_features_count"],
                report["total_monitored_features"],
                report["layer_disagreement_rate"],
            )
        except Exception as exc:
            logger.exception("Drift worker iteration failed: %s", exc)
        _STOP_EVENT.wait(timeout=poll_sec)

    dispose_engines()
    logger.info("Drift monitoring worker stopped cleanly.")


if __name__ == "__main__":
    main()
