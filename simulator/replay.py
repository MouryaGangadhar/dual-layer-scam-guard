"""CLI & importable Chaos Traffic Simulator sending waves to FastAPI."""

from __future__ import annotations

import argparse
from collections import Counter
from typing import Any

import requests

from scam_guard.config import get_settings
from scam_guard.simulation import generate_simulation_batch


def replay_mode(
    mode: str,
    count: int = 60,
    api_base_url: str | None = None,
    seed: int | None = None,
    use_persistent_history: bool = False,
) -> dict[str, Any]:
    """Send a synthetic traffic wave to POST /v1/score and summarize decisions."""
    base_url = (api_base_url or get_settings().api_base_url).rstrip("/")
    events = generate_simulation_batch(mode=mode, count=count, seed=seed)

    decisions: Counter[str] = Counter()
    quadrants: Counter[str] = Counter()
    disagreements = 0
    latencies: list[float] = []

    with requests.Session() as session:
        for payload in events:
            if use_persistent_history:
                payload = {**payload, "use_persistent_history": True}
            resp = session.post(f"{base_url}/v1/score", json=payload, timeout=15)
            resp.raise_for_status()
            body = resp.json()
            decisions[body["decision"]] += 1
            quadrants[body["quadrant"]] += 1
            if body["scores"]["layer_disagreement"]:
                disagreements += 1
            latencies.append(float(body["latency_ms"]))

    return {
        "mode": mode,
        "sent": len(events),
        "decisions": dict(decisions),
        "quadrants": dict(quadrants),
        "layer_disagreement_count": disagreements,
        "layer_disagreement_rate": round(disagreements / max(len(events), 1), 4),
        "avg_latency_ms": round(sum(latencies) / max(len(latencies), 1), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay simulated traffic waves against FastAPI.")
    parser.add_argument("--mode", choices=["normal", "zero_day", "drift"], required=True)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--api-url", type=str, default=None)
    parser.add_argument("--trigger-drift", action="store_true", help="Run drift check after replay.")
    args = parser.parse_args()

    summary = replay_mode(mode=args.mode, count=args.count, api_base_url=args.api_url)
    print(f"\n=== Simulator Wave Summary ({args.mode}) ===")
    print(f"Sent: {summary['sent']} | Avg Latency: {summary['avg_latency_ms']} ms")
    print(f"Decisions: {summary['decisions']}")
    print(f"Quadrants: {summary['quadrants']}")
    print(
        f"Layer Disagreements: {summary['layer_disagreement_count']} "
        f"({summary['layer_disagreement_rate']:.2%})"
    )

    if args.trigger_drift:
        base_url = (args.api_url or get_settings().api_base_url).rstrip("/")
        d_resp = requests.post(f"{base_url}/v1/monitoring/drift/run", timeout=60)
        d_resp.raise_for_status()
        drift = d_resp.json()
        print("\n=== Post-Wave Drift Check ===")
        print(
            f"Status: {drift['status']} | Dataset Drift Detected: {drift['dataset_drift_detected']} | "
            f"Drifted Features ({drift['drifted_features_count']}/{drift['total_monitored_features']}): "
            f"{drift['drifted_features']} | Window Disagreement Rate: {drift['layer_disagreement_rate']:.2%}"
        )


if __name__ == "__main__":
    main()
