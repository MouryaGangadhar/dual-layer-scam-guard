"""Command-line interface for Dual-Layer Scam & Drift Guard model lifecycle management."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scam_guard.lifecycle.registry import ModelLifecycleManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Model Registry & Champion-Challenger Lifecycle CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Bootstrap immutable champion bundle v1.0.0 from trained artifacts.")
    sub.add_parser("list", help="List all registered models and active champion/challenger.")
    sub.add_parser("active", help="Display currently active champion model and policy.")

    p_insp = sub.add_parser("inspect", help="Inspect full manifest & metadata for a model version.")
    p_insp.add_argument("version", type=str)

    p_reg = sub.add_parser("register", help="Register a validated immutable candidate bundle directory.")
    p_reg.add_argument("bundle_dir", type=Path)
    p_reg.add_argument("--actor", type=str, default="cli_admin")

    p_cmp = sub.add_parser("compare", help="Compare a candidate version against the active champion.")
    p_cmp.add_argument("candidate_version", type=str)

    p_prom = sub.add_parser("promote", help="Explicitly promote a validated candidate to active champion.")
    p_prom.add_argument("candidate_version", type=str)
    p_prom.add_argument("--actor", type=str, default="cli_admin")
    p_prom.add_argument("--reason", type=str, default="explicit_cli_promotion")

    p_rb = sub.add_parser("rollback", help="Roll back active champion to previous version.")
    p_rb.add_argument("--target", type=str, default=None)
    p_rb.add_argument("--actor", type=str, default="cli_admin")
    p_rb.add_argument("--reason", type=str, default="cli_rollback")

    args = parser.parse_args()
    mgr = ModelLifecycleManager()

    if args.command == "init":
        print(json.dumps(mgr.ensure_initialized(), indent=2))
    elif args.command == "list":
        print(json.dumps(mgr.list_models(), indent=2))
    elif args.command == "active":
        print(json.dumps(mgr.active_status(), indent=2))
    elif args.command == "inspect":
        print(json.dumps(mgr.inspect_model(args.version), indent=2))
    elif args.command == "register":
        print(json.dumps(mgr.register_candidate(args.bundle_dir, actor=args.actor), indent=2))
    elif args.command == "compare":
        print(json.dumps(mgr.compare_with_champion(args.candidate_version), indent=2))
    elif args.command == "promote":
        print(json.dumps(mgr.promote_candidate(args.candidate_version, actor=args.actor, approval_reason=args.reason), indent=2))
    elif args.command == "rollback":
        print(json.dumps(mgr.rollback_to_previous(actor=args.actor, reason=args.reason, target_version=args.target), indent=2))


if __name__ == "__main__":
    main()
