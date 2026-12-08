"""Generate and verify SHA-256 integrity manifests for all protected files before and after Phase 7F."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

PROTECTED_GLOBS: tuple[str, ...] = (
    "artifacts/*.joblib",
    "artifacts/*.json",
    "artifacts/*.png",
    "artifacts/benchmarks/**/*",
    "artifacts/experiments/**/*",
    "data/scam_guard.db",
    "data/scam_guard_v7e.db",
    "data/raw/transactions.parquet",
    "data/raw/paysim/*.csv",
    "data/raw/baf/*.csv",
    "reports/phase7a/*",
    "reports/phase7b/*",
    "reports/phase7c/*",
    "reports/phase7d/*",
    "reports/phase7e/*",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_protected_files() -> list[Path]:
    seen: set[Path] = set()
    files: list[Path] = []
    for pattern in PROTECTED_GLOBS:
        for p in sorted(ROOT.glob(pattern)):
            if p.is_file() and p not in seen:
                seen.add(p)
                files.append(p)
    return sorted(files, key=lambda x: str(x.relative_to(ROOT)))


def run_manifest(mode: str) -> dict[str, Any]:
    out_dir = ROOT / "reports" / "phase7f"
    out_dir.mkdir(parents=True, exist_ok=True)
    before_path = out_dir / "integrity_before.json"
    after_path = out_dir / "integrity_after.json"

    records: dict[str, dict[str, Any]] = {}
    for p in collect_protected_files():
        rel = p.relative_to(ROOT).as_posix()
        records[rel] = {
            "size_bytes": p.stat().st_size,
            "sha256": _sha256(p),
        }

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "file_count": len(records),
        "files": records,
    }

    if mode == "before":
        before_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps({"mode": "before", "hashed_files": len(records)}, indent=2))
        return payload

    if not before_path.exists():
        raise FileNotFoundError(f"Missing baseline manifest: {before_path}")
    before = json.loads(before_path.read_text(encoding="utf-8"))

    mismatches: list[str] = []
    for rel, meta in before["files"].items():
        cur = records.get(rel)
        if cur is None:
            mismatches.append(f"MISSING: {rel}")
        elif cur["sha256"] != meta["sha256"] or cur["size_bytes"] != meta["size_bytes"]:
            mismatches.append(f"MODIFIED: {rel}")

    payload["mismatches"] = mismatches
    payload["all_protected_files_intact"] = len(mismatches) == 0
    after_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"mode": "after", "checked_files": len(before["files"]), "mismatches": mismatches, "all_protected_files_intact": len(mismatches) == 0}, indent=2))
    if mismatches:
        raise SystemExit(1)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Phase 7F protected file SHA-256 manifests.")
    parser.add_argument("--mode", choices=["before", "after"], required=True)
    args = parser.parse_args()
    run_manifest(args.mode)


if __name__ == "__main__":
    main()
