"""Verify SHA-256 integrity of all protected files after Phase 7E and initialize versioned dev DB."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scam_guard.config import get_settings
from scam_guard.inference.engine import DualLayerInferenceEngine
from scam_guard.monitoring.db import dispose_engines, init_db, register_model_metadata


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    before_path = ROOT / "reports" / "phase7e" / "integrity_before.json"
    before = json.loads(before_path.read_text(encoding="utf-8"))

    after_files: dict[str, dict[str, object]] = {}
    mismatches: list[str] = []

    for rel, meta in before["files"].items():
        p = ROOT / rel
        if not p.exists():
            mismatches.append(f"MISSING: {rel}")
            after_files[rel] = {"exists": False}
            continue
        digest = _sha256(p)
        size = p.stat().st_size
        after_files[rel] = {"exists": True, "size_bytes": size, "sha256": digest}
        if digest != meta["sha256"] or size != meta["size_bytes"]:
            mismatches.append(f"MODIFIED: {rel}")

    # Initialize separate Phase 7E dev DB cleanly (never touching data/scam_guard.db)
    v7e_db = ROOT / "data" / "scam_guard_v7e.db"
    db_url = f"sqlite:///{v7e_db.as_posix()}"
    os.environ["DATABASE_URL"] = db_url
    get_settings.cache_clear()
    dispose_engines()
    init_db(db_url)
    engine = DualLayerInferenceEngine.from_artifacts()
    register_model_metadata(engine.bundle.metadata, engine.bundle.evaluation_report, database_url=db_url)
    dispose_engines()

    out = {
        "checked_files": len(before["files"]),
        "mismatches": mismatches,
        "all_protected_files_intact": len(mismatches) == 0,
        "v7e_dev_db_initialized": str(v7e_db),
        "files": after_files,
    }
    after_path = ROOT / "reports" / "phase7e" / "integrity_after.json"
    after_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"checked_files": out["checked_files"], "mismatches": mismatches, "all_protected_files_intact": out["all_protected_files_intact"]}, indent=2))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
