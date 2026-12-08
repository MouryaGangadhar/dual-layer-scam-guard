"""Local atomic champion-challenger model lifecycle registry."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scam_guard.config import get_project_root, load_model_config, load_thresholds_config
from scam_guard.inference.loader import ModelBundle, load_validated_bundle, sha256_file
from scam_guard.lifecycle.bundle import atomic_write_json, create_immutable_bundle
from scam_guard.monitoring.db import AdminAuditEventRecord, ModelRegistryRecord, get_session


class ModelLifecycleManager:
    """Manages immutable model bundles, champion/challenger comparison, atomic promotion, and rollback."""

    def __init__(self, registry_dir: Path | None = None, root_dir: Path | None = None) -> None:
        import os

        self.root_dir = root_dir or get_project_root()
        model_cfg = load_model_config()
        art_dir = self.root_dir / model_cfg["artifacts"]["dir"]
        self.art_dir = art_dir
        env_reg = os.getenv("SCAM_GUARD_REGISTRY_DIR")
        self.registry_dir = registry_dir or (Path(env_reg) if env_reg else (art_dir / "registry"))
        self.bundles_dir = self.registry_dir / "bundles"
        self.state_path = self.registry_dir / "registry_state.json"

    def _read_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {
                "active_champion_version": None,
                "active_policy_name": None,
                "active_policy_version": None,
                "shadow_challenger_version": None,
                "rollback_history": [],
                "models": {},
                "updated_at": None,
            }
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def _write_state_atomic(self, state: dict[str, Any]) -> None:
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(self.state_path, state)

    def _record_audit(self, event_type: str, actor: str, details: dict[str, Any], database_url: str | None = None) -> None:
        try:
            with get_session(database_url) as session:
                session.add(
                    AdminAuditEventRecord(
                        event_type=event_type,
                        actor=actor,
                        details_json=json.dumps(details),
                    )
                )
        except Exception:
            # Registry works standalone in CLI/offline mode even if DB has not been initialized yet
            pass

    def _register_db_version(self, manifest: dict[str, Any], database_url: str | None = None) -> None:
        try:
            with get_session(database_url) as session:
                exists = (
                    session.query(ModelRegistryRecord)
                    .filter(ModelRegistryRecord.model_version == manifest["model_version"])
                    .first()
                )
                if exists is None:
                    session.add(
                        ModelRegistryRecord(
                            model_version=str(manifest["model_version"]),
                            trained_at=str(manifest["created_at"]),
                            dataset_type=str(manifest["dataset_fingerprint"].get("dataset_type", "synthetic_upi")),
                            feature_schema_version=str(manifest["feature_schema_version"]),
                            xgb_threshold=float(manifest["thresholds"]["xgb_threshold"]),
                            iso_threshold=float(manifest["thresholds"]["iso_threshold"]),
                            selected_anomaly_variant=str(
                                manifest["policy_config"].get("selected_anomaly_variant", "isolation_forest_with_pca")
                            ),
                            metrics_json=json.dumps(manifest["evaluation_metrics"]),
                            dependency_info_json=json.dumps(manifest["dependencies"]),
                        )
                    )
        except Exception:
            pass

    def ensure_initialized(self) -> dict[str, Any]:
        """Bootstrap v1.0.0 champion bundle immutably if registry_state.json does not exist yet."""
        self.bundles_dir.mkdir(parents=True, exist_ok=True)
        state = self._read_state()
        if state["active_champion_version"] is not None:
            return state

        meta_path = self.art_dir / "feature_metadata.json"
        if not meta_path.exists():
            return state

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        eval_path = self.art_dir / "evaluation_report.json"
        eval_rep = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
        thr_cfg = load_thresholds_config()
        raw_path = self.root_dir / "data" / "raw" / "transactions.parquet"

        v1_dir = self.bundles_dir / "v1.0.0"
        baked_bundles = self.art_dir / "registry" / "bundles"
        if baked_bundles.exists() and baked_bundles.resolve() != self.bundles_dir.resolve():
            import shutil

            for src_bundle in baked_bundles.iterdir():
                dst_bundle = self.bundles_dir / src_bundle.name
                if src_bundle.is_dir() and not dst_bundle.exists():
                    shutil.copytree(src_bundle, dst_bundle)

        if not (v1_dir / "manifest.json").exists():
            create_immutable_bundle(
                bundles_root=self.bundles_dir,
                model_version="v1.0.0",
                policy_name="C_original_four_quadrant",
                policy_version="C_original_four_quadrant:v1.0",
                policy_params={
                    "threshold_config_version": "thresholds-yaml-v1",
                    "manual_review_ratio": float(thr_cfg.get("fusion", {}).get("xgb_manual_review_ratio", 0.70)),
                },
                xgb_raw_path=self.art_dir / "xgb_raw.joblib",
                xgb_calibrated_path=self.art_dir / "xgb_calibrated.joblib",
                anomaly_pipeline_path=self.art_dir / "anomaly_pipeline.joblib",
                evaluation_report_path=eval_path if eval_path.exists() else None,
                feature_names=list(meta["feature_names"]),
                feature_schema_version="v1.0",
                xgb_threshold=float(meta["xgb_threshold"]),
                iso_threshold=float(meta["iso_threshold"]),
                iso_score_low=float(meta["iso_score_low"]),
                iso_score_high=float(meta["iso_score_high"]),
                dataset_fingerprint={
                    "dataset_type": meta.get("dataset_type", "synthetic_upi"),
                    "raw_path": "data/raw/transactions.parquet",
                    "raw_sha256": sha256_file(raw_path) if raw_path.exists() else "unavailable",
                    "row_count": eval_rep.get("dataset_validation", {}).get("row_count", 50000),
                    "fraud_count": eval_rep.get("dataset_validation", {}).get("fraud_count", 600),
                },
                split_metadata=meta.get("split_counts", {"train": 31250, "val": 6250, "test": 12500}),
                evaluation_metrics=eval_rep,
                known_limitations=meta.get("dataset_limitations", []),
                root_dir=self.root_dir,
                status_label="champion",
                selected_anomaly_variant=str(meta.get("selected_anomaly_variant", "isolation_forest_with_pca")),
                created_at=str(meta.get("trained_at")),
            )

        manifest = json.loads((v1_dir / "manifest.json").read_text(encoding="utf-8"))
        state = {
            "active_champion_version": "v1.0.0",
            "active_policy_name": "C_original_four_quadrant",
            "active_policy_version": "C_original_four_quadrant:v1.0",
            "shadow_challenger_version": None,
            "rollback_history": [],
            "models": {
                "v1.0.0": {
                    "bundle_path": str(v1_dir),
                    "status": "champion",
                    "policy_name": "C_original_four_quadrant",
                    "policy_version": "C_original_four_quadrant:v1.0",
                    "registered_at": datetime.now(timezone.utc).isoformat(),
                    "registered_by": "system_bootstrap",
                }
            },
        }
        self._write_state_atomic(state)
        self._register_db_version(manifest)
        return state

    def register_candidate(
        self,
        bundle_dir: Path,
        actor: str = "admin",
        database_url: str | None = None,
    ) -> dict[str, Any]:
        """Validate integrity & feature schema and register a new immutable candidate bundle."""
        state = self.ensure_initialized()
        bundle: ModelBundle = load_validated_bundle(bundle_dir, verify_checksums=True)
        ver = bundle.model_version
        if ver in state["models"] and state["models"][ver]["status"] == "champion":
            raise ValueError(f"Version '{ver}' is already the active champion.")

        manifest = bundle.manifest or json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        state["models"][ver] = {
            "bundle_path": str(bundle_dir.resolve()),
            "status": "candidate",
            "policy_name": bundle.policy_name,
            "policy_version": bundle.policy_version,
            "registered_at": datetime.now(timezone.utc).isoformat(),
            "registered_by": actor,
        }
        self._write_state_atomic(state)
        self._register_db_version(manifest, database_url=database_url)
        self._record_audit(
            "MODEL_CANDIDATE_REGISTERED",
            actor,
            {"model_version": ver, "policy_version": bundle.policy_version, "bundle_path": str(bundle_dir)},
            database_url=database_url,
        )
        return self.inspect_model(ver)

    def _resolve_bundle_dir(self, ver: str, entry: dict[str, Any]) -> Path:
        raw = Path(str(entry.get("bundle_path", "")))
        if raw.exists():
            return raw
        return self.bundles_dir / str(ver)

    def list_models(self) -> dict[str, Any]:
        state = self.ensure_initialized()
        items: list[dict[str, Any]] = []
        for ver, entry in state["models"].items():
            bdir = self._resolve_bundle_dir(ver, entry)
            mpath = bdir / "manifest.json"
            manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
            items.append(
                {
                    "model_version": ver,
                    "status": entry["status"],
                    "is_active_champion": ver == state.get("active_champion_version"),
                    "is_shadow_challenger": ver == state.get("shadow_challenger_version"),
                    "policy_name": entry.get("policy_name"),
                    "policy_version": entry.get("policy_version"),
                    "created_at": manifest.get("created_at"),
                    "bundle_path": str(bdir),
                }
            )
        return {
            "active_champion_version": state.get("active_champion_version"),
            "active_policy_version": state.get("active_policy_version"),
            "shadow_challenger_version": state.get("shadow_challenger_version"),
            "rollback_history": state.get("rollback_history", []),
            "models": items,
        }

    def inspect_model(self, model_version: str) -> dict[str, Any]:
        state = self.ensure_initialized()
        entry = state["models"].get(model_version)
        if entry is None:
            raise KeyError(f"Model version '{model_version}' is not registered.")
        bdir = self._resolve_bundle_dir(model_version, entry)
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        return {
            "registry_entry": entry,
            "is_active_champion": model_version == state.get("active_champion_version"),
            "is_shadow_challenger": model_version == state.get("shadow_challenger_version"),
            "manifest": manifest,
        }

    def _extract_summary_metrics(self, manifest: dict[str, Any]) -> dict[str, Any]:
        ev = manifest.get("evaluation_metrics", {})
        if "summary" in ev:
            return dict(ev["summary"])
        sup = ev.get("supervised_models", {}).get("xgboost_calibrated", {}).get("test", {})
        hyb = ev.get("hybrid_fusion", {}).get("test", {})
        total_tx = max(int(hyb.get("total_transactions", 1)), 1)
        fraud_tot = int(hyb.get("fraud_total", 0))
        legit_tot = max(total_tx - fraud_tot, 1)
        intervened_all = (
            int(hyb.get("decision_counts", {}).get("HARD_BLOCK", 0))
            + int(hyb.get("manual_review_volume", 0))
            + int(hyb.get("step_up_auth_volume", 0))
        )
        legit_blocked = int(hyb.get("legit_incorrectly_blocked", 0))
        # On v1.0.0 4-quadrant, step-up & manual review are all low_xgb_high_iso minus legit fraud hits
        # Exact fraud captured in step-up+review:
        fraud_strict = round(float(hyb.get("fraud_recall_strict_block", 0.0)) * fraud_tot)
        fraud_total_int = round(float(hyb.get("fraud_recall_with_step_up_or_review", 0.0)) * fraud_tot)
        fraud_step_rev = max(0, fraud_total_int - fraud_strict)
        legit_step_rev = max(0, (int(hyb.get("step_up_auth_volume", 0)) + int(hyb.get("manual_review_volume", 0))) - fraud_step_rev)
        legit_int_rate = round((legit_blocked + legit_step_rev) / legit_tot, 5)
        overall_int_rate = round(intervened_all / total_tx, 5)
        return {
            "pr_auc": sup.get("pr_auc"),
            "roc_auc": sup.get("roc_auc"),
            "strict_block_recall": hyb.get("fraud_recall_strict_block"),
            "total_intervened_recall": hyb.get("fraud_recall_with_step_up_or_review"),
            "false_block_rate": hyb.get("false_block_rate"),
            "legit_intervention_rate": legit_int_rate,
            "overall_intervention_rate": overall_int_rate,
            "manual_review_rate": round(int(hyb.get("manual_review_volume", 0)) / total_tx, 5),
            "step_up_auth_rate": round(int(hyb.get("step_up_auth_volume", 0)) / total_tx, 5),
            "simulated_business_cost": hyb.get("estimated_business_cost"),
        }

    def compare_with_champion(self, candidate_version: str) -> dict[str, Any]:
        state = self.ensure_initialized()
        champ_ver = state.get("active_champion_version")
        if not champ_ver:
            raise RuntimeError("No active champion model found.")
        champ = self.inspect_model(champ_ver)["manifest"]
        cand = self.inspect_model(candidate_version)["manifest"]
        champ_m = self._extract_summary_metrics(champ)
        cand_m = self._extract_summary_metrics(cand)
        return {
            "champion": {"model_version": champ_ver, "policy_version": champ["policy_version"], "metrics": champ_m},
            "candidate": {"model_version": candidate_version, "policy_version": cand["policy_version"], "metrics": cand_m},
            "note": (
                "Metrics compare reconciled offline evaluation cohorts; verify dataset alignment "
                "(e.g., Phase 1-6 dataset vs Phase 7C causal v2 benchmark) before promotion."
            ),
        }

    def set_shadow_challenger(
        self,
        challenger_version: str | None,
        actor: str = "admin",
        database_url: str | None = None,
    ) -> dict[str, Any]:
        state = self.ensure_initialized()
        if challenger_version is not None:
            if challenger_version == state.get("active_champion_version"):
                raise ValueError(
                    f"Cannot set active champion '{challenger_version}' as its own shadow challenger."
                )
            entry = state["models"].get(challenger_version)
            if entry is None:
                raise KeyError(f"Challenger '{challenger_version}' not found.")
            load_validated_bundle(self._resolve_bundle_dir(challenger_version, entry), verify_checksums=True)
        state["shadow_challenger_version"] = challenger_version
        self._write_state_atomic(state)
        self._record_audit(
            "SHADOW_CHALLENGER_UPDATED",
            actor,
            {"shadow_challenger_version": challenger_version},
            database_url=database_url,
        )
        return self.active_status()

    def promote_candidate(
        self,
        candidate_version: str,
        actor: str = "admin",
        approval_reason: str = "explicit_manual_approval",
        database_url: str | None = None,
    ) -> dict[str, Any]:
        """Atomically promote a validated candidate bundle to active champion (requires explicit invocation)."""
        state = self.ensure_initialized()
        entry = state["models"].get(candidate_version)
        if entry is None:
            raise KeyError(f"Candidate '{candidate_version}' is not registered.")

        bundle = load_validated_bundle(self._resolve_bundle_dir(candidate_version, entry), verify_checksums=True)
        prev_champ = state.get("active_champion_version")
        if prev_champ == candidate_version:
            return self.active_status()

        if prev_champ and prev_champ in state["models"]:
            state["models"][prev_champ]["status"] = "archived_champion"
            state.setdefault("rollback_history", []).append(
                {
                    "previous_champion": prev_champ,
                    "promoted_champion": candidate_version,
                    "promoted_by": actor,
                    "reason": approval_reason,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            )

        entry["status"] = "champion"
        state["active_champion_version"] = candidate_version
        state["active_policy_name"] = bundle.policy_name
        state["active_policy_version"] = bundle.policy_version
        if state.get("shadow_challenger_version") == candidate_version:
            state["shadow_challenger_version"] = None

        self._write_state_atomic(state)
        self._record_audit(
            "MODEL_PROMOTED",
            actor,
            {
                "previous_champion": prev_champ,
                "new_champion": candidate_version,
                "policy_version": bundle.policy_version,
                "reason": approval_reason,
            },
            database_url=database_url,
        )
        return self.active_status()

    def rollback_to_previous(
        self,
        actor: str = "admin",
        reason: str = "manual_rollback",
        target_version: str | None = None,
        database_url: str | None = None,
    ) -> dict[str, Any]:
        """Atomically roll back active champion to the previous champion (or explicit target_version)."""
        state = self.ensure_initialized()
        history = list(state.get("rollback_history", []))
        if target_version is None:
            if not history:
                raise RuntimeError("No previous champion recorded in rollback history.")
            target_version = str(history[-1]["previous_champion"])

        entry = state["models"].get(target_version)
        if entry is None:
            raise KeyError(f"Rollback target '{target_version}' is not registered.")

        bundle = load_validated_bundle(self._resolve_bundle_dir(target_version, entry), verify_checksums=True)
        current_champ = state.get("active_champion_version")
        if current_champ and current_champ in state["models"]:
            state["models"][current_champ]["status"] = "rolled_back"

        entry["status"] = "champion"
        state["active_champion_version"] = target_version
        state["active_policy_name"] = bundle.policy_name
        state["active_policy_version"] = bundle.policy_version
        if state.get("shadow_challenger_version") == target_version:
            state["shadow_challenger_version"] = None
        self._write_state_atomic(state)
        self._record_audit(
            "MODEL_ROLLBACK",
            actor,
            {
                "rolled_back_from": current_champ,
                "restored_champion": target_version,
                "reason": reason,
            },
            database_url=database_url,
        )
        return self.active_status()

    def active_status(self) -> dict[str, Any]:
        state = self.ensure_initialized()
        champ_ver = state.get("active_champion_version")
        return {
            "active_champion_version": champ_ver,
            "active_policy_name": state.get("active_policy_name"),
            "active_policy_version": state.get("active_policy_version"),
            "shadow_challenger_version": state.get("shadow_challenger_version"),
            "rollback_available": len(state.get("rollback_history", [])) > 0,
            "updated_at": state.get("updated_at"),
        }

    def load_active_bundle(self) -> ModelBundle:
        state = self.ensure_initialized()
        champ_ver = state.get("active_champion_version")
        if not champ_ver:
            raise RuntimeError("No active champion bundle initialized.")
        bdir = self._resolve_bundle_dir(champ_ver, state["models"][champ_ver])
        return load_validated_bundle(bdir, verify_checksums=True)

    def load_shadow_bundle(self) -> ModelBundle | None:
        state = self.ensure_initialized()
        sh_ver = state.get("shadow_challenger_version")
        if not sh_ver or sh_ver == state.get("active_champion_version") or sh_ver not in state["models"]:
            return None
        bdir = self._resolve_bundle_dir(sh_ver, state["models"][sh_ver])
        return load_validated_bundle(bdir, verify_checksums=True)
