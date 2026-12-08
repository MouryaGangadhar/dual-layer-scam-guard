# Versioned Model Registry & Immutable Bundles

## Overview

Phase 7F introduces an immutable bundle format (`src/scam_guard/lifecycle/bundle.py`, validated in `src/scam_guard/inference/loader.py`) so model binaries, calibration state, anomaly score normalization bounds, decision policies, schemas, and provenance are versioned together as atomic units under `artifacts/registry/bundles/<model_version>/`.

## Immutable Bundle Contents (`manifest.json`)

Every registered bundle contains:
- `model_version` & `policy_version`
- `feature_schema_version`, ordered `feature_names` (27 columns), and `n_features`
- `artifacts`: relative filenames for `supervised_raw`, `probability_calibrator`, `anomaly_pipeline`, optional `learned_fusion`, and `evaluation_report`
- `artifact_checksums`: SHA-256 hex digest for every artifact file
- `thresholds`: `xgb_threshold`, `iso_threshold`, `manual_review_ratio`
- `policy_config`: `policy_name`, `policy_version`, `threshold_config_version`, `selected_anomaly_variant`, `params`
- `iso_normalization`: exact `score_low` and `score_high` quantiles from validation legitimate traffic
- `dataset_fingerprint` & `split_metadata`
- `evaluation_metrics`: reconciled metrics distinguishing legitimate-only vs. overall intervention rates and strict block vs. intervened recall
- `dependencies`: exact Python and ML library versions
- `created_at` (UTC ISO-8601), `git_commit`, and `known_limitations`

## Registered Bundles

| Bundle Version | Status | Policy Version | Purpose |
|---|---|---|---|
| `v1.0.0` | **Active Champion** | `C_original_four_quadrant:v1.0` | Original Phase 1–6 default; preserved untouched |
| `v2.0.0-conservative-d` | Candidate | `D_conservative_additive:p7d-frozen-v1` | Phase 7D seed404 low-friction UPI candidate |
| `v2.1.0-cost-e` | Candidate | `E_cost_sensitive:p7d-frozen-v1` | Phase 7D seed404 higher-intervention cost-sensitive candidate |

## Security & Integrity Verification

Before `joblib.load()` is ever called inside `load_validated_bundle`:
1. Missing required manifest fields raise `BundleIntegrityError`.
2. Any absolute path or `..` traversal in `artifacts` raises `BundleIntegrityError`.
3. `feature_names` must match canonical ordered `FEATURE_NAMES`; otherwise `BundleCompatibilityError` is raised.
4. Every artifact's SHA-256 checksum is recomputed and compared against `artifact_checksums`; a single modified byte blocks deserialization.

> **Important Limitation:** Checksum verification detects accidental corruption and post-packaging tampering of local bundles, but `joblib` pickle deserialization is inherently unsafe against malicious actors who can rewrite both a `.joblib` file and its `manifest.json`. Production banking environments should pair bundles with cryptographic signatures (RSA/Ed25519 KMS) or export models to ONNX / XGBoost native JSON formats.
