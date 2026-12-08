# Security Audit & Known Operational Limitations

## Implemented Security & Hardening Controls

| Area | Control Implemented in Code | Verification Status |
|---|---|---|
| **Secrets & Credentials** | Admin key read from `ADMIN_API_KEY` env var (`config.py`); `.env` & `*.db` excluded via `.gitignore`; `.env.example` uses `CHANGE_ME` placeholders; `admin_audit_events` never logs secret headers. | Verified |
| **Administrative Endpoints** | `/v1/admin/thresholds`, `/v1/admin/policy`, `/v1/admin/models/shadow`, `/v1/admin/models/promote`, `/v1/admin/models/rollback` enforce `verify_admin_key` (`X-Admin-Key`), returning `401` on missing/invalid keys. | Tested (`test_api.py`, `test_phase7f_api_and_dashboard.py`) |
| **Input & Batch Validation** | Strict Pydantic v2 `TransactionRequest` (`extra="forbid"`, numeric bounds) and `BatchScoreRequest` (`min_length=1`, `max_length=500`, rejecting `501` with `422`). | Tested (`422` tests passing) |
| **Artifact Integrity** | `load_validated_bundle` enforces required manifest fields, path-traversal checks, ordered `feature_names` match, and SHA-256 checksums before `joblib.load()`. | Tested (`test_phase7f_lifecycle.py`) |
| **SQL Injection & Retries** | All database access uses SQLAlchemy 2.0 parameterized ORM queries; `run_with_db_retry` bounds lock retries to `max_retries=4` and returns explicit `503` on failure. | Tested (`test_phase7e_api.py`) |
| **CORS & Networking** | `main.py` reads `CORS_ALLOW_ORIGINS` (defaulting to local dashboard origins instead of wildcard `*` with credentials); `compose.yaml` binds container ports to `127.0.0.1`. | Inspected & tested |
| **Outbound Telemetry** | `DO_NOT_TRACK=1` and `EVIDENTLY_DISABLE_TELEMETRY=1` configured in code and Dockerfiles; MLflow tracks locally to D-drive SQLite. | Verified |

## Controls Still Required for Real Banking Deployment (Out of Scope)

1. **Authentication & RBAC**: Replace single shared `X-Admin-Key` header with mTLS / OAuth2 / OIDC JWTs, fine-grained RBAC roles, and rotating secrets in a KMS/Vault.
2. **Safe Deserialization Beyond Local Checksums**: Export XGBoost to native JSON/UBJ and preprocessing to ONNX or cryptographic KMS-signed bundles instead of local pickle/joblib artifacts.
3. **Database Scaling & Isolation**: Migrate from single-node SQLite to managed HA PostgreSQL with row-level locking (`SELECT ... FOR UPDATE`), TLS in transit, and KMS encryption at rest.
4. **Rate Limiting, WAF & Request Size/Timeout Proxies**: Deploy behind an API gateway (Envoy/NGINX) enforcing per-client rate limits, DDoS protection, and TLS termination.
5. **Regulatory Compliance**: Does not claim PCI-DSS, SOC 2, RBI/GDPR data residency, or fairness/disparate-impact certification on real customer demographics.

## Domain & Scientific Limitations

- Synthetic UPI datasets (Phase 1–6 and Phase 7C causal v2) are research approximations; strong offline recall does **not** guarantee real-world zero-day fraud detection.
- Intervened recall (`STEP_UP_AUTH` + `MANUAL_REVIEW` + `HARD_BLOCK`) measures *flagged* transactions, not guaranteed fraud prevention (e.g., social-engineering OTP bypass).
- Unsupervised Isolation Forest helped on Phase 7C synthetic ATO/velocity bursts and PaySim P2, **but degraded friction on Feedzai BAF (`5,490` extra interventions for `59` frauds)**. Anomaly layers must be validated per domain.
