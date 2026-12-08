"""FastAPI application entrypoint with lifespan bundle verification, DB init, and configurable CORS."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from scam_guard.api.routes import router
from scam_guard.inference.engine import DualLayerInferenceEngine
from scam_guard.monitoring.db import dispose_engines, init_db, register_model_metadata


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    engine = DualLayerInferenceEngine.from_artifacts()
    register_model_metadata(engine.bundle.metadata, engine.bundle.evaluation_report)
    app.state.engine = engine
    yield
    dispose_engines()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Dual-Layer Scam & Drift Guard API",
        version="1.0.0",
        description=(
            "Explainable hybrid fraud detection platform combining Supervised XGBoost (Layer 1), "
            "Unsupervised Isolation Forest (Layer 2), Risk Fusion Policies, TreeSHAP, and 7-State Drift Monitoring."
        ),
        lifespan=lifespan,
    )
    raw_origins = os.getenv("CORS_ALLOW_ORIGINS", "http://127.0.0.1:8501,http://localhost:8501")
    allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
    allow_creds = "*" not in allowed_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=allow_creds,
        allow_methods=["GET", "POST", "PUT"],
        allow_headers=["Content-Type", "X-Admin-Key"],
    )
    app.include_router(router)
    return app


app = create_app()
