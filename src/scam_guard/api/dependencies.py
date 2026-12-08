"""FastAPI dependencies for inference engine access and admin authentication."""

from __future__ import annotations

from fastapi import Header, HTTPException, Request, status

from scam_guard.config import get_settings
from scam_guard.inference.engine import DualLayerInferenceEngine


def get_inference_engine(request: Request) -> DualLayerInferenceEngine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference models are not loaded.",
        )
    return engine


def verify_admin_key(x_admin_key: str | None = Header(default=None)) -> str:
    """Protect administrative operations (threshold updates) with a configured key."""
    expected = get_settings().admin_api_key
    if not x_admin_key or x_admin_key != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid X-Admin-Key header.",
        )
    return x_admin_key
