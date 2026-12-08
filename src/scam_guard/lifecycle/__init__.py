"""Phase 7F immutable model bundle creation and champion-challenger lifecycle management."""

from scam_guard.lifecycle.bundle import (
    BundleCompatibilityError,
    BundleIntegrityError,
    collect_dependency_versions,
    create_immutable_bundle,
    resolve_git_commit,
)
from scam_guard.lifecycle.registry import ModelLifecycleManager

__all__ = [
    "BundleCompatibilityError",
    "BundleIntegrityError",
    "ModelLifecycleManager",
    "collect_dependency_versions",
    "create_immutable_bundle",
    "resolve_git_commit",
]
