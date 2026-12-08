"""Data loading, validation, adapters, and synthetic dataset generation."""

from scam_guard.data.adapters import (
    BAFDatasetAdapter,
    CANONICAL_COLUMNS,
    CHANNEL_CATEGORIES,
    MERCHANT_CATEGORIES,
    PaySimAdapter,
    SyntheticUPIAdapter,
    load_dataset,
)
from scam_guard.data.validate import ValidationReport, validate_transactions

__all__ = [
    "BAFDatasetAdapter",
    "CANONICAL_COLUMNS",
    "CHANNEL_CATEGORIES",
    "MERCHANT_CATEGORIES",
    "PaySimAdapter",
    "SyntheticUPIAdapter",
    "ValidationReport",
    "load_dataset",
    "validate_transactions",
]
