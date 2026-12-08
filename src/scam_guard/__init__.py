"""Dual-Layer Scam & Drift Guard package."""

import os
from pathlib import Path

_pkg_root = Path(__file__).resolve().parents[2]
_mpl_dir = _pkg_root / ".cache" / "matplotlib"
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_dir))

__version__ = "0.1.0"
