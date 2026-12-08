"""Strict chronological data splitting preventing temporal data leakage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class ChronologicalSplit:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame


def chronological_split(
    df: pd.DataFrame,
    train_months: list[int],
    val_months: list[int],
    test_months: list[int],
    reference_path: Path | None = None,
    processed_dir: Path | None = None,
) -> ChronologicalSplit:
    """Split transactions strictly by chronological month without shuffling across time."""
    ordered = df.sort_values(["month", "timestamp", "transaction_id"]).reset_index(drop=True)

    train_df = ordered[ordered["month"].isin(train_months)].reset_index(drop=True)
    val_df = ordered[ordered["month"].isin(val_months)].reset_index(drop=True)
    test_df = ordered[ordered["month"].isin(test_months)].reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            f"Chronological split produced empty partition: "
            f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )

    if reference_path is not None:
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        val_df.to_parquet(reference_path, index=False)

    if processed_dir is not None:
        processed_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_parquet(processed_dir / "train.parquet", index=False)
        val_df.to_parquet(processed_dir / "val.parquet", index=False)
        test_df.to_parquet(processed_dir / "test.parquet", index=False)

    return ChronologicalSplit(train_df=train_df, val_df=val_df, test_df=test_df)
