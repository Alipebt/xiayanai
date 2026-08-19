from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_split(
    df: pd.DataFrame,
    strat_col: str,
    ratios: Dict[str, float],
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not np.isclose(sum(ratios.values()), 1.0):
        raise ValueError("划分比例之和必须为 1.0")
    use_stratify = strat_col in df.columns and df[strat_col].nunique() > 1
    groups = df[strat_col].fillna("global") if use_stratify else None
    if use_stratify:
        value_counts = groups.value_counts()
        if (value_counts < 2).any():
            use_stratify = False
            groups = None
    train_ratio = ratios.get("train", 0.7)
    remaining = 1.0 - train_ratio
    if remaining <= 0:
        raise ValueError("train 比例需小于 1")
    val_ratio = ratios.get("val", 0.1) / remaining
    train_df, temp_df = train_test_split(
        df,
        test_size=remaining,
        stratify=groups if use_stratify else None,
        random_state=seed,
    )
    if ratios.get("test", 0.0) == 0:
        val_df = temp_df
        test_df = df.iloc[[]]
    else:
        if use_stratify:
            temp_groups = temp_df[strat_col].fillna("global")
            temp_counts = temp_groups.value_counts()
            stratify_val = temp_groups if (temp_counts >= 2).all() else None
        else:
            stratify_val = None
        val_df, test_df = train_test_split(
            temp_df,
            test_size=ratios.get("test", 0.2) / remaining,
            stratify=stratify_val,
            random_state=seed,
        )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def save_splits(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.concat(
        [
            train.assign(split="train"),
            val.assign(split="val"),
            test.assign(split="test"),
        ]
    )
    df.to_csv(path, index=False)


def load_splits(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"split 文件不存在: {path}")
    return pd.read_csv(path)
