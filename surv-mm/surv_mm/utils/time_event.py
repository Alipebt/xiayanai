from __future__ import annotations

import pandas as pd


def validate_time_event(df: pd.DataFrame, time_col: str, event_col: str) -> pd.DataFrame:
    if time_col not in df.columns or event_col not in df.columns:
        raise ValueError(f"数据缺少时间/事件列: {time_col}, {event_col}")
    df = df.copy()
    df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
    df[event_col] = df[event_col].astype(int)
    if df[time_col].isna().any():
        raise ValueError("生存时间存在无法解析的数值")
    if (df[time_col] < 0).any():
        raise ValueError("生存时间不能为负数")
    zero_mask = df[time_col] == 0
    if zero_mask.any():
        df.loc[zero_mask, time_col] = 1e-3
    if not set(df[event_col].unique()).issubset({0, 1}):
        raise ValueError("事件列必须为 0/1")
    return df
