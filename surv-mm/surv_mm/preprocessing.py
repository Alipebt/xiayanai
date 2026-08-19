"""StandardScaler 标准化策略（仅用训练集拟合，避免数据泄露）。

标准化时机：必须在 train/val split + 填充之后进行，
仅用训练集的均值/标准差 transform 所有子集（train/val/test），
以确保验证/测试集不参与缩放参数的计算。

使用方式
--------
```python
from surv_mm.preprocessing import fit_scaler, apply_scaler

# 一行调用
tables = apply_scaler(tables, train_df, strategy="standard")

# 或分步使用
scaler = fit_scaler(tables, train_df)
tables_scaled = scaler.transform(tables)
```

可与填充流水线组合
```python
from surv_mm.imputation import apply_imputation
from surv_mm.preprocessing import apply_scaler

tables = apply_imputation(tables, train_df, strategy="median")
tables = apply_scaler(tables, train_df, strategy="standard")
```
"""
from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler as SkStandardScaler

from surv_mm.stores.feature_store import FeatureTable

LOGGER = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Scaler 基类
# ──────────────────────────────────────────────────────────────────────────────

class BaseScaler:
    """特征缩放器的基类。"""

    def fit(self, tables: Dict[str, FeatureTable], train_df: pd.DataFrame) -> "BaseScaler":
        raise NotImplementedError

    def transform(self, tables: Dict[str, FeatureTable]) -> Dict[str, FeatureTable]:
        raise NotImplementedError

    def fit_transform(
        self, tables: Dict[str, FeatureTable], train_df: pd.DataFrame
    ) -> Dict[str, FeatureTable]:
        return self.fit(tables, train_df).transform(tables)


class StandardScaler(BaseScaler):
    """Z-score 标准化（mean=0, std=1）。

    优点：将特征缩放到相同尺度，加速模型收敛。
    缺点：需要假设特征近似正态分布。

    仅对 feat_ 开头的特征列进行缩放，不处理 mask_ 列。
    """

    def __init__(self) -> None:
        self._scalers: Dict[str, SkStandardScaler] = {}
        self._scaled_cols: Dict[str, List[str]] = {}

    def fit(self, tables: Dict[str, FeatureTable], train_df: pd.DataFrame) -> "StandardScaler":
        train_ids = set(train_df.iloc[:, 0].astype(str))
        for modality, table in tables.items():
            df = table.dataframe
            train_mask = df.iloc[:, 0].astype(str).isin(train_ids)
            feat_cols = table.schema.feature_cols
            if not feat_cols:
                continue
            scaler = SkStandardScaler()
            train_data = df.loc[train_mask, feat_cols].to_numpy()
            scaler.fit(train_data)
            self._scalers[modality] = scaler
            self._scaled_cols[modality] = feat_cols
            LOGGER.debug(
                "[StandardScaler] %s: fit on %d train samples, "
                "mean range=[%.4f, %.4f], std range=[%.4f, %.4f]",
                modality,
                int(train_mask.sum()),
                float(train_data.mean(axis=0).min()),
                float(train_data.mean(axis=0).max()),
                float(np.where(train_data.std(axis=0) == 0, np.nan, train_data.std(axis=0)).min()),
                float(train_data.std(axis=0).max()),
            )
        LOGGER.info(
            "[StandardScaler] 已在 %d 个 modality 上 fit，处理的列: %s",
            len(self._scalers),
            {k: len(v) for k, v in self._scaled_cols.items()},
        )
        return self

    def transform(self, tables: Dict[str, FeatureTable]) -> Dict[str, FeatureTable]:
        result = {}
        for modality, table in tables.items():
            if modality not in self._scalers:
                result[modality] = _copy_table(table)
                continue
            df = table.dataframe.copy()
            scaler = self._scalers[modality]
            feat_cols = self._scaled_cols[modality]
            df[feat_cols] = scaler.transform(df[feat_cols].to_numpy())
            result[modality] = _replace_table_dataframe(table, df)
        return result


class NoScaler(BaseScaler):
    """不做任何缩放，直接返回原始表格副本。"""

    def fit(self, tables: Dict[str, FeatureTable], train_df: pd.DataFrame) -> "NoScaler":
        LOGGER.info("[NoScaler] 不进行任何缩放")
        return self

    def transform(self, tables: Dict[str, FeatureTable]) -> Dict[str, FeatureTable]:
        LOGGER.info("[NoScaler] 直接返回原始表格")
        return _copy_tables(tables)


# ──────────────────────────────────────────────────────────────────────────────
# 工厂函数
# ──────────────────────────────────────────────────────────────────────────────

_SCALER_REGISTRY: Dict[str, type] = {
    "none": NoScaler,
    "no": NoScaler,
    "standard": StandardScaler,
    "zscore": StandardScaler,
}


def build_scaler(strategy: str = "standard") -> BaseScaler:
    """根据策略名称构建缩放器实例。

    Parameters
    ----------
    strategy : str
        缩放策略，可选值：
        - "none"/"no"  : 不缩放
        - "standard"/"zscore" : Z-score 标准化（默认）
    """
    strategy = strategy.lower().strip()
    if strategy not in _SCALER_REGISTRY:
        available = list(_SCALER_REGISTRY.keys())
        raise ValueError(
            f"未知的缩放策略: '{strategy}'。支持的策略: {available}"
        )
    return _SCALER_REGISTRY[strategy]()


def fit_scaler(
    tables: Dict[str, FeatureTable],
    train_df: pd.DataFrame,
    strategy: str = "standard",
) -> BaseScaler:
    """拟合缩放器（便捷函数）。"""
    scaler = build_scaler(strategy)
    return scaler.fit(tables, train_df)


def apply_scaler(
    tables: Dict[str, FeatureTable],
    train_df: pd.DataFrame,
    strategy: str = "standard",
) -> Dict[str, FeatureTable]:
    """一行调用：拟合并在所有 modality 上应用缩放。"""
    scaler = build_scaler(strategy)
    return scaler.fit_transform(tables, train_df)


# ──────────────────────────────────────────────────────────────────────────────
# 内部工具
# ──────────────────────────────────────────────────────────────────────────────

def _copy_table(table: FeatureTable) -> FeatureTable:
    return FeatureTable(
        modality=table.modality,
        dataframe=table.dataframe.copy(),
        schema=table.schema,
        hash=table.hash,
    )


def _copy_tables(tables: Dict[str, FeatureTable]) -> Dict[str, FeatureTable]:
    return {m: _copy_table(t) for m, t in tables.items()}


def _replace_table_dataframe(
    table: FeatureTable, new_df: pd.DataFrame
) -> FeatureTable:
    return FeatureTable(
        modality=table.modality,
        dataframe=new_df,
        schema=table.schema,
        hash=table.hash,
    )
