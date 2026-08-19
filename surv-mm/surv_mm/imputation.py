"""可插拔的表格特征填充策略，避免数据泄露。

填充时机：必须在 train/val split 之后进行，
仅用训练集的统计量填充所有子集（train/val/test），
以确保验证/测试集不参与填充值的计算。

使用方式
--------
```python
from surv_mm.imputation import build_imputer, apply_imputation

# 一行调用
tables = apply_imputation(tables, train_df, strategy="median")

# 或分步使用
imputer = build_imputer("median")
tables = imputer.fit_transform(tables, train_df)

# 自定义常数填充
imputer = build_imputer("constant", fill_value=-1.0)
tables = imputer.fit_transform(tables, train_df)
```
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Dict, List

import numpy as np
import pandas as pd

from surv_mm.stores.feature_store import FeatureTable

LOGGER = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# 填充器基类
# ──────────────────────────────────────────────────────────────────────────────

class TabularImputer(ABC):
    """表格特征填充器的抽象基类。"""

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def fit(self, tables: Dict[str, FeatureTable], train_df: pd.DataFrame) -> "TabularImputer":
        """学习训练集中的统计量。子类必须实现。"""
        self._fit(tables, train_df)
        return self

    @abstractmethod
    def _fit(self, tables: Dict[str, FeatureTable], train_df: pd.DataFrame) -> None:
        """子类实现具体的统计量计算逻辑。"""
        raise NotImplementedError

    def transform(self, tables: Dict[str, FeatureTable]) -> Dict[str, FeatureTable]:
        """对所有 modality 的特征表应用填充。返回新的 FeatureTable 副本。"""
        return self._transform(tables)

    @abstractmethod
    def _transform(self, tables: Dict[str, FeatureTable]) -> Dict[str, FeatureTable]:
        """子类实现具体的填充逻辑。"""
        raise NotImplementedError

    def fit_transform(
        self, tables: Dict[str, FeatureTable], train_df: pd.DataFrame
    ) -> Dict[str, FeatureTable]:
        """fit + transform 的便捷方法。"""
        return self.fit(tables, train_df).transform(tables)


# ──────────────────────────────────────────────────────────────────────────────
# 具体填充策略
# ──────────────────────────────────────────────────────────────────────────────

class NoImputation(TabularImputer):
    """不做任何填充，直接返回原始表格副本。

    适用于：模型本身支持 NaN 输入（如某些 PyTorch 模型可直接处理 NaN），
    或希望下游自行决定如何处理缺失值。
    """

    def __init__(self, **kwargs) -> None:
        pass

    def _fit(self, tables: Dict[str, FeatureTable], train_df: pd.DataFrame) -> None:
        LOGGER.info("[填充策略] NoImputation：不进行任何填充，NaN 将直接传递")

    def _transform(self, tables: Dict[str, FeatureTable]) -> Dict[str, FeatureTable]:
        LOGGER.info("[填充策略] NoImputation：直接返回原始表格")
        return _copy_tables(tables)


class ZeroImputation(TabularImputer):
    """将所有 NaN 替换为 0。

    优点：简单，无统计量泄露。
    缺点：改变数据的中心趋势，可能影响模型收敛。
    """

    def __init__(self, **kwargs) -> None:
        pass

    def _fit(self, tables: Dict[str, FeatureTable], train_df: pd.DataFrame) -> None:
        LOGGER.info("[填充策略] ZeroImputation：将所有 NaN 替换为 0")

    def _transform(self, tables: Dict[str, FeatureTable]) -> Dict[str, FeatureTable]:
        result = {}
        for modality, table in tables.items():
            df = table.dataframe.copy()
            feat_cols = table.schema.feature_cols
            nan_counts: Dict[str, int] = {}
            for col in feat_cols:
                if df[col].isna().any():
                    nan_counts[col] = int(df[col].isna().sum())
            df[feat_cols] = df[feat_cols].fillna(0.0)
            result[modality] = _replace_table_dataframe(table, df)
            for col, count in nan_counts.items():
                LOGGER.debug("  %s.%s: 填充 %d 个 NaN → 0", modality, col, count)
        return result


class MeanImputation(TabularImputer):
    """用训练集每列均值填充。

    优点：保留数据尺度，比 0 更接近真实分布。
    缺点：用到了全训练集的均值，轻微信息泄露（但远优于用全量数据的中位数）。
    """

    def __init__(self, **kwargs) -> None:
        self._fill_values: Dict[str, Dict[str, float]] = {}

    def _fit(self, tables: Dict[str, FeatureTable], train_df: pd.DataFrame) -> None:
        train_ids = set(train_df.iloc[:, 0].astype(str))
        for modality, table in tables.items():
            df = table.dataframe
            train_mask = df.iloc[:, 0].astype(str).isin(train_ids)
            feat_cols = table.schema.feature_cols
            self._fill_values[modality] = {}
            for col in feat_cols:
                col_mean = df.loc[train_mask, col].mean()
                self._fill_values[modality][col] = float(col_mean) if not np.isnan(col_mean) else 0.0
        LOGGER.info(
            "[填充策略] MeanImputation：使用训练集均值填充，填充值样例: %s",
            {k: dict(list(v.items())[:3]) for k, v in list(self._fill_values.items())[:2]},
        )

    def _transform(self, tables: Dict[str, FeatureTable]) -> Dict[str, FeatureTable]:
        result = {}
        for modality, table in tables.items():
            df = table.dataframe.copy()
            fill_map = self._fill_values.get(modality, {})
            feat_cols = table.schema.feature_cols
            for col in feat_cols:
                fill_val = fill_map.get(col, 0.0)
                df[col] = df[col].fillna(fill_val)
            result[modality] = _replace_table_dataframe(table, df)
        return result


class MedianImputation(TabularImputer):
    """用训练集中位数填充（推荐）。

    优点：对离群值鲁棒；仅用训练集统计量，无验证/测试集泄露。
    缺点：中位数可能偏离均值（但对有偏分布更稳健）。

    这是目前推荐的默认填充方式，适用于大多数临床特征。
    """

    def __init__(self, **kwargs) -> None:
        self._fill_values: Dict[str, Dict[str, float]] = {}

    def _fit(self, tables: Dict[str, FeatureTable], train_df: pd.DataFrame) -> None:
        train_ids = set(train_df.iloc[:, 0].astype(str))
        for modality, table in tables.items():
            df = table.dataframe
            train_mask = df.iloc[:, 0].astype(str).isin(train_ids)
            feat_cols = table.schema.feature_cols
            self._fill_values[modality] = {}
            for col in feat_cols:
                col_median = df.loc[train_mask, col].median()
                self._fill_values[modality][col] = float(col_median) if not np.isnan(col_median) else 0.0
        LOGGER.info(
            "[填充策略] MedianImputation：使用训练集中位数填充，填充值样例: %s",
            {k: dict(list(v.items())[:3]) for k, v in list(self._fill_values.items())[:2]},
        )

    def _transform(self, tables: Dict[str, FeatureTable]) -> Dict[str, FeatureTable]:
        result = {}
        for modality, table in tables.items():
            df = table.dataframe.copy()
            fill_map = self._fill_values.get(modality, {})
            feat_cols = table.schema.feature_cols
            for col in feat_cols:
                fill_val = fill_map.get(col, 0.0)
                df[col] = df[col].fillna(fill_val)
            result[modality] = _replace_table_dataframe(table, df)
        return result


class ConstantImputation(TabularImputer):
    """用固定常数填充（需指定 fill_value）。

    适用于已知临床意义的固定阈值填充，如白蛋白<35g/L=低白蛋白血症。
    """

    def __init__(self, fill_value: float = 0.0) -> None:
        self._fill_value = fill_value

    def _fit(self, tables: Dict[str, FeatureTable], train_df: pd.DataFrame) -> None:
        LOGGER.info("[填充策略] ConstantImputation：将所有 NaN 替换为常量 %.4f", self._fill_value)

    def _transform(self, tables: Dict[str, FeatureTable]) -> Dict[str, FeatureTable]:
        result = {}
        for modality, table in tables.items():
            df = table.dataframe.copy()
            feat_cols = table.schema.feature_cols
            df[feat_cols] = df[feat_cols].fillna(self._fill_value)
            result[modality] = _replace_table_dataframe(table, df)
        return result


# ──────────────────────────────────────────────────────────────────────────────
# 工厂函数
# ──────────────────────────────────────────────────────────────────────────────

_IMPUTER_REGISTRY: Dict[str, type] = {
    "none": NoImputation,
    "zero": ZeroImputation,
    "mean": MeanImputation,
    "median": MedianImputation,
    "constant": ConstantImputation,
}


def build_imputer(strategy: str = "median", **kwargs) -> TabularImputer:
    """根据策略名称构建填充器实例。

    Parameters
    ----------
    strategy : str
        填充策略，可选值：
        - "none"    : 不填充（保留 NaN，模型需支持 NaN 输入）
        - "zero"    : 用 0 填充
        - "mean"    : 用训练集均值填充
        - "median"  : 用训练集中位数填充（默认）
        - "constant": 用固定常数填充（需通过 fill_value 指定）
    **kwargs
        传递给填充器构造函数的关键字参数。
        例如 build_imputer("constant", fill_value=-1.0)

    Returns
    -------
    TabularImputer
        已实例化的填充器。

    Examples
    --------
    ```python
    # 默认（median）
    imputer = build_imputer("median")

    # 固定常数
    imputer = build_imputer("constant", fill_value=-1.0)

    # 流水线式
    tables = build_imputer("median").fit_transform(tables, train_df)
    ```
    """
    strategy = strategy.lower().strip()
    if strategy not in _IMPUTER_REGISTRY:
        available = list(_IMPUTER_REGISTRY.keys())
        raise ValueError(
            f"未知的填充策略: '{strategy}'。"
            f"支持的策略: {available}"
        )

    imputer_cls = _IMPUTER_REGISTRY[strategy]
    imputer = imputer_cls(**kwargs)
    return imputer


def apply_imputation(
    tables: Dict[str, FeatureTable],
    train_df: pd.DataFrame,
    strategy: str = "median",
    **kwargs,
) -> Dict[str, FeatureTable]:
    """一行调用：构建填充器并在所有 modality 上应用。

    Parameters
    ----------
    tables : Dict[str, FeatureTable]
        原始特征表（包含 NaN）。
    train_df : pd.DataFrame
        训练集患者列表（用于确定哪些患者属于训练集）。
    strategy : str
        填充策略，详见 build_imputer。
    **kwargs
        传递给填充器的关键字参数。

    Returns
    -------
    Dict[str, FeatureTable]
        填充后的特征表（新副本，不修改原始对象）。
    """
    imputer = build_imputer(strategy=strategy, **kwargs)
    return imputer.fit_transform(tables, train_df)


# ──────────────────────────────────────────────────────────────────────────────
# 内部工具函数
# ──────────────────────────────────────────────────────────────────────────────

def _copy_tables(tables: Dict[str, FeatureTable]) -> Dict[str, FeatureTable]:
    """返回所有 FeatureTable 的深拷贝（仅 dataframe 深拷贝，schema 共享）。"""
    return {
        modality: _replace_table_dataframe(table, table.dataframe.copy())
        for modality, table in tables.items()
    }


def _replace_table_dataframe(
    table: FeatureTable, new_df: pd.DataFrame
) -> FeatureTable:
    """创建新的 FeatureTable，替换其 dataframe，保留其他字段。"""
    return FeatureTable(
        modality=table.modality,
        dataframe=new_df,
        schema=table.schema,
        hash=table.hash,
    )
