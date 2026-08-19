from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd
from pydantic import BaseModel, Field, validator

LOGGER = logging.getLogger(__name__)


def _hash_dataframe(df: pd.DataFrame) -> str:
    """Return a stable hash for the dataframe content."""
    buffer = BytesIO()
    df.to_parquet(buffer, index=False)
    buffer.seek(0)
    return hashlib.sha1(buffer.read()).hexdigest()


class FeatureTableSchema(BaseModel):
    modality: str
    path: Path
    id_col: str = Field(default="patient_id")
    feature_cols: List[str]
    mask_cols: List[str] = Field(default_factory=list)

    @validator("feature_cols", each_item=True)
    def _feature_prefix(cls, value: str) -> str:
        if not value.startswith("feat_"):
            raise ValueError(f"特征列必须以 feat_ 开头: {value}")
        return value

    @validator("mask_cols", each_item=True)
    def _mask_prefix(cls, value: str) -> str:
        if not value.startswith("mask_"):
            raise ValueError(f"掩码列必须以 mask_ 开头: {value}")
        return value


@dataclass
class FeatureTable:
    modality: str
    dataframe: pd.DataFrame
    schema: FeatureTableSchema
    hash: str


class FeatureStore:
    """读取并对齐多模态特征表。"""

    def __init__(self, paths: Dict[str, str], id_col: str = "patient_id") -> None:
        self.paths = {k: Path(v) for k, v in paths.items()}
        self.id_col = id_col

    def load(self, modalities: Iterable[str]) -> Dict[str, FeatureTable]:
        tables: Dict[str, FeatureTable] = {}
        for modality in modalities:
            path = self.paths.get(modality)
            if path is None:
                LOGGER.warning("模态 %s 未在配置中声明，将跳过。", modality)
                continue
            if path.suffix == ".parquet":
                tables[modality] = self._load_table(modality, path)
            else:
                LOGGER.warning("模态 %s 的路径 %s 不是 Parquet 文件，将跳过。", modality, path)
        return tables

    def _load_table(self, modality: str, path: Path) -> FeatureTable:
        if not path.exists():
            LOGGER.warning("模态 %s 的特征文件不存在: %s，将返回空表。", modality, path)
            empty_df = pd.DataFrame(columns=[self.id_col])
            schema = FeatureTableSchema(
                modality=modality,
                path=path,
                id_col=self.id_col,
                feature_cols=[],
                mask_cols=[],
            )
            return FeatureTable(modality, empty_df, schema, hash="")

        df = pd.read_parquet(path)
        if self.id_col not in df.columns:
            if df.index.name == self.id_col:
                df = df.reset_index()
            else:
                raise ValueError(f"{modality} 特征缺少 id 列 {self.id_col}")
        duplicated = df[self.id_col].duplicated().sum()
        if duplicated:
            raise ValueError(f"{modality} 特征存在 {duplicated} 个重复 patient_id")

        feature_cols = [c for c in df.columns if c.startswith("feat_")]
        mask_cols = [c for c in df.columns if c.startswith("mask_")]
        other_cols = set(df.columns) - {self.id_col, *feature_cols, *mask_cols}
        if other_cols:
            raise ValueError(
                f"{modality} 特征包含非法列: {sorted(other_cols)}"
            )
        schema = FeatureTableSchema(
            modality=modality,
            path=path,
            id_col=self.id_col,
            feature_cols=feature_cols,
            mask_cols=mask_cols,
        )
        hash_value = _hash_dataframe(df)
        return FeatureTable(modality, df, schema, hash_value)

    def join(
        self, tables: Dict[str, FeatureTable], how: str = "outer"
    ) -> pd.DataFrame:
        merged: pd.DataFrame | None = None
        for modality, table in tables.items():
            df = table.dataframe.copy()
            if df.empty or len(df.columns) == 0:
                continue
            rename_map = {
                col: f"{modality}_{col}"
                for col in df.columns
                if col != self.id_col
            }
            df = df.rename(columns=rename_map)
            if merged is None:
                merged = df
            else:
                merged = merged.merge(df, on=self.id_col, how=how)
        if merged is None:
            merged = pd.DataFrame(columns=[self.id_col])
        return merged

    def hashes(self, tables: Dict[str, FeatureTable]) -> Dict[str, str]:
        return {modality: table.hash for modality, table in tables.items()}
