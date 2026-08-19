from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from hydra.utils import to_absolute_path
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from surv_mm.stores.feature_store import FeatureStore, FeatureTable
from surv_mm.utils.time_event import validate_time_event

from .utils import to_plain_dict


@dataclass
class SplitInfo:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    fold_idx: int | None


@dataclass
class FeatureAssets:
    feature_store: FeatureStore
    tables: Dict[str, FeatureTable]
    bag_meta: Dict[str, pd.DataFrame]
    feature_dims: Dict[str, int]
    override_feature_dims: Dict[str, int]


@dataclass
class DataBundle:
    df: pd.DataFrame
    modalities: List[str]
    splits: List[SplitInfo]
    feature_assets: FeatureAssets
    time_unit: int = 1


_TIME_UNIT_MAP = {
    1: 1,
    "days": 1,
    "day": 1,
    30: 30,
    "months": 30,
    "month": 30,
    "mo": 30,
    365: 365,
    "years": 365,
    "year": 365,
    "yr": 365,
}


def _normalize_time_unit(value) -> int:
    """将 time_unit 配置值规范化为数值（除数）。"""
    if isinstance(value, int):
        return _TIME_UNIT_MAP.get(value, value)
    if isinstance(value, str):
        key = value.strip().lower()
        if key not in _TIME_UNIT_MAP:
            raise ValueError(
                f"不支持的 time_unit 字符串值: '{value}'。"
                f"支持的值: {', '.join(repr(k) for k in _TIME_UNIT_MAP)}"
            )
        return _TIME_UNIT_MAP[key]
    return int(value)


def _convert_time_unit(df: pd.DataFrame, time_col: str, time_unit: int) -> pd.DataFrame:
    """将 time 列从天数转换为指定单位。time_unit 为 1 代表天（不转换），30 代表月，365 代表年。"""
    if time_unit == 1:
        return df
    df = df.copy()
    df[time_col] = df[time_col] / time_unit
    return df


def prepare_data(cfg, logger) -> DataBundle:
    data_cfg = cfg.data
    modalities = list(cfg.modalities)
    cohort_path = Path(to_absolute_path(data_cfg.cohort_csv))
    df = pd.read_csv(cohort_path)

    raw_time_unit = getattr(data_cfg.label, "time_unit", 1)
    time_unit = _normalize_time_unit(raw_time_unit)
    df = _convert_time_unit(df, data_cfg.label.time_col, time_unit)
    logger.info("time 列已从天转换为 '%s' (除以 %d)", raw_time_unit, time_unit)

    df = validate_time_event(df, data_cfg.label.time_col, data_cfg.label.event_col)

    splits = _create_cv_splits(df, data_cfg, cfg.cv, logger)
    feature_assets = _load_feature_assets(data_cfg, modalities, logger)
    _print_data_statistics(
        df,
        feature_assets.tables,
        modalities,
        data_cfg.id_col,
        logger,
        bag_meta=feature_assets.bag_meta,
    )
    return DataBundle(df=df, modalities=modalities, splits=splits, feature_assets=feature_assets, time_unit=time_unit)


def _create_cv_splits(df: pd.DataFrame, data_cfg, cv_cfg, logger) -> List[SplitInfo]:
    split_seed = data_cfg.splits.seed
    num_folds = int(cv_cfg.folds)
    strat_col = data_cfg.strat_col
    ratios = dict(data_cfg.splits.ratios)
    test_ratio = ratios["test"]

    use_stratify = strat_col is not None and df[strat_col].nunique() > 1
    if use_stratify:
        groups = df[strat_col].fillna("global")
        value_counts = groups.value_counts()
        if (value_counts < 2).any():
            use_stratify = False
            groups = None
    else:
        groups = None

    if test_ratio > 0:
        train_val_df, test_df = train_test_split(
            df,
            test_size=test_ratio,
            stratify=groups if use_stratify else None,
            random_state=split_seed,
        )
        test_df = test_df.reset_index(drop=True)
        logger.info("固定留出测试集: %d 个样本 (%.1f%%)", len(test_df), test_ratio * 100)
    else:
        train_val_df = df
        test_df = df.iloc[[]].reset_index(drop=True)
        logger.info("未设置测试集比例，所有数据用于CV")

    if use_stratify:
        cv_groups = train_val_df[strat_col].fillna("global")
        cv_value_counts = cv_groups.value_counts()
        cv_use_stratify = (cv_value_counts >= num_folds).all()
        if cv_use_stratify:
            splitter = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=split_seed)
            split_iter = splitter.split(train_val_df, cv_groups)
        else:
            logger.warning("分层列某些类别样本数不足 %d，改用普通KFold", num_folds)
            splitter = KFold(n_splits=num_folds, shuffle=True, random_state=split_seed)
            split_iter = splitter.split(train_val_df)
    else:
        splitter = KFold(n_splits=num_folds, shuffle=True, random_state=split_seed)
        split_iter = splitter.split(train_val_df)

    splits: List[SplitInfo] = []
    for fold_idx, (train_idx, val_idx) in enumerate(split_iter):
        train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
        val_df = train_val_df.iloc[val_idx].reset_index(drop=True)
        splits.append(SplitInfo(train=train_df, val=val_df, test=test_df, fold_idx=fold_idx))
    logger.info("在剩余数据上启用 %d 折交叉验证 (训练+验证: %d 个样本)", num_folds, len(train_val_df))
    return splits


def _load_feature_assets(data_cfg, modalities: List[str], logger) -> FeatureAssets:
    feature_paths: Dict[str, str] = {
        key: to_absolute_path(path) for key, path in data_cfg.features.paths.items()
    }
    feature_store = FeatureStore(feature_paths, id_col=data_cfg.id_col)
    tables = feature_store.load(modalities)

    feature_dims = {
        modality: len(tables[modality].schema.feature_cols)
        for modality in modalities
    }

    logger.info("从 tables 初始读取的 feature_dims:")
    for modality, dim in feature_dims.items():
        logger.info("  %s: %d", modality, dim)

    bag_info_cfg = data_cfg.features.bags
    bag_meta: Dict[str, pd.DataFrame] = {}
    
    for modality, bag_cfg in bag_info_cfg.items():
        if modality not in modalities:
            continue
        
        bag_cfg = to_plain_dict(bag_cfg)
        meta_path = Path(to_absolute_path(bag_cfg["meta"]))
        meta_df = _load_bag_meta_frame(meta_path)
        if data_cfg.id_col not in meta_df.columns:
            raise ValueError(f"{modality} bag meta 缺少 {data_cfg.id_col} 列")
        bag_meta[modality] = meta_df
        
        first_path = meta_df.iloc[0]["bag_path"]
        try:
            bag_data = np.load(first_path)
            if "slice_feats" in bag_data:
                bag_array = bag_data["slice_feats"]
            elif "patch_feats" in bag_data:
                bag_array = bag_data["patch_feats"]
            else:
                keys = list(bag_data.keys())
                if keys:
                    bag_array = bag_data[keys[0]]
                else:
                    raise KeyError("npz 文件中没有找到特征数组")
            logger.info("模态 %s 的 bag 特征维度: %d", modality, bag_array.shape[1])
            feature_dims[modality] = bag_array.shape[1]
        except FileNotFoundError:
            logger.warning("模态 %s 的 bag 文件不存在: %s", modality, first_path)
        except Exception as exc:
            logger.warning("读取模态 %s 的 bag 文件失败: %s: %s", modality, first_path, exc)

    logger.info("最终 feature_dims:")
    for modality, dim in feature_dims.items():
        logger.info("  %s: %d", modality, dim)

    override_feature_dims: Dict[str, int] = {}
    return FeatureAssets(
        feature_store=feature_store,
        tables=tables,
        bag_meta=bag_meta,
        feature_dims=feature_dims,
        override_feature_dims=override_feature_dims,
    )


def _print_data_statistics(
    master_df: pd.DataFrame,
    feature_tables: Dict[str, FeatureTable],
    modalities: List[str],
    id_col: str,
    logger,
    bag_meta: Optional[Dict[str, pd.DataFrame]] = None,
) -> None:
    logger.info("=" * 80)
    logger.info("数据统计信息")
    logger.info("=" * 80)

    master_patients = set(master_df[id_col].astype(str))
    logger.info(f"\nMaster.csv 统计:")
    logger.info(f"   总患者数: {len(master_patients)}")

    modality_stats = {}
    for modality in modalities:
        if bag_meta and modality in bag_meta:
            bag_df = bag_meta[modality]
            patients = set(bag_df[id_col].astype(str))
            modality_stats[modality] = {
                "count": len(patients),
                "patients": patients,
            }
            logger.info(f"\n📋 {modality.upper()} 特征统计（使用bag特征）:")
            logger.info(f"   有bag特征的患者数: {len(patients)}")
            try:
                first_path = bag_df.iloc[0]["bag_path"]
                bag_data = np.load(first_path)
                # 支持 patch_feats 和 slice_feats 两种键名
                if "patch_feats" in bag_data.files:
                    bag_array = bag_data["patch_feats"]
                    feature_type = "patch"
                elif "slice_feats" in bag_data.files:
                    bag_array = bag_data["slice_feats"]
                    feature_type = "slice"
                else:
                    keys = list(bag_data.files)
                    if keys:
                        bag_array = bag_data[keys[0]]
                        feature_type = "unknown"
                    else:
                        raise KeyError("npz 文件中没有找到特征数组")
                feat_dim = bag_array.shape[1]
                logger.info(f"   Bag特征维度: {feat_dim} (每个bag包含多个{feature_type})")
                if "n_patches" in bag_df.columns:
                    logger.info(f"   平均每个患者的patch数: {bag_df['n_patches'].mean():.1f}")
            except Exception as exc:
                logger.info(f"   无法读取bag特征维度: {exc}")
            continue

        table = feature_tables[modality]
        feat_df = table.dataframe.copy()
        patients = set(feat_df[id_col].astype(str))

        modality_stats[modality] = {
            "count": len(patients),
            "patients": patients,
        }
        logger.info(f"\n📋 {modality.upper()} 特征统计:")
        logger.info(f"   有特征的患者数: {len(patients)}")
        logger.info(f"   特征维度: {len(table.schema.feature_cols)}")

    logger.info(f"\n🔗 Master与各模态的匹配情况:")
    for modality in modalities:
        if modality not in modality_stats:
            continue
        mod_patients = modality_stats[modality]["patients"]
        master_only = master_patients - mod_patients
        mod_only = mod_patients - master_patients
        both = master_patients & mod_patients

        logger.info(f"\n   {modality.upper()}:")
        logger.info(f"     Master中有，{modality}没有: {len(master_only)} 个")
        logger.info(f"     {modality}有，Master中没有: {len(mod_only)} 个")
        logger.info(f"     两者都有: {len(both)} 个")
        logger.info(f"     匹配率: {len(both) / len(master_patients) * 100:.1f}%")

    logger.info(f"\n📈 各模态完整覆盖情况:")
    all_modalities_patients = set()
    for modality in modalities:
        if modality in modality_stats:
            all_modalities_patients.update(modality_stats[modality]["patients"])
    if modalities:
        common_patients = set.intersection(
            *[
                modality_stats[m]["patients"]
                for m in modalities
                if m in modality_stats and modality_stats[m]["patients"]
            ]
        )
        logger.info(f"   所有配置模态都有的患者数: {len(common_patients)}")
    logger.info("=" * 80)


def _load_bag_meta_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)

