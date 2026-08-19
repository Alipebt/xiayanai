from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import hydra
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytorch_lightning as pl
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from surv_mm.datasets.mm_dataset import MultiModalSurvDataset, mm_collate_fn
from surv_mm.fusion import build_fusion_from_config
from surv_mm.fusion.cross_modal_attention import CrossModalAttentionFusion
from surv_mm.aggregation import build_bag_aggregator
from surv_mm.fusion.mrepath import MRePathLikeFusion
from surv_mm.modeling.pl_modules import DeepSurvModule, DiscreteSurvModule
from surv_mm.stores.feature_store import FeatureStore
from surv_mm.utils.logging import dump_config
from surv_mm.utils.split import load_splits
from surv_mm.utils.time_event import validate_time_event

LOGGER = logging.getLogger(__name__)


def _to_plain_dict(node):
    if isinstance(node, DictConfig):
        return OmegaConf.to_container(node, resolve=True)
    if isinstance(node, dict):
        return dict(node)
    return {}


def _prepare_dataloader(dataset: MultiModalSurvDataset, batch_size: int, num_workers: int) -> DataLoader:
    def _collate(batch):
        return mm_collate_fn(batch)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=_collate,
    )


def _load_bag_meta_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def _init_model(cfg: DictConfig, in_dim: int, num_time_bins: int | None = None):
    model_cfg = cfg.model
    optimizer_cfg = dict(cfg.optimizer) if "optimizer" in cfg else {"name": "adam", "lr": 1e-3}
    model_name = model_cfg.model_name
    
    if model_name == "discrete":
        module = DiscreteSurvModule(
            in_dim=in_dim,
            num_bins=num_time_bins,
            hidden_dims=model_cfg.get("hidden_dims", [256, 128]),
            dropout=model_cfg.get("dropout", 0.0),
            optimizer_cfg=optimizer_cfg,
        )
    elif model_name == "deepsurv":
        module = DeepSurvModule(
            in_dim=in_dim,
            hidden_dims=model_cfg.get("hidden_dims", [256, 128]),
            dropout=model_cfg.get("dropout", 0.0),
            optimizer_cfg=optimizer_cfg,
        )
    else:
        raise ValueError(f"不支持的模型类型: {model_name}，支持: deepsurv, discrete")
    return module


def _plot_calibration(df: pd.DataFrame, output_path: Path) -> None:
    df = df.sort_values("risk")
    bins = np.linspace(0, len(df), num=11, dtype=int)
    probs = []
    observed = []
    for i in range(len(bins) - 1):
        start, end = bins[i], bins[i + 1]
        bin_df = df.iloc[start:end]
        if bin_df.empty:
            continue
        probs.append(bin_df["risk"].mean())
        observed.append(bin_df["event"].mean())
    plt.figure()
    plt.plot(probs, observed, marker="o", label="Observed")
    plt.plot([min(probs), max(probs)], [min(probs), max(probs)], linestyle="--", label="Ideal")
    plt.xlabel("Predicted risk")
    plt.ylabel("Observed event rate")
    plt.title("Calibration curve")
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()


@hydra.main(version_base=None, config_path="../../configs", config_name="exp/cox_latefusion")
def main(cfg: DictConfig) -> None:
    if "data" not in cfg and "exp" in cfg:
        cfg = cfg.exp  # type: ignore[assignment]
    if "ckpt" not in cfg or cfg.ckpt is None:
        raise ValueError("必须通过 ckpt=... 指定检查点路径")
    ckpt_path = to_absolute_path(cfg.ckpt)
    data_cfg = cfg.data
    modalities = list(cfg.modalities)
    ct_cfg_raw = data_cfg.get("ct", {})
    ct_cfg_plain = _to_plain_dict(ct_cfg_raw) if ct_cfg_raw else {}
    ct_modality_name = ct_cfg_plain.get("modality_name", "ct")
    ct_enabled = ct_modality_name in modalities

    cohort_path = Path(to_absolute_path(data_cfg.cohort_csv))
    df = pd.read_csv(cohort_path)
    df = validate_time_event(df, data_cfg.label.time_col, data_cfg.label.event_col)

    split_seed = data_cfg.splits.seed
    split_path = Path(to_absolute_path(f"data/interim/splits_{split_seed}.csv"))
    if not split_path.exists():
        raise FileNotFoundError(f"未找到数据划分，请先运行训练脚本生成: {split_path}")
    all_splits = load_splits(split_path)
    test_df = all_splits[all_splits["split"] == "test"].reset_index(drop=True)
    feature_paths: Dict[str, str] = {
        key: to_absolute_path(path) for key, path in data_cfg.features.paths.items()
    }
    feature_store = FeatureStore(feature_paths, id_col=data_cfg.id_col)
    tables = feature_store.load(modalities)
    
    # 构建 bag_info（与 train.py 完全一致）
    bag_info_cfg = data_cfg.features.get("bags", {})
    bag_meta: Dict[str, pd.DataFrame] = {}
    bag_use_mil: Dict[str, bool] = {}
    for modality, bag_cfg in bag_info_cfg.items():
        bag_cfg = _to_plain_dict(bag_cfg)
        meta_path = bag_cfg.get("meta")
        if not meta_path:
            continue
        meta_path = Path(to_absolute_path(meta_path))
        if not meta_path.exists():
            LOGGER.warning("模态 %s 的 bag meta 文件不存在: %s", modality, meta_path)
            continue
        meta_df = _load_bag_meta_frame(meta_path)
        if data_cfg.id_col not in meta_df.columns:
            raise ValueError(f"{modality} bag meta 缺少 {data_cfg.id_col} 列")
        bag_meta[modality] = meta_df
        bag_use_mil[modality] = bool(bag_cfg.get("use_mil", True))
    
    # 计算 feature_dims（包括 bag 特征）
    feature_dims = {
        modality: len(tables[modality].schema.feature_cols)
        if modality in tables
        else 0
        for modality in modalities
    }
    override_feature_dims: Dict[str, int] = {}
    
    # 处理 bag_meta，更新 feature_dims
    for modality, meta_df in bag_meta.items():
        if "bag_path" in meta_df.columns and not meta_df.empty:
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
                feature_dims[modality] = bag_array.shape[1]
            except FileNotFoundError:
                LOGGER.warning("模态 %s 的 bag 文件不存在: %s", modality, first_path)
            except Exception as exc:
                LOGGER.warning("读取模态 %s 的 bag 文件失败: %s: %s", modality, first_path, exc)
    
    bag_modalities = [
        modality
        for modality, meta in bag_meta.items()
        if meta is not None and not meta.empty and bag_use_mil.get(modality, True)
    ]
    fusion_cfg_raw = cfg.get("fusion", {})
    fusion_cfg_plain = _to_plain_dict(fusion_cfg_raw)
    # 处理Hydra defaults可能产生的嵌套结构: fusion.fusion.type
    if "fusion" in fusion_cfg_plain and isinstance(fusion_cfg_plain["fusion"], dict):
        fusion_cfg_plain = fusion_cfg_plain["fusion"]
    fusion_type_norm = (fusion_cfg_plain.get("type") or "late_concat").strip().lower()
    fusion_hidden_dim_default = (
        fusion_cfg_plain.get("fusion_dim")
        or fusion_cfg_plain.get("hidden_dim")
        or 256
    )
    aggregator_cfg_raw = cfg.get("aggregator", {})
    aggregator_cfg_plain = _to_plain_dict(aggregator_cfg_raw)
    # 处理Hydra defaults可能产生的嵌套结构: aggregator.aggregator.type
    if "aggregator" in aggregator_cfg_plain and isinstance(aggregator_cfg_plain["aggregator"], dict):
        aggregator_cfg_plain = aggregator_cfg_plain["aggregator"]

    fusion_feature_dims = dict(feature_dims)
    aggregator_module = None
    aggregator_output_dim = None
    if fusion_type_norm not in {"cross_modal", "cross_modal_attention", "cross_attention"}:
        aggregator_module, aggregator_output_dim = build_bag_aggregator(
            aggregator_cfg_plain,
            feature_dims=feature_dims,
            bag_modalities=bag_modalities,
            default_hidden_dim=fusion_hidden_dim_default,
        )
        if aggregator_module is not None and aggregator_output_dim is not None:
            for modality in aggregator_module.bag_modalities:
                fusion_feature_dims[modality] = aggregator_output_dim

    fusion = build_fusion_from_config(cfg, feature_dims=fusion_feature_dims, bag_info=bag_meta)
    use_fusion = (
        isinstance(fusion, (CrossModalAttentionFusion, MRePathLikeFusion))
        or aggregator_module is not None
    )
    
    # 处理 discrete 模型的时间边界（如果需要）
    time_bin_edges = None
    num_time_bins = None
    model_cfg = cfg.model
    model_name = model_cfg.model_name
    if model_name == "discrete":
        provided_edges = model_cfg.get("edges")
        if provided_edges is not None:
            time_bin_edges = np.asarray(provided_edges, dtype=float)
            if time_bin_edges.ndim != 1 or time_bin_edges.size < 2:
                raise ValueError("自定义时间边界需为一维且至少包含两个值")
            if not np.all(np.diff(time_bin_edges) > 0):
                raise ValueError("自定义时间边界必须严格递增")
            if not np.isinf(time_bin_edges[-1]):
                time_bin_edges = np.concatenate([time_bin_edges, [np.inf]])
        else:
            # 从配置中获取 num_bins 和 strategy，需要训练数据来计算
            # 这里假设可以从 checkpoint 或配置中获取 resolved_edges
            resolved_edges = model_cfg.get("resolved_edges")
            if resolved_edges is not None:
                time_bin_edges = np.asarray(resolved_edges, dtype=float)
            else:
                # 如果没有 resolved_edges，需要从训练数据计算（这里简化处理）
                raise ValueError("discrete 模型需要提供 edges 或 resolved_edges")
        if time_bin_edges.size < 2:
            raise ValueError("离散时间损失需要至少两个时间边界")
        num_time_bins = time_bin_edges.size - 1

    dataset = MultiModalSurvDataset(
        cohort_df=test_df,
        feature_tables=tables,
        modalities=modalities,
        id_col=data_cfg.id_col,
        time_col=data_cfg.label.time_col,
        event_col=data_cfg.label.event_col,
        bag_info=bag_meta,
        use_fusion=use_fusion,
        time_bin_edges=time_bin_edges,
        override_feature_dims=override_feature_dims or None,
    )

    batch_size = cfg.get("batch_size", 32)
    num_workers = cfg.get("num_workers", 4)
    dataloader = _prepare_dataloader(dataset, batch_size, num_workers)

    # 计算 in_dim 并构造模型
    if isinstance(fusion, (CrossModalAttentionFusion, MRePathLikeFusion)):
        in_dim = fusion.output_dim()
    else:
        in_dim = dataset.feature_dim
    
    # 从 checkpoint 加载模型（使用与训练时相同的参数）
    model_cfg = cfg.model
    optimizer_cfg = dict(cfg.optimizer) if "optimizer" in cfg else {"name": "adam", "lr": 1e-3}
    model_name = model_cfg.model_name
    
    if model_name == "discrete":
        module = DiscreteSurvModule.load_from_checkpoint(
            ckpt_path,
            in_dim=in_dim,
            num_bins=num_time_bins,
            hidden_dims=model_cfg.get("hidden_dims", [256, 128]),
            dropout=model_cfg.get("dropout", 0.0),
            optimizer_cfg=optimizer_cfg,
            strict=False,
        )
    elif model_name == "deepsurv":
        module = DeepSurvModule.load_from_checkpoint(
            ckpt_path,
            in_dim=in_dim,
            hidden_dims=model_cfg.get("hidden_dims", [256, 128]),
            dropout=model_cfg.get("dropout", 0.0),
            optimizer_cfg=optimizer_cfg,
            strict=False,
        )
    else:
        raise ValueError(f"不支持的模型类型: {model_name}，支持: deepsurv, discrete")
    
    # 设置 fusion_module（如果 checkpoint 中没有，则使用新构造的）
    if not hasattr(module, "fusion_module") or module.fusion_module is None:
        setattr(module, "fusion_module", fusion)
        module.add_module("fusion_module", fusion)
    else:
        # 如果 checkpoint 中有 fusion_module，确保它和当前配置一致
        # 这里我们信任 checkpoint 中的 fusion_module，因为它应该和训练时一致
        pass
    if aggregator_module is not None:
        if not hasattr(module, "bag_aggregator") or module.bag_aggregator is None:
            setattr(module, "bag_aggregator", aggregator_module)
            module.add_module("bag_aggregator", aggregator_module)

    trainer_cfg = OmegaConf.to_container(cfg.trainer, resolve=True)
    if not isinstance(trainer_cfg, dict):
        raise TypeError("trainer 配置需为字典")
    trainer = pl.Trainer(**trainer_cfg)

    test_results = trainer.test(module, dataloaders=dataloader)
    metrics = test_results[0] if test_results else {}

    preds = trainer.predict(module, dataloaders=dataloader)
    rows = []
    for batch_pred in preds:
        for pid, risk in zip(batch_pred["pid"], batch_pred["risk"]):
            rows.append({"patient_id": pid, "risk": float(risk)})
    pred_df = pd.DataFrame(rows)
    cohort_info = dataset.cohort_df[[data_cfg.id_col, data_cfg.label.time_col, data_cfg.label.event_col]].copy()
    cohort_info = cohort_info.rename(
        columns={
            data_cfg.id_col: "patient_id",
            data_cfg.label.time_col: "time",
            data_cfg.label.event_col: "event",
        }
    )
    results_df = cohort_info.merge(pred_df, on="patient_id", how="left")

    output_dir = Path(to_absolute_path(cfg.logging.output_dir)) / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    results_path = output_dir / "test_risk.csv"
    results_df.to_csv(results_path, index=False)

    plot_path = output_dir / "calibration_test.png"
    _plot_calibration(results_df, plot_path)

    dump_config(OmegaConf.to_container(cfg, resolve=True), output_dir, filename="eval_config.yaml")
    LOGGER.info("评估完成，指标保存在: %s", metrics_path)


if __name__ == "__main__":
    main()
