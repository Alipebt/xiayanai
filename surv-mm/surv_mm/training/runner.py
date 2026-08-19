from __future__ import annotations

import json
from dataclasses import dataclass
import logging
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from hydra.utils import to_absolute_path
from lifelines.utils import concordance_index
from omegaconf import OmegaConf, open_dict
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

from surv_mm.datasets.mm_dataset import MultiModalSurvDataset, mm_collate_fn
from surv_mm.fusion import build_fusion_from_config
from surv_mm.fusion.cross_modal_attention import CrossModalAttentionFusion
from surv_mm.aggregation import build_bag_aggregator
from surv_mm.aggregation.patient_hypergraph import PatientHypergraphEncoder
from surv_mm.fusion.mrepath import MRePathLikeFusion
from surv_mm.imputation import apply_imputation, build_imputer
from surv_mm.preprocessing import apply_scaler, build_scaler
from surv_mm.modeling.pl_modules import DeepSurvModule, DiscreteSurvModule
from surv_mm.utils.callbacks import PerStageMetricsLogger
from surv_mm.utils.logging import dump_config, dump_hashes, make_run_dir
from surv_mm.utils.time_bins import compute_time_bin_edges

from .data import DataBundle, FeatureAssets, SplitInfo
from .utils import to_plain_dict


def run_training(cfg, data_bundle: DataBundle, logger) -> None:
    trainer_cfg = OmegaConf.to_container(cfg.trainer, resolve=True)
    default_root_dir = Path(to_absolute_path(cfg.logging.output_dir))
    base_run_dir = make_run_dir(default_root_dir)
    logger.info("运行目录: %s", base_run_dir)

    if cfg.logging.get("save_config", True):
        config_path = dump_config(OmegaConf.to_container(cfg, resolve=True), base_run_dir)
        logger.info("保存配置: %s", config_path)
    if cfg.logging.get("hash_data", False):
        hashes = data_bundle.feature_assets.feature_store.hashes(data_bundle.feature_assets.tables)
        data_hash_path = dump_hashes(hashes, base_run_dir)
        logger.info("保存特征哈希: %s", data_hash_path)

    fold_metrics: List[Dict[str, float | int | str | None]] = []
    metrics_csv = base_run_dir / "cv_metrics.csv"
    
    for split in data_bundle.splits:   
        metrics = _run_single_fold(
            cfg=cfg,
            split=split,
            data_bundle=data_bundle,
            trainer_cfg=trainer_cfg,
            base_run_dir=base_run_dir,
            logger=logger,
        )
        fold_metrics.append(metrics)
        
        # 每折完成后立即保存cv_metrics.csv
        metrics_df = pd.DataFrame(fold_metrics)
        metrics_df.to_csv(metrics_csv, index=False)
        logger.info("已保存交叉验证指标（fold %d/%d）: %s", len(fold_metrics), len(data_bundle.splits), metrics_csv)

    # 生成汇总统计
    metrics_df = pd.DataFrame(fold_metrics)
    numeric_cols = metrics_df.select_dtypes(include=["number"]).columns
    numeric_cols = [col for col in numeric_cols if col != "fold"]
    summary_dict = {}
    for col in numeric_cols:
        mean_val = metrics_df[col].mean()
        std_val = metrics_df[col].std()
        summary_dict[col] = f"{mean_val:.4f}±{std_val:.4f}"
    if "fold" in metrics_df.columns:
        summary_dict["n_folds"] = len(metrics_df)
    summary_path = base_run_dir / "cv_metrics_summary.json"
    summary_path.write_text(json.dumps(summary_dict, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("交叉验证指标已保存: %s", metrics_csv)


def _run_single_fold(
    cfg,
    split: SplitInfo,
    data_bundle: DataBundle,
    trainer_cfg,
    base_run_dir: Path,
    logger,
) -> Dict[str, float | int | str | None]:
    fold_name = f"fold_{split.fold_idx + 1:02d}"
    logger.info("=" * 60)
    logger.info("开始运行 %s", fold_name)
    logger.info("训练集样本数: %d", len(split.train))
    logger.info("验证集样本数: %d", len(split.val))
    logger.info("测试集样本数: %d", len(split.test))
    logger.info("=" * 60)

    fold_run_dir = base_run_dir / fold_name if fold_name else base_run_dir
    fold_run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = fold_run_dir / "ckpt"
    predictions_dir = fold_run_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = cfg.model
    model_name = model_cfg.model_name

    # ─── 表格特征填充（仅用训练集统计量，避免数据泄露）───────────────
    impute_strategy = cfg.data.get("impute", "median")
    tables_imputed = apply_imputation(
        tables=data_bundle.feature_assets.tables,
        train_df=split.train,
        strategy=impute_strategy,
    )
    if impute_strategy != "none":
        logger.info(
            "[填充] 策略=%s，已用训练集统计量填充 %d 个 modality 的特征表",
            impute_strategy,
            len(tables_imputed),
        )
    else:
        logger.info("[填充] 策略=none，不进行填充")

    # ─── 表格特征标准化（仅在训练集上 fit，避免数据泄露）────────────
    scale_strategy = cfg.data.get("scale", "standard")
    tables_to_use = apply_scaler(
        tables=tables_imputed,
        train_df=split.train,
        strategy=scale_strategy,
    )
    if scale_strategy != "none":
        logger.info(
            "[标准化] 策略=%s，已用训练集均值/标准差 transform 所有子集",
            scale_strategy,
        )
    else:
        logger.info("[标准化] 策略=none，不进行标准化")

    # 如果是 discrete 模型，准备时间 bins
    time_bin_edges = None
    num_time_bins = None
    if model_name == "discrete":
        time_bin_edges, num_time_bins = _prepare_time_bins(model_cfg, split.train, cfg.data.label.time_col)

    # 构建聚合器和融合模块
    bag_modalities = [
        modality
        for modality, meta in data_bundle.feature_assets.bag_meta.items()
        if meta is not None and not meta.empty
    ]
    fusion_cfg_plain = to_plain_dict(cfg.fusion)
    aggregator_cfg_plain = to_plain_dict(cfg.aggregator)

    # If ConcatFusion is used, compute output_dim from feature_dims so downstream code works.
    fusion_type = (fusion_cfg_plain.get("type") or "late_concat").strip().lower()
    fusion_feature_dims_preview = dict(data_bundle.feature_assets.feature_dims)
    concat_output_dim = sum(fusion_feature_dims_preview.values())

    if fusion_type == "concat":
        fusion_cfg_plain["fusion_dim"] = concat_output_dim
        # Also update the OmegaConf so build_fusion_from_config sees it.
        with open_dict(cfg):
            cfg.fusion.fusion_dim = concat_output_dim

    fusion_hidden_dim = fusion_cfg_plain.get("fusion_dim") or fusion_cfg_plain.get("hidden_dim")
    if fusion_hidden_dim is None:
        raise ValueError("fusion 配置中必须提供 fusion_dim 或 hidden_dim")

    fusion_feature_dims = dict(data_bundle.feature_assets.feature_dims)
    aggregator_module = None
    aggregator_output_dim = None
    ct_hg_module = None
    ct_hg_modality = None
    
    if bag_modalities:
        aggregator_module, aggregator_output_dim = build_bag_aggregator(
            aggregator_cfg_plain,
            feature_dims=fusion_feature_dims,
            bag_modalities=bag_modalities,
            default_hidden_dim=fusion_hidden_dim,
        )
        
        for modality in aggregator_module.bag_modalities:
            fusion_feature_dims[modality] = aggregator_output_dim

    ct_hg_cfg = getattr(cfg, "ct_hypergraph", None)
    if ct_hg_cfg:
        ct_hg_cfg_plain = to_plain_dict(ct_hg_cfg)
        if ct_hg_cfg_plain.get("enabled", False):
            ct_hg_modality = ct_hg_cfg_plain.get("modality", "ct")
            if ct_hg_modality not in fusion_feature_dims:
                raise ValueError(f"ct_hypergraph 模态 {ct_hg_modality} 未在特征中定义")
            ct_hg_module = PatientHypergraphEncoder(
                in_dim=fusion_feature_dims[ct_hg_modality],
                hidden_dim=int(ct_hg_cfg_plain.get("hidden_dim", fusion_hidden_dim)),
                num_layers=int(ct_hg_cfg_plain.get("num_layers", 2)),
                dropout=float(ct_hg_cfg_plain.get("dropout", 0.1)),
                k_nearest=int(ct_hg_cfg_plain.get("k_nearest", 8)),
                similarity=ct_hg_cfg_plain.get("similarity", "cosine"),
                temperature=float(ct_hg_cfg_plain.get("temperature", 1.0)),
            )
            fusion_feature_dims[ct_hg_modality] = ct_hg_module.output_dim()

    fusion_module = build_fusion_from_config(
        cfg,
        feature_dims=fusion_feature_dims,
        bag_info=None,
    )

    use_fusion = True

    datasets = _build_datasets(
        split=split,
        data_bundle=data_bundle,
        use_fusion=use_fusion,
        time_bin_edges=time_bin_edges,
        data_cfg=cfg.data,
        bag_modalities=bag_modalities,
        tables=tables_to_use,
    )
    train_loader = _prepare_dataloader(datasets.train, cfg.batch_size, cfg.num_workers, True)
    val_loader = _prepare_dataloader(datasets.val, cfg.batch_size, cfg.num_workers, False)
    test_loader = _prepare_dataloader(datasets.test, cfg.batch_size, cfg.num_workers, False)

    in_dim = fusion_module.output_dim()
    metrics_verbose_cfg = getattr(cfg, "metrics_verbose", None)
    module = _init_model(cfg, in_dim, num_time_bins=num_time_bins, metrics_verbose_cfg=metrics_verbose_cfg)
    module.modalities = list(data_bundle.modalities)
    loss_weights_cfg = fusion_cfg_plain.get("loss_weights")
    if isinstance(loss_weights_cfg, dict):
        module.lambda_tv = loss_weights_cfg.get("tv", module.lambda_tv)
        module.lambda_contrast = loss_weights_cfg.get("contrast", module.lambda_contrast)
        module.lambda_align = loss_weights_cfg.get("align", module.lambda_align)
    setattr(module, "fusion_module", fusion_module)
    module.add_module("fusion_module", fusion_module)
    if bag_modalities:
        setattr(module, "bag_aggregator", aggregator_module)
        module.add_module("bag_aggregator", aggregator_module)
    if ct_hg_module is not None and ct_hg_modality is not None:
        setattr(module, "ct_hg_encoder", ct_hg_module)
        setattr(module, "ct_hg_modality", ct_hg_modality)
        module.add_module("ct_hg_encoder", ct_hg_module)

    _log_model_structure(
        logger,
        fusion_module,
        aggregator_module,
        module,
        in_dim,
        bag_modalities,
        ct_hg_module=ct_hg_module,
        ct_hg_modality=ct_hg_modality,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best",
        monitor="val_cindex",
        mode="max",
        save_top_k=1,
    )
    fold_metrics_dir = fold_run_dir
    metrics_callback = PerStageMetricsLogger(output_dir=fold_metrics_dir)
    callbacks = [checkpoint_callback, metrics_callback]
    early_stop_cfg = cfg.early_stopping
    if early_stop_cfg.enabled:
        monitor = early_stop_cfg.monitor
        default_mode = "min" if "loss" in monitor.lower() else "max"
        mode = early_stop_cfg.mode if early_stop_cfg.mode else default_mode
        early_stop_callback = EarlyStopping(
            monitor=monitor,
            mode=mode,
            patience=early_stop_cfg.patience,
            min_delta=early_stop_cfg.min_delta,
            verbose=early_stop_cfg.verbose,
        )
        callbacks.append(early_stop_callback)
        logger.info("早停已启用: monitor=%s, mode=%s, patience=%d", monitor, mode, early_stop_cfg.patience)

    trainer = pl.Trainer(
        default_root_dir=str(fold_run_dir),
        callbacks=callbacks,
        logger=False,
        **trainer_cfg,
    )
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)

    logger.info(
        "使用最佳模型评估 (fold=%s): %s",
        fold_name or "single",
        checkpoint_callback.best_model_path,
    )
    test_results = trainer.test(dataloaders=test_loader, ckpt_path=checkpoint_callback.best_model_path)
    predict_ckpt = checkpoint_callback.best_model_path

    cindex_records = []
    for split_name, loader in {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }.items():
        preds = trainer.predict(dataloaders=loader, ckpt_path=predict_ckpt)
        rows = []
        for batch_pred in preds:
            for pid, risk in zip(batch_pred["pid"], batch_pred["risk"]):
                rows.append({"patient_id": pid, "risk": float(risk)})
        # risk_df 包含 patient_id, time, event, risk，并追加 pred_rank / true_rank / rank_diff
        dataset_for_split = {"train": datasets.train, "val": datasets.val, "test": datasets.test}[split_name]
        id_col = cfg.data.id_col
        time_col = cfg.data.label.time_col
        event_col = cfg.data.label.event_col
        cohort_info = dataset_for_split.cohort_df[[id_col, time_col, event_col]].copy()
        cohort_info = cohort_info.rename(columns={id_col: "patient_id", time_col: "time", event_col: "event"})
        risk_df = cohort_info.merge(pd.DataFrame(rows), on="patient_id", how="left")

        risk_csv = predictions_dir / f"{split_name}_risk.csv"
        _save_ranking_csv(risk_df, time_col="time", event_col="event", id_col="patient_id", output_path=risk_csv)
        logger.info("保存排序对比 CSV: %s", risk_csv)

        # 用 lifelines 独立计算 c-index
        cindex_records.append({
            "split": split_name,
            "cindex": float(concordance_index(
                risk_df["time"].to_numpy(),
                -risk_df["risk"].to_numpy(),
                risk_df["event"].to_numpy(),
            ))
        })

        plot_path = predictions_dir / f"{split_name}_risk.png"
        _plot_ranking_comparison(risk_df, time_col="time", event_col="event", id_col="patient_id", output_path=plot_path)
        logger.info("保存排序对比图: %s", plot_path)

    # 合并 train/val/test 的 c-index 到单个 CSV
    cindex_df = pd.DataFrame(cindex_records)
    cindex_merged_path = predictions_dir / "cindex.csv"
    cindex_df.to_csv(cindex_merged_path, index=False)
    logger.info("保存合并 c-index CSV: %s", cindex_merged_path)

    metrics: Dict[str, float | int | str | None] = {}
    for key, value in test_results[0].items():
        if isinstance(value, (float, int, np.floating, np.integer)):
            metrics[key] = float(value)
        elif torch.is_tensor(value):
            metrics[key] = float(value.item())
        else:
            metrics[key] = value
    best_val = checkpoint_callback.best_model_score
    metrics["best_val_cindex"] = float(best_val.item())
    metrics["best_model_path"] = checkpoint_callback.best_model_path
    metrics["fold"] = split.fold_idx + 1

    _maybe_plot_metrics(metrics_callback, logger)
    
    return metrics


@dataclass
class DatasetBundle:
    train: MultiModalSurvDataset
    val: MultiModalSurvDataset
    test: MultiModalSurvDataset


def _prepare_time_bins(model_cfg, train_df: pd.DataFrame, time_col: str):
    """为 discrete 模型准备时间 bins."""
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
        num_bins = int(model_cfg.get("num_bins", 20))
        strategy = model_cfg.get("strategy", "quantile")
        train_times = train_df[time_col].to_numpy()
        time_bin_edges = compute_time_bin_edges(train_times, strategy=strategy, num_bins=num_bins)
    if time_bin_edges.size < 2:
        raise ValueError("离散时间损失需要至少两个时间边界")
    num_time_bins = time_bin_edges.size - 1
    return time_bin_edges, num_time_bins


def _build_datasets(
    split: SplitInfo,
    data_bundle: DataBundle,
    use_fusion: bool,
    time_bin_edges,
    data_cfg,
    bag_modalities: List[str],
    tables: Optional[Dict[str, FeatureTable]] = None,
) -> DatasetBundle:
    assets: FeatureAssets = data_bundle.feature_assets
    require_complete = data_cfg.get("require_complete_modalities", False)
    # tables 优先取传入值（imputed），否则取 assets.tables（原始）
    tables_to_use = tables if tables is not None else assets.tables
    kwargs = dict(
        feature_tables=tables_to_use,
        modalities=data_bundle.modalities,
        id_col=data_cfg.id_col,
        time_col=data_cfg.label.time_col,
        event_col=data_cfg.label.event_col,
        bag_info=assets.bag_meta,
        use_fusion=use_fusion,
        time_bin_edges=time_bin_edges,
        override_feature_dims=assets.override_feature_dims or None,
        require_complete_modalities=require_complete,
    )
    train_dataset = MultiModalSurvDataset(split.train, **kwargs)
    val_dataset = MultiModalSurvDataset(split.val, **kwargs)
    test_dataset = MultiModalSurvDataset(split.test, **kwargs)
    # 记录 bag 统计信息（如果有 bag 模态）
    if bag_modalities:
        # 使用第一个 bag 模态来记录统计信息
        _log_bag_statistics(train_dataset, modality=bag_modalities[0])
    return DatasetBundle(train=train_dataset, val=val_dataset, test=test_dataset)


def _prepare_dataloader(
    dataset: MultiModalSurvDataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
) -> DataLoader:
    def _collate(batch):
        return mm_collate_fn(batch)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=_collate,
    )


def _init_model(cfg, in_dim: int, num_time_bins: int | None = None, metrics_verbose_cfg: dict | None = None):
    model_cfg = cfg.model
    optimizer_cfg = dict(cfg.optimizer)
    model_name = model_cfg.model_name
    
    if model_name == "discrete":
        module = DiscreteSurvModule(
            in_dim=in_dim,
            num_bins=num_time_bins,
            hidden_dims=model_cfg.get("hidden_dims", [256, 128]),
            dropout=model_cfg.get("dropout", 0.0),
            optimizer_cfg=optimizer_cfg,
            metrics_verbose_cfg=metrics_verbose_cfg,
        )
    elif model_name == "deepsurv":
        module = DeepSurvModule(
            in_dim=in_dim,
            hidden_dims=model_cfg.get("hidden_dims", [256, 128]),
            dropout=model_cfg.get("dropout", 0.0),
            optimizer_cfg=optimizer_cfg,
            metrics_verbose_cfg=metrics_verbose_cfg,
        )
    else:
        raise ValueError(f"不支持的模型类型: {model_name}，支持: deepsurv, discrete")
    return module


def _log_bag_statistics(dataset: MultiModalSurvDataset, modality: str) -> None:
    """记录指定模态的 bag 大小统计信息."""
    bag_lengths = []
    for idx in range(len(dataset)):
        sample = dataset[idx]
        bags = sample.get("bag", None)
        if bags is None or modality not in bags:
            continue
        bag_entry = bags[modality]
        if isinstance(bag_entry, dict):
            bag_tensor = bag_entry.get("feats")
        else:
            bag_tensor = bag_entry
        if not isinstance(bag_tensor, torch.Tensor):
            continue
        bag_lengths.append(int(bag_tensor.shape[0]))
    
    if not bag_lengths:
        pl.utilities.rank_zero_info(
            "Bag statistics for modality '%s': 没有找到 bag 数据",
            modality,
        )
        return
    
    arr = np.array(bag_lengths, dtype=np.int32)
    pl.utilities.rank_zero_info(
        "Bag sizes for modality '%s': min=%d, p25=%d, median=%d, p75=%d, max=%d",
        modality,
        int(arr.min()),
        int(np.percentile(arr, 25)),
        int(np.median(arr)),
        int(np.percentile(arr, 75)),
        int(arr.max()),
    )


def _log_model_structure(
    logger,
    fusion,
    aggregator_module,
    module,
    in_dim: int,
    bag_modalities,
    ct_hg_module=None,
    ct_hg_modality=None,
) -> None:
    logger.info("=" * 60)
    logger.info("网络结构:")
    logger.info("=" * 60)
    if bag_modalities and aggregator_module is not None:
        logger.info("聚合模块: %s", aggregator_module.__class__.__name__)
        logger.info("  聚合模态: %s", ", ".join(aggregator_module.bag_modalities))
        logger.info("  输出维度: %d", aggregator_module.output_dim())
    if ct_hg_module is not None and ct_hg_modality is not None:
        logger.info(
            "CT 超图编码器: %s (模态=%s, 输出维度=%d)",
            ct_hg_module.__class__.__name__,
            ct_hg_modality,
            ct_hg_module.output_dim(),
        )
    if isinstance(fusion, CrossModalAttentionFusion):
        logger.info("融合模块: %s", fusion.__class__.__name__)
        logger.info("  输出维度: %d", fusion.output_dim())
        mode = "拼接模式" if fusion.num_layers == 0 else "跨模态注意力"
        logger.info("  融合模式: %s (num_layers=%d)", mode, fusion.num_layers)
    elif isinstance(fusion, MRePathLikeFusion):
        logger.info("融合模块: %s", fusion.__class__.__name__)
        logger.info("  输出维度: %d", fusion.output_dim())
    else:
        logger.info("融合模块: %s", fusion.__class__.__name__)
    logger.info("预测头: %s", module.__class__.__name__)
    logger.info("  输入维度: %d", in_dim)
    total_params = sum(p.numel() for p in module.parameters())
    trainable_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
    logger.info("  总参数量: %d (%.2f M)", total_params, total_params / 1e6)
    logger.info("  可训练参数量: %d (%.2f M)", trainable_params, trainable_params / 1e6)
    logger.info("=" * 60)
    logger.info("\n详细模型结构:")
    logger.info(str(module))
    logger.info("=" * 60 + "\n")


def _maybe_plot_metrics(metrics_callback: PerStageMetricsLogger, logger) -> None:
    """根据已写入的 train/val/test CSV 生成训练曲线图。"""
    try:
        metrics_callback.plot()
    except Exception as e:
        logger.warning("生成训练曲线图失败: %s", e)


# ─── ranking comparison ─────────────────────────────────────────────────────

def _plot_ranking_comparison(
    risk_df: pd.DataFrame,
    time_col: str,
    event_col: str,
    id_col: str,
    output_path: Path,
) -> None:
    """绘制预测 risk 排序 vs 真实 label 排序的对比图。

    排序方向一致：rank=1 表示预后最差（风险最高 / 生存时间最短）。
    左图：按预测 risk 从高到低排序，展示 event=1 的样本分布。
    右图：按真实 time 从小到大排序，展示 event=1 的分布。
    """
    df = risk_df.copy()

    # pred_rank: 风险越高排越前
    df_pred = df.sort_values("risk", ascending=False).reset_index(drop=True)
    df_pred["pred_rank"] = range(1, len(df_pred) + 1)

    # true_rank: 生存时间越短排越前
    df_true = df.sort_values(time_col).reset_index(drop=True)
    df_true["true_rank"] = range(1, len(df_true) + 1)

    df = df.merge(df_pred[[id_col, "pred_rank"]], on=id_col)
    df = df.merge(df_true[[id_col, "true_rank"]], on=id_col)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左：按预测排序（高 risk → 低 risk）
    ax = axes[0]
    colors = df["event"].map({1: "#e74c3c", 0: "#95a5a6"})
    ax.scatter(df["pred_rank"], df[time_col], c=colors, s=20, alpha=0.7)
    ax.set_xlabel("Predicted risk rank (high → low)")
    ax.set_ylabel("Observed survival time")
    ax.set_title("Predicted ranking vs actual time")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.invert_yaxis()

    # 添加 event 图例
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#e74c3c", label="event=1"),
                       Patch(color="#95a5a6", label="event=0")],
              loc="lower right")

    # 右：按真实时间排序
    ax2 = axes[1]
    df_sorted_time = df.sort_values(time_col)
    colors2 = df_sorted_time["event"].map({1: "#e74c3c", 0: "#95a5a6"})
    ax2.scatter(range(1, len(df_sorted_time) + 1), df_sorted_time[time_col],
                c=colors2, s=20, alpha=0.7)
    ax2.set_xlabel("True time rank (short → long)")
    ax2.set_ylabel("Observed survival time")
    ax2.set_title("True ranking vs actual time")
    ax2.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax2.invert_yaxis()
    ax2.legend(handles=[Patch(color="#e74c3c", label="event=1"),
                        Patch(color="#95a5a6", label="event=0")],
               loc="lower right")

    fig.suptitle("Predicted risk ranking vs true survival time ranking", fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _save_ranking_csv(
    risk_df: pd.DataFrame,
    time_col: str,
    event_col: str,
    id_col: str,
    output_path: Path,
) -> None:
    """保存含预测排序和真实排序的 CSV。

    排序方向一致：rank=1 表示预后最差（风险最高 / 生存时间最短）。
    """
    df = risk_df.copy()

    # pred_rank: 风险越高排越前 (risk 降序)
    df_pred = df.sort_values("risk", ascending=False).reset_index(drop=True)
    df_pred["pred_rank"] = range(1, len(df_pred) + 1)

    # true_rank: 生存时间越短排越前 (time 升序)
    df_true = df.sort_values(time_col).reset_index(drop=True)
    df_true["true_rank"] = range(1, len(df_true) + 1)

    df = df.merge(df_pred[[id_col, "pred_rank"]], on=id_col)
    df = df.merge(df_true[[id_col, "true_rank"]], on=id_col)

    # rank_diff > 0: 模型低估了风险；rank_diff < 0: 模型高估了风险
    df = df.sort_values("pred_rank")
    df["rank_diff"] = df["true_rank"] - df["pred_rank"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

