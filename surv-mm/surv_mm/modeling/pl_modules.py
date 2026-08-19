from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, ReduceLROnPlateau

from surv_mm.modeling.heads.mlp_surv import MLPSurv
from surv_mm.modeling.heads.discrete_hazard_head import DiscreteHazardHead
from surv_mm.modeling.losses import cox_partial_ll, discrete_time_nll
from surv_mm.modeling.metrics import cindex_and_ibs

LOGGER = logging.getLogger(__name__)


def _to_1d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 1:
        return tensor
    return tensor.view(-1)


class LinearWarmupLR(LambdaLR):
    """线性 warmup 学习率调度器."""
    
    def __init__(self, optimizer, warmup_steps: int, last_epoch: int = -1):
        def lr_lambda(current_step: int) -> float:
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            return 1.0
        
        super().__init__(optimizer, lr_lambda, last_epoch=last_epoch)


class BaseSurvLightningModule(pl.LightningModule):
    def __init__(
        self,
        optimizer_cfg: Optional[Dict[str, Any]] = None,
        metrics_verbose_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.optimizer_cfg = optimizer_cfg or {"name": "adam", "lr": 1e-3}
        self.metrics_verbose_cfg = metrics_verbose_cfg or {
            "enabled": False,
            "analyze_train": False,
            "analyze_val": False,
            "max_pairs_to_log": 10,
        }
        self._train_storage: List[Dict[str, torch.Tensor]] = []
        self._val_storage: List[Dict[str, torch.Tensor]] = []
        self._test_storage: List[Dict[str, torch.Tensor]] = []
        self._last_fusion_extra: Optional[object] = None
        self._last_aggregator_outputs: Dict[str, Dict[str, torch.Tensor]] = {}  # 存储聚合器输出，用于 TV loss
        self.lambda_tv = 0.1
        self.lambda_contrast = 0.1
        self.lambda_align = 0.01
        self.modalities: Optional[List[str]] = None  # type: ignore[assignment]
        self.ct_hg_modality: Optional[str] = None

    def configure_optimizers(self):
        name = self.optimizer_cfg.get("name", "adam").lower()
        lr = self.optimizer_cfg.get("lr", 1e-3)
        weight_decay = self.optimizer_cfg.get("weight_decay", 0.0)
        if name == "adam":
            optimizer = Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        elif name == "adamw":
            optimizer = AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        elif name == "sgd":
            optimizer = SGD(
                self.parameters(),
                lr=lr,
                momentum=self.optimizer_cfg.get("momentum", 0.9),
                weight_decay=weight_decay,
            )
        else:
            raise ValueError(f"不支持的优化器: {name}")
        
        # 配置学习率调度器
        scheduler_cfg = self.optimizer_cfg.get("scheduler", {})
        
        scheduler_type = scheduler_cfg.get("type", "").lower()
        schedulers = []
        
        # Warmup 配置
        warmup_cfg = self.optimizer_cfg.get("lr_warmup", {})
        warmup_enabled = warmup_cfg.get("enabled", False)
        warmup_steps = warmup_cfg.get("warmup_steps", 0) if warmup_enabled else 0
        
        if scheduler_type == "reduce_on_plateau":
            monitor = scheduler_cfg.get("monitor", "val_loss")
            # 根据monitor自动推断mode：loss类用min，cindex等指标用max
            default_mode = "min" if "loss" in monitor.lower() else "max"
            scheduler = ReduceLROnPlateau(
                optimizer,
                mode=scheduler_cfg.get("mode", default_mode),
                factor=scheduler_cfg.get("factor", 0.5),
                patience=scheduler_cfg.get("patience", 10),
                min_lr=scheduler_cfg.get("min_lr", 1e-6),
                verbose=scheduler_cfg.get("verbose", True),
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": monitor,
                },
            }
        elif scheduler_type == "cosine_annealing" or scheduler_type == "cosine":
            # 余弦退火调度器
            # T_max: 如果配置了则使用配置值，否则尝试从 trainer 获取，最后使用默认值
            T_max = scheduler_cfg.get("T_max", None)
            if T_max is None or T_max <= 0:
                # 尝试从 trainer 获取总步数（如果已初始化）
                if hasattr(self, "trainer") and self.trainer is not None and hasattr(self.trainer, "estimated_stepping_batches"):
                    T_max = self.trainer.estimated_stepping_batches
                else:
                    # 使用默认值，用户应该在配置中设置 T_max
                    T_max = scheduler_cfg.get("T_max", 10000)
                    if T_max is None or T_max <= 0:
                        T_max = 10000
            
            eta_min = scheduler_cfg.get("eta_min", 1e-6)
            cosine_scheduler = CosineAnnealingLR(
                optimizer,
                T_max=int(T_max),
                eta_min=eta_min,
            )
            
            interval = scheduler_cfg.get("interval", "step")
            frequency = scheduler_cfg.get("frequency", 1)
            
            schedulers.append({
                "scheduler": cosine_scheduler,
                "interval": interval,
                "frequency": frequency,
            })
        else:
            # 未知的调度器类型
            return optimizer
        
        # 如果启用了 warmup，添加 warmup 调度器
        if warmup_enabled and warmup_steps > 0:
            warmup_scheduler = LinearWarmupLR(optimizer, warmup_steps=warmup_steps)
            schedulers.insert(0, {
                "scheduler": warmup_scheduler,
                "interval": "step",
                "frequency": 1,
            })
        
        # 返回优化器和调度器
        # PyTorch Lightning 的字典格式只支持单个调度器
        # 如果有多个调度器，必须使用元组格式: ([optimizer], [scheduler1, scheduler2])
        if schedulers:
            if len(schedulers) == 1:
                # 单个调度器：使用字典格式
                return {
                    "optimizer": optimizer,
                    "lr_scheduler": schedulers[0],
                }
            else:
                # 多个调度器：使用元组格式
                return ([optimizer], schedulers)
        
        return optimizer

    def _compute_x(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if "x" in batch:
            return batch["x"].to(self.device)
        fusion = getattr(self, "fusion_module", None)
        if fusion is None:
            raise ValueError("batch 缺少预融合特征且未注册 fusion_module")
        modal_x = {
            key: tensor.to(self.device)
            for key, tensor in batch["modal_x"].items()
        }
        mask = batch.get("mask")
        if isinstance(mask, torch.Tensor):
            mask = mask.to(self.device)
        ct_hg_encoder = getattr(self, "ct_hg_encoder", None)
        if ct_hg_encoder is not None:
            ct_modality = getattr(self, "ct_hg_modality", "ct")
            if ct_modality in modal_x:
                ct_feats = modal_x[ct_modality]
                ct_mask = None
                if isinstance(mask, torch.Tensor) and self.modalities and ct_modality in self.modalities:
                    try:
                        ct_idx = self.modalities.index(ct_modality)
                    except ValueError:
                        ct_idx = None
                    if ct_idx is not None:
                        if mask.ndim == 2 and mask.shape[1] > ct_idx:
                            ct_mask = mask[:, ct_idx]
                        elif mask.ndim == 1 and mask.shape[0] > ct_idx:
                            ct_mask = mask[ct_idx].unsqueeze(0)
                if ct_mask is not None:
                    ct_mask = ct_mask > 0
                modal_x[ct_modality] = ct_hg_encoder(ct_feats, mask=ct_mask)
        bags = None
        if "bag" in batch:
            bags = {}
            for key, tensors in batch["bag"].items():
                processed_list = []
                for item in tensors:
                    if isinstance(item, dict):
                        processed_item = {}
                        for sub_key, value in item.items():
                            if torch.is_tensor(value):
                                processed_item[sub_key] = value.to(self.device)
                            else:
                                processed_item[sub_key] = value
                        processed_list.append(processed_item)
                    elif torch.is_tensor(item):
                        processed_list.append(item.to(self.device))
                    else:
                        processed_list.append(item)
                bags[key] = processed_list
        aggregator = getattr(self, "bag_aggregator", None)
        self._last_aggregator_outputs = {}
        if aggregator is not None and bags:
            bag_presence = batch.get("bag_presence")
            bag_presence_dict = None
            if isinstance(bag_presence, dict):
                bag_presence_dict = {
                    k: v.to(self.device) if isinstance(v, torch.Tensor) else None
                    for k, v in bag_presence.items()
                }
            
            # 处理 batch-wise bags：使用 pad_sequence 进行批处理
            aggregated = {}
            for modality, bag_list in bags.items():
                if not bag_list:
                    self._last_aggregator_outputs[modality] = None
                    continue
                
                presence_mask = None
                if bag_presence_dict is not None and modality in bag_presence_dict:
                    presence_mask = bag_presence_dict[modality]
                
                # 过滤掉空的 bag 和 presence_mask 为 0 的 bag
                valid_bags = []
                valid_coords: List[Optional[torch.Tensor]] = []
                valid_indices = []
                for i, bag_entry in enumerate(bag_list):
                    # 检查 bag_presence：如果为 0，跳过
                    if presence_mask is not None and i < presence_mask.shape[0]:
                        if presence_mask[i] <= 0:
                            continue
                    
                    bag_tensor = bag_entry
                    bag_coords = None
                    if isinstance(bag_entry, dict):
                        bag_tensor = bag_entry.get("feats")
                        bag_coords = bag_entry.get("coords")
                    if not torch.is_tensor(bag_tensor):
                        continue
                    # 检查空 bag
                    if bag_tensor.shape[0] == 0:
                        continue
                    
                    valid_bags.append(bag_tensor)
                    valid_coords.append(bag_coords if isinstance(bag_coords, torch.Tensor) else None)
                    valid_indices.append(i)
                
                if not valid_bags:
                    # 如果没有有效的 bag，创建零向量
                    batch_size = len(bag_list)
                    # 尝试从 bag_list 中获取 dtype，如果为空则使用 float32
                    dtype = torch.float32
                    if bag_list:
                        for bag in bag_list:
                            candidate = bag.get("feats") if isinstance(bag, dict) else bag
                            if torch.is_tensor(candidate) and candidate.numel() > 0:
                                dtype = candidate.dtype
                                break
                    zero_feat = torch.zeros(
                        batch_size,
                        aggregator.output_dim(),
                        device=self.device,
                        dtype=dtype,
                    )
                    aggregated[modality] = zero_feat
                    self._last_aggregator_outputs[modality] = None
                    continue
                
                # 使用 pad_sequence 将 bag 列表转换为批处理张量
                # pad_sequence 需要按长度降序排列以获得更好的性能
                # 但我们先按原顺序处理，然后创建 mask
                padded_bags = pad_sequence(
                    valid_bags,
                    batch_first=True,
                    padding_value=0.0
                )  # [B, Max_N, D]

                padded_coords = None
                if valid_coords and all(coord is not None for coord in valid_coords):
                    coord_tensors = [coord for coord in valid_coords if coord is not None]
                    padded_coords = pad_sequence(
                        coord_tensors,
                        batch_first=True,
                        padding_value=0.0,
                    )
                
                # 生成 mask：1 表示有效节点，0 表示填充
                bag_lengths = torch.tensor(
                    [bag.shape[0] for bag in valid_bags],
                    device=self.device,
                    dtype=torch.long
                )
                max_len = padded_bags.shape[1]
                batch_size = len(valid_bags)
                bag_mask = torch.arange(max_len, device=self.device).unsqueeze(0).expand(
                    batch_size, -1
                ) < bag_lengths.unsqueeze(1)  # [B, Max_N]
                
                # 批处理聚合
                aggregator_output = aggregator._aggregate_bag(
                    modality,
                    padded_bags,
                    self.device,
                    mask=bag_mask,
                    coords=padded_coords,
                )
                
                need_backfill = len(valid_indices) < len(bag_list)
                if isinstance(aggregator_output, dict):
                    batch_features = aggregator_output["bag_repr"]
                    node_feats = aggregator_output.get("node_feats")
                    attn_weights = aggregator_output.get("attn_weights")
                    mask_tensor = bag_mask

                    if need_backfill:
                        full_batch_shape = (len(bag_list),) + batch_features.shape[1:]
                        full_batch_features = torch.zeros(
                            full_batch_shape,
                            device=self.device,
                            dtype=batch_features.dtype,
                        )
                        for idx_valid, idx_orig in enumerate(valid_indices):
                            full_batch_features[idx_orig] = batch_features[idx_valid]
                        batch_features = full_batch_features

                        if node_feats is not None:
                            full_node_feats = torch.zeros(
                                (len(bag_list),) + node_feats.shape[1:],
                                device=self.device,
                                dtype=node_feats.dtype,
                            )
                            for idx_valid, idx_orig in enumerate(valid_indices):
                                full_node_feats[idx_orig] = node_feats[idx_valid]
                            node_feats = full_node_feats

                        if attn_weights is not None:
                            full_attn_shape = (len(bag_list),) + attn_weights.shape[1:]
                            full_attn_weights = torch.zeros(
                                full_attn_shape,
                                device=self.device,
                                dtype=attn_weights.dtype,
                            )
                            for idx_valid, idx_orig in enumerate(valid_indices):
                                full_attn_weights[idx_orig] = attn_weights[idx_valid]
                            attn_weights = full_attn_weights

                        full_mask = torch.zeros(
                            len(bag_list),
                            bag_mask.shape[1],
                            device=self.device,
                            dtype=torch.bool,
                        )
                        for idx_valid, idx_orig in enumerate(valid_indices):
                            full_mask[idx_orig] = bag_mask[idx_valid]
                        mask_tensor = full_mask

                    self._last_aggregator_outputs[modality] = {
                        "node_feats": node_feats,
                        "attn_weights": attn_weights,
                        "mask": mask_tensor,
                    }
                else:
                    batch_features = aggregator_output
                    if need_backfill:
                        full_batch_features = torch.zeros(
                            len(bag_list),
                            aggregator.output_dim(),
                            device=self.device,
                            dtype=batch_features.dtype,
                        )
                        for idx_valid, idx_orig in enumerate(valid_indices):
                            full_batch_features[idx_orig] = batch_features[idx_valid]
                        batch_features = full_batch_features
                    self._last_aggregator_outputs[modality] = None

                aggregated[modality] = batch_features
            
            for modality, tensor in aggregated.items():
                modal_x[modality] = tensor.to(self.device)

        fusion_result = fusion(
            modal_x,
            mask,
            bags=bags,
            aggregator_outputs=self._last_aggregator_outputs,
        )

        if isinstance(fusion_result, torch.Tensor):
            self._last_fusion_extra = None
            return fusion_result

        if isinstance(fusion_result, (list, tuple)):
            if not fusion_result:
                raise ValueError("融合模块返回空的列表/元组")
            fused = fusion_result[0]
            if not isinstance(fused, torch.Tensor):
                raise TypeError(
                    f"融合模块首个输出必须是 Tensor, 当前为 {type(fused)}"
                )
            self._last_fusion_extra = None
            return fused

        if isinstance(fusion_result, dict):
            if "fused" not in fusion_result:
                raise KeyError("融合模块字典输出必须包含 'fused' 键")
            fused = fusion_result["fused"]
            if not isinstance(fused, torch.Tensor):
                raise TypeError(
                    f"融合模块 'fused' 键的值必须是 Tensor, 当前为 {type(fused)}"
                )
            self._last_fusion_extra = fusion_result
            return fused

        raise TypeError(f"不支持的融合模块输出类型: {type(fusion_result)}")

    def _compute_tv_loss(self, attn_weights: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算 Total Variation (TV) Loss，用于正则化相邻切片之间的注意力权重差异。
        
        Args:
            attn_weights: [B, N] 注意力权重
            mask: [B, N] 掩码，1 表示有效节点，0 表示填充
        Returns:
            标量 TV loss
        """
        if attn_weights.numel() == 0:
            return torch.tensor(0.0, device=attn_weights.device, requires_grad=True)
        
        # 处理单样本情况
        if attn_weights.ndim == 1:
            attn_weights = attn_weights.unsqueeze(0)  # [N] -> [1, N]
            if mask is not None and mask.ndim == 1:
                mask = mask.unsqueeze(0)  # [N] -> [1, N]
        
        B, N = attn_weights.shape
        
        # 如果没有提供 mask，假设所有节点都有效
        if mask is None:
            mask = torch.ones(B, N, device=attn_weights.device, dtype=torch.bool)
        else:
            mask = mask.bool()
        
        # 处理单切片情况（无法计算 TV loss）
        if N <= 1:
            return torch.tensor(0.0, device=attn_weights.device, requires_grad=True)
        
        # 计算相邻权重之间的绝对差值
        # attn_weights[:, 1:] - attn_weights[:, :-1] 得到 [B, N-1] 的差值
        diff = attn_weights[:, 1:] - attn_weights[:, :-1]  # [B, N-1]
        abs_diff = torch.abs(diff)  # [B, N-1]
        
        # 创建有效过渡的掩码：只有当相邻的两个节点都有效时，才计算 TV loss
        # mask[:, 1:] & mask[:, :-1] 表示有效的过渡
        valid_transitions = mask[:, 1:] & mask[:, :-1]  # [B, N-1]
        
        # 只对有效过渡计算损失
        masked_diff = abs_diff * valid_transitions.float()  # [B, N-1]
        
        # 计算每个样本的平均 TV loss（只对有效过渡）
        num_valid_transitions = valid_transitions.sum(dim=1).float()  # [B]
        num_valid_transitions = num_valid_transitions.clamp(min=1.0)  # 避免除以零
        
        tv_loss_per_sample = masked_diff.sum(dim=1) / num_valid_transitions  # [B]
        
        # 返回批次平均
        tv_loss = tv_loss_per_sample.mean()
        
        return tv_loss

    def _contrastive_loss(
        self,
        z_ct: torch.Tensor,
        z_wsi: torch.Tensor,
        tau: float = 0.1,
    ) -> torch.Tensor:
        """病人级 CT-WSI 对比损失（CLIP/InfoNCE 风格）."""
        if z_ct.numel() == 0 or z_wsi.numel() == 0:
            return torch.tensor(0.0, device=self.device)

        z_ct_norm = F.normalize(z_ct, p=2, dim=-1)
        z_wsi_norm = F.normalize(z_wsi, p=2, dim=-1)

        logits = z_ct_norm @ z_wsi_norm.t() / tau
        labels = torch.arange(z_ct_norm.size(0), device=self.device)

        loss_i = F.cross_entropy(logits, labels)
        loss_j = F.cross_entropy(logits.t(), labels)
        return 0.5 * (loss_i + loss_j)

    def _align_loss(
        self,
        z_joint: torch.Tensor,
        z_ct: torch.Tensor,
        z_wsi: torch.Tensor,
    ) -> torch.Tensor:
        """联合表示与模态表示之间的 L2 对齐损失."""
        if (
            z_joint.numel() == 0
            or z_joint.shape[-1] != z_ct.shape[-1]
            or z_joint.shape[-1] != z_wsi.shape[-1]
        ):
            return torch.tensor(0.0, device=self.device)

        return F.mse_loss(z_joint, z_ct) + F.mse_loss(z_joint, z_wsi)

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        x = self._compute_x(batch)
        risk = _to_1d(self.forward(x))
        loss = cox_partial_ll(risk, _to_1d(batch["time"]), _to_1d(batch["event"]))

        if self.metrics_verbose_cfg.get("enabled", False) and batch_idx == 0:
            x_np = x.detach().cpu().numpy()
            risk_np = risk.detach().cpu().numpy()
            LOGGER.info(
                f"[Feature Check] batch_idx={batch_idx} | "
                f"x_shape={x.shape} | x_has_nan={np.isnan(x_np).any()} | x_has_inf={np.isinf(x_np).any()} | "
                f"x_mean={x_np.mean():.4f} | x_std={x_np.std():.4f} | "
                f"risk_mean={risk_np.mean():.4f} | risk_std={risk_np.std():.4f}"
            )

        tv_loss = torch.tensor(0.0, device=self.device)
        if hasattr(self, '_last_aggregator_outputs') and self._last_aggregator_outputs:
            for modality, agg_output in self._last_aggregator_outputs.items():
                if modality.lower() == "ct" and agg_output is not None:
                    attn_weights = agg_output.get('attn_weights')
                    mask = agg_output.get('mask')
                    if attn_weights is not None:
                        tv_loss = self._compute_tv_loss(attn_weights, mask)
                        break

        contrast_loss = torch.tensor(0.0, device=self.device)
        align_loss = torch.tensor(0.0, device=self.device)

        fusion_extra = getattr(self, "_last_fusion_extra", None)
        if isinstance(fusion_extra, dict):
            z_ct = fusion_extra.get("z_ct")
            z_wsi = fusion_extra.get("z_wsi")
            z_joint = fusion_extra.get("z_joint")

            if z_ct is not None and z_wsi is not None:
                contrast_loss = self._contrastive_loss(z_ct, z_wsi)
            if z_joint is not None and z_ct is not None and z_wsi is not None:
                align_loss = self._align_loss(z_joint, z_ct, z_wsi)

        total_loss = (
            loss
            + self.lambda_tv * tv_loss
            + self.lambda_contrast * contrast_loss
            + self.lambda_align * align_loss
        )

        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=batch["time"].shape[0])
        if tv_loss.item() > 0:
            self.log("train_tv_loss", tv_loss, prog_bar=False, on_step=False, on_epoch=True, batch_size=batch["time"].shape[0])
        if contrast_loss.item() > 0:
            self.log("train_contrast_loss", contrast_loss, prog_bar=False, on_step=False, on_epoch=True, batch_size=batch["time"].shape[0])
        if align_loss.item() > 0:
            self.log("train_align_loss", align_loss, prog_bar=False, on_step=False, on_epoch=True, batch_size=batch["time"].shape[0])
        self._train_storage.append(
            {
                "risk": risk.detach().cpu(),
                "time": batch["time"].detach().cpu(),
                "event": batch["event"].detach().cpu(),
            }
        )
        self._last_aggregator_outputs = {}
        return total_loss

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer, optimizer_idx: int = 0):
        current_lr = optimizer.param_groups[0]['lr']
        grad_norm_dict = {}
        for name, p in self.named_parameters():
            if p.requires_grad and p.grad is not None:
                grad_norm_dict[f"grad_{name}"] = p.grad.norm().item()
        if grad_norm_dict:
            avg_grad_norm = sum(grad_norm_dict.values()) / len(grad_norm_dict)
            max_grad = max(grad_norm_dict.values())
            min_grad = min(grad_norm_dict.values())
            if self.metrics_verbose_cfg.get("enabled", False):
                LOGGER.info("/n"+
                    f"[Step Debug] LR: {current_lr:.2e} | Batch: {self.trainer.fit_loop.epoch_loop.batch_progress.current.processed} | "
                    f"AvgGrad: {avg_grad_norm:.6f} | MaxGrad: {max_grad:.6f} | MinGrad: {min_grad:.6f}"
                )
            if max_grad < 1e-7:
                LOGGER.warning(f"[GRADIENT WARNING] 最大梯度接近0 ({max_grad:.2e})，模型可能无法学习！")
            elif max_grad > 10:
                LOGGER.warning(f"[GRADIENT WARNING] 梯度爆炸 (max={max_grad:.2f})！")
        else:
            LOGGER.error(f"[GRADIENT ERROR] 没有参数具有梯度！学习率={current_lr:.2e}")
        self._last_grad_info = {
            "lr": current_lr,
            "avg_grad_norm": avg_grad_norm if grad_norm_dict else None,
            "max_grad": max_grad if grad_norm_dict else None,
            "min_grad": min_grad if grad_norm_dict else None,
            "has_grad": bool(grad_norm_dict),
        }

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        with torch.no_grad():
            x = self._compute_x(batch)
            risk = _to_1d(self.forward(x))
            loss = cox_partial_ll(risk, _to_1d(batch["time"]), _to_1d(batch["event"]))
            batch_size = batch["time"].shape[0]
            self.log("val_loss", loss, prog_bar=False, on_step=False, on_epoch=True, batch_size=batch_size)
            self._val_storage.append(
                {
                    "risk": risk.detach().cpu(),
                    "time": batch["time"].detach().cpu(),
                    "event": batch["event"].detach().cpu(),
                }
            )
        return loss

    def on_train_epoch_end(self) -> None:
        if not self._train_storage:
            return
        risk = torch.cat([item["risk"] for item in self._train_storage], dim=0)
        time = torch.cat([item["time"] for item in self._train_storage], dim=0)
        event = torch.cat([item["event"] for item in self._train_storage], dim=0)

        verbose = (
            self.metrics_verbose_cfg.get("enabled", False)
            and self.metrics_verbose_cfg.get("analyze_train", False)
        )
        max_pairs = self.metrics_verbose_cfg.get("max_pairs_to_log", 10)
        if verbose:
            import logging
            logging.getLogger("surv_mm.modeling.metrics").info("\n" + "="*80)
            logging.getLogger("surv_mm.modeling.metrics").info("【训练集排序分析】")
            logging.getLogger("surv_mm.modeling.metrics").info("="*80)

        metrics = cindex_and_ibs(risk, time, event, verbose=verbose, max_pairs_to_log=max_pairs)
        for key, value in metrics.items():
            self.log(f"train_{key}", value, prog_bar=False, on_epoch=True)

        current_epoch = self.trainer.current_epoch
        risk_std = risk.std().item()
        risk_mean = risk.mean().item()
        risk_min = risk.min().item()
        risk_max = risk.max().item()
        risk_np = risk.numpy()
        risk_ranking = np.argsort(-risk_np)
        risk_hash = hash(risk_ranking.tobytes())

        if not hasattr(self, "_last_risk_hash"):
            self._last_risk_hash = None
            self._last_risk = None
            self._no_change_epochs = 0
        if self._last_risk is not None:
            max_diff = np.abs(risk_np - self._last_risk).max()
            ranking_changed = self._last_risk_hash != risk_hash
            if not ranking_changed:
                self._no_change_epochs += 1
            else:
                self._no_change_epochs = 0
        else:
            max_diff = 0.0
            ranking_changed = True
        if self.metrics_verbose_cfg.get("enabled", False):
            LOGGER.info(
                f"[Epoch {current_epoch} Summary] "
                f"Risk Stats: mean={risk_mean:.4f}, std={risk_std:.4f}, "
                f"min={risk_min:.4f}, max={risk_max:.4f} | "
                f"MaxRiskChange={max_diff:.6f} | RankingChanged={ranking_changed} | "
                f"NoChangeEpochs={self._no_change_epochs}"
            )
        if self._no_change_epochs >= 3:
            LOGGER.error(
                f"[CRITICAL] 风险排序连续 {self._no_change_epochs} 个 epoch 没有变化！"
                f"可能原因: 学习率太低 / 梯度消失 / 模型停滞"
            )
        grad_info = getattr(self, "_last_grad_info", {})
        if grad_info and self.metrics_verbose_cfg.get("enabled", False):
            LOGGER.info(
                f"[Epoch {current_epoch} Grad] "
                f"LR={grad_info.get('lr', 0):.2e} | "
                f"HasGrad={grad_info.get('has_grad', False)} | "
                f"AvgGrad={grad_info.get('avg_grad_norm', 0):.6f} | "
                f"MaxGrad={grad_info.get('max_grad', 0):.6f} | "
                f"MinGrad={grad_info.get('min_grad', 0):.6f}"
            )

        self._last_risk_hash = risk_hash
        self._last_risk = risk_np.copy()
        self._train_storage.clear()

    def on_validation_epoch_end(self) -> None:
        if not self._val_storage:
            return
        
        risk = torch.cat([item["risk"] for item in self._val_storage], dim=0)
        time = torch.cat([item["time"] for item in self._val_storage], dim=0)
        event = torch.cat([item["event"] for item in self._val_storage], dim=0)
        
        # 根据配置决定是否输出详细分析
        verbose = (
            self.metrics_verbose_cfg.get("enabled", False)
            and self.metrics_verbose_cfg.get("analyze_val", False)
        )
        max_pairs = self.metrics_verbose_cfg.get("max_pairs_to_log", 10)
        if verbose:
            import logging
            total_batches = len(self._val_storage)
            total_samples = sum(item["risk"].shape[0] for item in self._val_storage)
            logging.getLogger("surv_mm.modeling.metrics").info("\n"+
                f"[验证集统计] 共 {total_batches} 个 batches, 总计 {total_samples} 个样本"
            )
            logging.getLogger("surv_mm.modeling.metrics").info("\n" + "="*80)
            logging.getLogger("surv_mm.modeling.metrics").info("【验证集排序分析】")
            logging.getLogger("surv_mm.modeling.metrics").info("="*80)
        
        metrics = cindex_and_ibs(risk, time, event, verbose=verbose, max_pairs_to_log=max_pairs)
        for key, value in metrics.items():
            self.log(f"val_{key}", value, prog_bar=(key == "cindex"), on_epoch=True)
        self._val_storage.clear()

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        with torch.no_grad():
            x = self._compute_x(batch)
            risk = _to_1d(self.forward(x))
            self._test_storage.append(
                {
                    "risk": risk.detach().cpu(),
                    "time": batch["time"].detach().cpu(),
                    "event": batch["event"].detach().cpu(),
                }
            )
        return risk

    def on_test_epoch_end(self) -> None:
        if not self._test_storage:
            return
        risk = torch.cat([item["risk"] for item in self._test_storage], dim=0)
        time = torch.cat([item["time"] for item in self._test_storage], dim=0)
        event = torch.cat([item["event"] for item in self._test_storage], dim=0)
        metrics = cindex_and_ibs(risk, time, event)
        for key, value in metrics.items():
            self.log(f"test_{key}", value, on_epoch=True)
        self._test_storage.clear()

    def predict_step(self, batch: Dict[str, torch.Tensor], batch_idx: int, dataloader_idx: int = 0):
        with torch.no_grad():
            x = self._compute_x(batch)
            risk = _to_1d(self.forward(x))
            return {
                "pid": batch["pid"],
                "risk": risk.detach().cpu(),
            }


class DeepSurvModule(BaseSurvLightningModule):
    def __init__(
        self,
        in_dim: int,
        hidden_dims: Iterable[int],
        dropout: float = 0.0,
        optimizer_cfg: Optional[Dict[str, Any]] = None,
        metrics_verbose_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(optimizer_cfg=optimizer_cfg, metrics_verbose_cfg=metrics_verbose_cfg)
        self.head = MLPSurv(in_dim, hidden_dims, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class DiscreteSurvModule(BaseSurvLightningModule):
    def __init__(
        self,
        in_dim: int,
        num_bins: int,
        hidden_dims: Iterable[int],
        dropout: float = 0.0,
        optimizer_cfg: Optional[Dict[str, Any]] = None,
        metrics_verbose_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(optimizer_cfg=optimizer_cfg, metrics_verbose_cfg=metrics_verbose_cfg)
        self.head = DiscreteHazardHead(in_dim, num_bins, hidden_dims, dropout)
        self.num_bins = num_bins

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)

    @staticmethod
    def _risk_from_logits(logits: torch.Tensor) -> torch.Tensor:
        hazards = torch.sigmoid(logits)
        return hazards.sum(dim=-1)

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        x = self._compute_x(batch)
        logits = self.forward(x)
        time_bins = batch["time_bin"].to(self.device)
        events = batch["event"].to(self.device)
        loss = discrete_time_nll(logits, time_bins, events, reduce=True)
        
        # 计算 TV loss（仅对 CT 模态）
        tv_loss = torch.tensor(0.0, device=self.device)
        if hasattr(self, '_last_aggregator_outputs') and self._last_aggregator_outputs:
            for modality, agg_output in self._last_aggregator_outputs.items():
                if modality.lower() == "ct" and agg_output is not None:
                    attn_weights = agg_output.get('attn_weights')
                    mask = agg_output.get('mask')
                    if attn_weights is not None:
                        tv_loss = self._compute_tv_loss(attn_weights, mask)
                        break
        
        contrast_loss = torch.tensor(0.0, device=self.device)
        align_loss = torch.tensor(0.0, device=self.device)

        fusion_extra = getattr(self, "_last_fusion_extra", None)
        if isinstance(fusion_extra, dict):
            z_ct = fusion_extra.get("z_ct")
            z_wsi = fusion_extra.get("z_wsi")
            z_joint = fusion_extra.get("z_joint")

            if z_ct is not None and z_wsi is not None:
                contrast_loss = self._contrastive_loss(z_ct, z_wsi)
            if z_joint is not None and z_ct is not None and z_wsi is not None:
                align_loss = self._align_loss(z_joint, z_ct, z_wsi)
        
        total_loss = (
            loss
            + self.lambda_tv * tv_loss
            + self.lambda_contrast * contrast_loss
            + self.lambda_align * align_loss
        )
        
        risk = self._risk_from_logits(logits)
        batch_size = batch["time"].shape[0]
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=batch_size)
        if tv_loss.item() > 0:
            self.log("train_tv_loss", tv_loss, prog_bar=False, on_step=False, on_epoch=True, batch_size=batch_size)
        if contrast_loss.item() > 0:
            self.log("train_contrast_loss", contrast_loss, prog_bar=False, on_step=False, on_epoch=True, batch_size=batch_size)
        if align_loss.item() > 0:
            self.log("train_align_loss", align_loss, prog_bar=False, on_step=False, on_epoch=True, batch_size=batch_size)
        self._train_storage.append(
            {
                "risk": risk.detach().cpu(),
                "time": batch["time"].detach().cpu(),
                "event": batch["event"].detach().cpu(),
            }
        )
        # 清空聚合器输出缓存
        self._last_aggregator_outputs = {}
        return total_loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        with torch.no_grad():
            x = self._compute_x(batch)
            logits = self.forward(x)
            time_bins = batch["time_bin"].to(self.device)
            events = batch["event"].to(self.device)
            loss = discrete_time_nll(logits, time_bins, events, reduce=True)
            risk = self._risk_from_logits(logits)
            batch_size = batch["time"].shape[0]
            self.log("val_loss", loss, prog_bar=False, on_step=False, on_epoch=True, batch_size=batch_size)
            self._val_storage.append(
                {
                    "risk": risk.detach().cpu(),
                    "time": batch["time"].detach().cpu(),
                    "event": batch["event"].detach().cpu(),
                }
            )
        return loss

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        with torch.no_grad():
            x = self._compute_x(batch)
            logits = self.forward(x)
            risk = self._risk_from_logits(logits)
            self._test_storage.append(
                {
                    "risk": risk.detach().cpu(),
                    "time": batch["time"].detach().cpu(),
                    "event": batch["event"].detach().cpu(),
                }
            )
        return risk

    def predict_step(self, batch: Dict[str, torch.Tensor], batch_idx: int, dataloader_idx: int = 0):
        with torch.no_grad():
            x = self._compute_x(batch)
            logits = self.forward(x)
            risk = self._risk_from_logits(logits)
            return {
                "pid": batch["pid"],
                "risk": risk.detach().cpu(),
            }

