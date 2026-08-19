from __future__ import annotations
import logging
from typing import Dict, Iterable, Optional
import math
import torch
from torch import nn
from surv_mm.aggregation.base import BaseMIL

LOGGER = logging.getLogger(__name__)


class _SinusoidalPositionalEncoding(nn.Module):
    """简洁版正弦位置编码（1D）。默认不启用，以保持 MIL 的排列不变性。"""
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, n: int, device: torch.device) -> torch.Tensor:
        # [n, dim]
        pe = torch.zeros(n, self.dim, device=device, dtype=torch.float32)
        position = torch.arange(0, n, device=device, dtype=torch.float32).unsqueeze(1)  # [n,1]
        div_term = torch.exp(
            torch.arange(0, self.dim, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / self.dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe


class TransMILAggregator(BaseMIL):
    """TransMIL风格的bag聚合器：使用Transformer编码器聚合bag中的实例.

    与第一版保持对外接口一致；内部融合了更稳的打分/聚合与若干可选特性。
    """

    def __init__(
        self,
        feature_dims: Dict[str, int],
        bag_modalities: Optional[Iterable[str]] = None,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,          # 统一作为 EncoderLayer 的 dropout 概率
        temperature: float = 1.0,
        topk_ratio: float = 1.0,
        # 新增可选特性（有默认值，不破坏调用方）：
        use_positional_encoding: bool = False,  # 默认 False：保持排列不变性
        normalize_out: bool = True,             # 输出是否做 LayerNorm
    ) -> None:
        super().__init__(
            feature_dims=feature_dims,
            bag_modalities=bag_modalities,
            hidden_dim=hidden_dim,
            temperature=temperature,
            topk_ratio=topk_ratio,
        )

        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_pos = bool(use_positional_encoding)
        self.normalize_out = bool(normalize_out)
        self._empty_bag_warned = set()

        # 为每个bag模态构建投影层、Transformer编码器、CLS token、空 bag 表征
        self.projections = nn.ModuleDict()
        self.transformers = nn.ModuleDict()
        cls_tokens_dict = {}
        empty_repr_dict = {}

        # 位置编码（单 bag 内 1D，默认禁用以保持 permutation invariance）
        self.pos_enc = _SinusoidalPositionalEncoding(hidden_dim) if self.use_pos else None

        for modality in self.bag_modalities:
            feat_dim = feature_dims.get(modality)
            if feat_dim is None:
                raise ValueError(f"模态 {modality} 缺少特征维度")

            # 投影层：将特征投影到 hidden_dim
            self.projections[modality] = nn.Sequential(
                nn.Linear(feat_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
            )

            # Transformer编码器（使用统一的 dropout 概率，避免版本差异带来的属性坑）
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                # norm_first=True,  # 如你的 torch 版本支持且想更稳，可打开
            )
            self.transformers[modality] = nn.TransformerEncoder(
                encoder_layer, num_layers=num_layers
            )

            # CLS token（可学习的聚合 token）
            param = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            nn.init.trunc_normal_(param, std=0.02)
            cls_tokens_dict[modality] = param

            # 空 bag 的可学习表征（避免直接全 0，收敛更稳）
            empty_param = nn.Parameter(torch.zeros(hidden_dim))
            nn.init.trunc_normal_(empty_param, std=0.02)
            empty_repr_dict[modality] = empty_param

        self.cls_tokens = nn.ParameterDict(cls_tokens_dict)
        self.empty_bag_repr = nn.ParameterDict(empty_repr_dict)

        # 输出规范化
        self.post_agg = nn.LayerNorm(hidden_dim) if self.normalize_out else nn.Identity()

    def _aggregate_bag(
        self,
        modality: str,
        bag_tensor: torch.Tensor,
        device: torch.device,
        mask: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        使用Transformer聚合bag中的实例.

        Args:
            modality: 模态名称
            bag_tensor: bag中的实例特征 [B, N, feat_dim] 或 [N, feat_dim]（向后兼容）
            device: 设备
            mask: [B, N] 掩码，1 表示有效节点，0 表示填充（仅批处理模式）

        Returns:
            聚合后的bag表征向量 [B, hidden_dim] 或 [hidden_dim]（取决于输入维度）
        """
        # 处理单样本情况（向后兼容）
        is_batch = bag_tensor.ndim == 3
        if not is_batch:
            bag_tensor = bag_tensor.unsqueeze(0)  # [N, D] -> [1, N, D]
            if mask is not None:
                mask = mask.unsqueeze(0)  # [N] -> [1, N]

        B, N, feat_dim = bag_tensor.shape
        feat = bag_tensor.to(device)  # [B, N, feat_dim]

        # 处理空 bag：检查每个样本是否有有效节点
        if mask is not None:
            mask = mask.bool()  # [B, N]
            num_valid_per_batch = mask.sum(dim=1)  # [B]
        else:
            num_valid_per_batch = torch.full((B,), N, device=device, dtype=torch.long)

        # 投影到 hidden_dim
        # 将 [B, N, feat_dim] 重塑为 [B*N, feat_dim] 进行投影，然后重塑回来
        B_N = B * N
        feat_flat = feat.view(B_N, feat_dim)  # [B*N, feat_dim]
        projected_flat = self.projections[modality](feat_flat)  # [B*N, hidden_dim]
        projected = projected_flat.view(B, N, self.hidden_dim)  # [B, N, hidden_dim]

        # （可选）位置编码：默认关闭，以保持 permutation invariance
        if self.pos_enc is not None:
            # 位置编码需要为每个样本单独计算（因为有效节点数可能不同）
            for b in range(B):
                n_valid = int(num_valid_per_batch[b].item())
                if n_valid > 0:
                    pos_enc = self.pos_enc(n_valid, device)  # [n_valid, hidden_dim]
                    # 只对有效位置应用位置编码
                    if mask is not None:
                        valid_indices = mask[b].nonzero(as_tuple=True)[0]
                        if valid_indices.numel() > 0:
                            projected[b, valid_indices] = projected[b, valid_indices] + pos_enc
                    else:
                        # 没有 mask 时，对所有 N 个位置应用位置编码
                        projected[b, :n_valid] = projected[b, :n_valid] + pos_enc

        # 取 CLS token 并扩展到批处理维度
        cls_token = self.cls_tokens[modality].to(device)  # [1, 1, hidden_dim]
        cls_token_batch = cls_token.expand(B, -1, -1)  # [B, 1, hidden_dim]

        # 拼接：CLS + 实例序列
        sequence = torch.cat([cls_token_batch, projected], dim=1)  # [B, N+1, hidden_dim]

        # 准备 src_key_padding_mask 给 Transformer
        # PyTorch 的 src_key_padding_mask: True 表示填充位置（需要忽略）
        # 我们的 mask: 1 表示有效，0 表示填充
        # 所以需要反转：padding_mask = ~mask
        # 同时需要为 CLS token 添加 False（CLS 总是有效的）
        if mask is not None:
            # CLS token 总是有效，所以第一列是 False
            cls_mask = torch.zeros(B, 1, device=device, dtype=torch.bool)
            # 实例的 mask：True 表示填充（需要忽略）
            instance_padding_mask = ~mask  # [B, N]
            # 拼接：CLS (False) + 实例 padding mask
            src_key_padding_mask = torch.cat([cls_mask, instance_padding_mask], dim=1)  # [B, N+1]
        else:
            src_key_padding_mask = None

        # 通过 Transformer 编码器
        encoded = self.transformers[modality](
            sequence, src_key_padding_mask=src_key_padding_mask
        )  # [B, N+1, hidden_dim]

        # CLS 作为 bag 表征（基础路径）
        bag_repr = encoded[:, 0, :]  # [B, hidden_dim]

        # （可选）Top-k 重加权聚合：使用 CLS 对实例的缩放点积注意力
        if self.topk_ratio < 1.0:
            cls_emb = encoded[:, 0:1, :]      # [B, 1, hidden_dim]
            instance_embs = encoded[:, 1:, :] # [B, N, hidden_dim]

            # 缩放点积 + 温度
            # [B, 1, hidden_dim] @ [B, hidden_dim, N] -> [B, 1, N]
            scores = torch.bmm(cls_emb, instance_embs.transpose(1, 2))  # [B, 1, N]
            scores = scores.squeeze(1)  # [B, N]
            scores = scores / (self.hidden_dim ** 0.5) / self.temperature
            weights = torch.softmax(scores, dim=-1)  # [B, N]

            # 应用 mask：将填充位置的权重设为 0
            if mask is not None:
                weights = weights * mask.float()

            # Top-k：对每个样本分别处理
            # 计算每个样本的实际 k 值（考虑有效节点数）
            k_per_sample = torch.clamp(
                (num_valid_per_batch.float() * self.topk_ratio).long(),
                min=1
            )  # [B]

            # 对每个样本进行 top-k 选择
            new_weights = torch.zeros_like(weights)  # [B, N]
            for b in range(B):
                k = int(k_per_sample[b].item())
                n_valid = int(num_valid_per_batch[b].item())
                
                if n_valid <= 1:
                    # 如果只有 0 或 1 个有效节点，直接使用权重（归一化）
                    if n_valid == 1:
                        if mask is not None:
                            valid_indices = mask[b].nonzero(as_tuple=True)[0]
                            if valid_indices.numel() > 0:
                                # 归一化单个有效节点的权重
                                valid_weight = weights[b][valid_indices[0]]
                                new_weights[b][valid_indices[0]] = 1.0  # 单个节点权重为 1
                        else:
                            # 没有 mask，使用第一个位置
                            new_weights[b][0] = 1.0
                    continue
                
                # 只对有效节点进行 top-k
                if mask is not None:
                    valid_weights = weights[b][mask[b]]  # [n_valid]
                    if valid_weights.numel() == 0:
                        continue
                    k_actual = min(k, valid_weights.numel())
                    topk_vals, topk_idx_local = torch.topk(valid_weights, k_actual)
                    
                    # 关键修复：移除多余的 softmax，改为简单归一化
                    # topk_vals 已经是概率值（来自 softmax），不需要再次 softmax
                    topk_vals_normalized = topk_vals / (topk_vals.sum() + 1e-9)
                    
                    # 将归一化的权重映射回原始位置
                    valid_indices = mask[b].nonzero(as_tuple=True)[0]
                    new_weights[b][valid_indices[topk_idx_local]] = topk_vals_normalized
                else:
                    k_actual = min(k, N)
                    topk_vals, topk_idx = torch.topk(weights[b], k_actual)
                    # 关键修复：移除多余的 softmax，改为简单归一化
                    topk_vals_normalized = topk_vals / (topk_vals.sum() + 1e-9)
                    new_weights[b][topk_idx] = topk_vals_normalized

            # 用**编码后的实例表示**做重加权聚合（与 CLS 空间一致）
            # [B, N] @ [B, N, hidden_dim] -> [B, hidden_dim]
            bag_repr = torch.einsum("bn,bnd->bd", new_weights, instance_embs)  # [B, hidden_dim]

        # 处理空 bag：对于没有有效节点的样本，使用可学习的空 bag 表征
        empty_bag_mask = num_valid_per_batch == 0
        if empty_bag_mask.any():
            if modality not in self._empty_bag_warned:
                LOGGER.warning(
                    "Empty bag encountered in TransMILAggregator for modality '%s'. "
                    "Using learned empty_bag_repr; check WSI feature extraction and bag_meta.",
                    modality,
                )
                self._empty_bag_warned.add(modality)
            empty_repr = self.empty_bag_repr[modality].to(device)  # [hidden_dim]
            bag_repr[empty_bag_mask] = empty_repr

        # 应用后处理规范化
        bag_repr = self.post_agg(bag_repr)  # [B, hidden_dim]

        return bag_repr if is_batch else bag_repr.squeeze(0)

    def output_dim(self) -> int:
        return self.hidden_dim

