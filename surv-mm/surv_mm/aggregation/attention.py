from __future__ import annotations

import logging
from typing import Dict, Iterable, Optional

import torch
from torch import nn

from surv_mm.aggregation.base import BaseMIL

LOGGER = logging.getLogger(__name__)


class AttentionMILAggregator(BaseMIL):
    """ABMIL风格的bag聚合器."""

    def __init__(
        self,
        feature_dims: Dict[str, int],
        bag_modalities: Optional[Iterable[str]] = None,
        hidden_dim: int = 128,
        projection_dim: int = 128,
        temperature: float = 1.0,
        topk_ratio: float = 1.0,
    ) -> None:
        super().__init__(
            feature_dims=feature_dims,
            bag_modalities=bag_modalities,
            hidden_dim=hidden_dim,
            temperature=temperature,
            topk_ratio=topk_ratio,
        )

        self.embedders = nn.ModuleDict()
        self.attentions = nn.ModuleDict()
        self._empty_bag_warned = set()

        # 为每个 bag 模态构建 embedder + attention
        for modality in self.bag_modalities:
            feat_dim = feature_dims.get(modality)
            if feat_dim is None:
                raise ValueError(f"模态 {modality} 缺少特征维度")
            self.embedders[modality] = nn.Sequential(
                nn.Linear(feat_dim, hidden_dim),
                nn.Tanh(),
            )
            self.attentions[modality] = nn.Sequential(
                nn.Linear(hidden_dim, projection_dim),
                nn.Tanh(),
                nn.Linear(projection_dim, 1, bias=False),
            )

    def _aggregate_bag(
        self,
        modality: str,
        bag_tensor: torch.Tensor,
        device: torch.device,
        mask: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """对单个 bag 做注意力聚合，加入温度 softmax + Top-k."""
        embedder = self.embedders[modality]
        attention_net = self.attentions[modality]

        if bag_tensor.numel() == 0:
            # 空 bag：返回 0 向量
            if modality not in self._empty_bag_warned:
                LOGGER.warning(
                    "Empty bag encountered in AttentionMILAggregator for modality '%s'. "
                    "Check WSI feature extraction and bag_meta.",
                    modality,
                )
                self._empty_bag_warned.add(modality)
            return torch.zeros(self.hidden_dim, device=device)

        feat = bag_tensor.to(device)                    # [n, feat_dim]
        embedded = embedder(feat)                       # [n, hidden_dim]

        # 注意力打分
        scores = attention_net(embedded).squeeze(-1)    # [n]

        # 温度 softmax：temperature > 1 → 分布更平缓
        scores = scores / self.temperature
        weights = torch.softmax(scores, dim=-1)         # [n]

        # Top-k：只保留前 k% 的 patch，再归一化
        if self.topk_ratio < 1.0 and weights.numel() > 1:
            k = max(1, int(weights.numel() * self.topk_ratio))
            topk_vals, topk_idx = torch.topk(weights, k)
            new_w = torch.zeros_like(weights)
            new_w[topk_idx] = torch.softmax(topk_vals, dim=0)
            weights = new_w                              # [n]

        # 加权求和得到 bag 表征
        aggregated = torch.einsum("n,nd->d", weights, embedded)  # [hidden_dim]
        return aggregated

    def output_dim(self) -> int:
        return self.hidden_dim

