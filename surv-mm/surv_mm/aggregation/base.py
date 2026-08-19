from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Iterable, Optional

import torch
from torch import nn


class BaseMIL(nn.Module, ABC):
    """多实例学习（MIL）基类，定义统一的接口."""

    def __init__(
        self,
        feature_dims: Dict[str, int],
        bag_modalities: Optional[Iterable[str]] = None,
        hidden_dim: int = 128,
        temperature: float = 1.0,
        topk_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        self.bag_modalities = set(bag_modalities or [])
        self.hidden_dim = hidden_dim
        self.temperature = float(temperature)
        self.topk_ratio = float(topk_ratio)
        
        assert self.temperature > 0.0, "temperature 必须 > 0"
        assert 0.0 < self.topk_ratio <= 1.0, "topk_ratio 必须在 (0, 1]"

    @abstractmethod
    def _aggregate_bag(
        self,
        modality: str,
        bag_tensor: torch.Tensor,
        device: torch.device,
        mask: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        对单个bag进行聚合，将多个实例聚合成一个向量.
        
        Args:
            modality: 模态名称
            bag_tensor: bag中的实例特征 [n, feat_dim]
            device: 设备
            mask: [B, N] 或 [N]，标记有效实例
            coords: [B, N, 2] 或 [N, 2]，可选的空间坐标
            
        Returns:
            聚合后的bag表征向量 [hidden_dim]
        """
        pass

    @abstractmethod
    def output_dim(self) -> int:
        """返回输出维度."""
        pass

