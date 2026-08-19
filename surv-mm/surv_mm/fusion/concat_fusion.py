from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import torch
from torch import nn


class ConcatFusion(nn.Module):
    """纯拼接融合：直接将各模态特征拼接，支持通过 mask 处理缺失模态。"""

    def __init__(
        self,
        modalities: Iterable[str],
        feature_dims: Dict[str, int],
    ) -> None:
        super().__init__()
        self.modalities: List[str] = list(modalities)
        self.feature_dims = feature_dims

    def output_dim(self) -> int:
        return sum(self.feature_dims[m] for m in self.modalities)

    def forward(
        self,
        modal_features: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None,
        bags: Optional[Dict[str, List[torch.Tensor]]] = None,
        **kwargs,
    ) -> torch.Tensor:
        features: List[torch.Tensor] = []
        for idx, modality in enumerate(self.modalities):
            feature = modal_features[modality]
            if mask is not None:
                weight = mask[..., idx]
                while weight.dim() < feature.dim():
                    weight = weight.unsqueeze(-1)
                feature = feature * weight
            features.append(feature)
        return torch.cat(features, dim=-1)
