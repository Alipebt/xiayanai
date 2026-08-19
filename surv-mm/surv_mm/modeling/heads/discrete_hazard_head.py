from __future__ import annotations

from typing import Iterable, List

import torch
from torch import nn


class DiscreteHazardHead(nn.Module):
    """用于离散时间生存预测的 hazard 输出头。"""

    def __init__(
        self,
        in_dim: int,
        num_bins: int,
        hidden_dims: Iterable[int] | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_list: List[int] = list(hidden_dims or [])
        dims: List[int] = [in_dim, *hidden_list, num_bins]
        layers: List[nn.Module] = []
        for i in range(len(dims) - 2):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

