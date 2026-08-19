from __future__ import annotations

from typing import Iterable, List

import torch
from torch import nn


class MLPSurv(nn.Module):
    """多层感知机风险预测头。"""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Iterable[int],
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        dims: List[int] = [in_dim, *hidden_dims]
        layers: List[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(dims[-1], 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
