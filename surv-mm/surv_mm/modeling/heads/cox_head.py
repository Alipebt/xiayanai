from __future__ import annotations

import torch
from torch import nn


class CoxHead(nn.Module):
    """Cox 部分对数似然头部，单层线性且无偏置。"""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)
