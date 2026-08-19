from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import torch
from torch import nn


class CrossModalAttentionFusion(nn.Module):
    """跨模态注意力融合，假设模态内特征已经聚合为单个向量."""

    def __init__(
        self,
        modalities: Iterable[str],
        feature_dims: Dict[str, int],
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 1,
        dropout: float = 0.1,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.modalities: List[str] = list(modalities)
        self.normalize = normalize
        self.hidden_dim = hidden_dim
        self.feature_dims = feature_dims

        self.projections = nn.ModuleDict()
        for modality in self.modalities:
            feat_dim = feature_dims[modality]
            if feat_dim != hidden_dim:
                self.projections[modality] = nn.Sequential(
                    nn.Linear(feat_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                )
            else:
                self.projections[modality] = nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                )

        self.num_layers = num_layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.cross_attention = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.modal_pos_embedding = nn.Parameter(
            torch.randn(len(modalities), hidden_dim) * 0.02
        )
        self.fusion_net = nn.Sequential(
            nn.Linear(hidden_dim * len(modalities), hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def output_dim(self) -> int:
        return self.hidden_dim

    def forward(
        self,
        modal_features: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None,
        bags=None,
        **kwargs,
    ) -> torch.Tensor:
        device = next(iter(modal_features.values())).device

        if mask is not None:
            if mask.device != device:
                mask = mask.to(device)

        projected_features: List[torch.Tensor] = []
        for idx, modality in enumerate(self.modalities):
            feature = modal_features[modality].to(device)
            projected = self.projections[modality](feature)

            if mask is not None:
                weight = mask[..., idx]
                while weight.dim() < projected.dim():
                    weight = weight.unsqueeze(-1)
                projected = projected * weight

            projected_features.append(projected)

        stacked = torch.stack(projected_features, dim=1)
        stacked = stacked + self.modal_pos_embedding.unsqueeze(0).to(device)

        attention_mask = None
        if mask is not None:
            attention_mask = (mask < 0.5)

        attended = self.cross_attention(
            stacked,
            src_key_padding_mask=attention_mask,
        )

        flattened = attended.view(attended.shape[0], -1)
        fused = self.fusion_net(flattened)

        if self.normalize:
            fused = torch.nn.functional.normalize(fused, p=2.0, dim=-1)

        return fused

