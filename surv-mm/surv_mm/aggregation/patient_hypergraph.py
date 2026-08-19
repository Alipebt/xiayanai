from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from surv_mm.aggregation.hypergraph import _HypergraphEncoder


class PatientHypergraphEncoder(nn.Module):
    """
    Build a patient-level hypergraph using KNN edges and apply stacked hypergraph conv layers.
    Each patient in the current batch is treated as a node; invalid nodes (missing modality)
    are masked out before propagation.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
        k_nearest: int = 8,
        similarity: str = "cosine",
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.encoder = _HypergraphEncoder(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            k_nearest=k_nearest,
            similarity=similarity,
            pooling="mean",
            temperature=temperature,
            graph_mode="knn",
            sequential_window=1,
        )

    def forward(
        self,
        patient_feats: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            patient_feats: [B, F] tensor where B is the batch size (patients).
            mask: Optional [B] boolean tensor indicating valid patients.
        Returns:
            Enhanced patient embeddings with shape [B, hidden_dim].
        """
        if patient_feats.ndim != 2:
            raise ValueError(
                f"patient_feats 必须是二维张量 [B, F]，当前形状为 {patient_feats.shape}"
            )
        if mask is not None:
            if mask.ndim != 1 or mask.shape[0] != patient_feats.shape[0]:
                raise ValueError(
                    "mask 必须是一维且长度与 patient_feats.batch 相同"
                )
            mask_tensor = mask.to(patient_feats.device).bool()
        else:
            mask_tensor = None

        enc_out = self.encoder(patient_feats, mask=mask_tensor)
        node_feats = enc_out["node_feats"]
        if mask_tensor is not None:
            node_feats = node_feats * mask_tensor.unsqueeze(-1)
        return node_feats

    def output_dim(self) -> int:
        return self.hidden_dim


