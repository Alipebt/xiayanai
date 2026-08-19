from __future__ import annotations

from typing import Dict, List, Optional

import torch
from torch import nn

from surv_mm.aggregation.hypergraph import _HypergraphEncoder


class CrossModalHypergraphFusion(nn.Module):
    """
    使用 Top-K 节点构建跨模态超图，并输出 [z_ct, z_wsi, z_joint] 融合表示。
    """

    def __init__(
        self,
        feature_dims: Dict[str, int],
        ct_modality: str = "ct",
        wsi_modality: str = "wsi",
        hidden_dim: int = 256,
        topk_ct: int = 16,
        topk_wsi: int = 64,
        k_nearest: int = 8,
        similarity: str = "cosine",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ct_modality = ct_modality
        self.wsi_modality = wsi_modality
        self.hidden_dim = hidden_dim

        self.ct_dim = feature_dims[ct_modality]
        self.wsi_dim = feature_dims[wsi_modality]

        self.ct_proj = (
            nn.Linear(self.ct_dim, hidden_dim)
            if self.ct_dim != hidden_dim
            else nn.Identity()
        )
        self.wsi_proj = (
            nn.Linear(self.wsi_dim, hidden_dim)
            if self.wsi_dim != hidden_dim
            else nn.Identity()
        )

        self.cross_encoder = _HypergraphEncoder(
            in_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=1,
            dropout=dropout,
            k_nearest=k_nearest,
            similarity=similarity,
            pooling="mean",
            temperature=1.0,
            graph_mode="knn",
            sequential_window=2,
        )

        self.topk_ct = topk_ct
        self.topk_wsi = topk_wsi

    def output_dim(self) -> int:
        return self.ct_dim + self.wsi_dim + self.hidden_dim

    def _select_topk(
        self,
        node_feats: torch.Tensor,
        attn: torch.Tensor,
        mask: torch.Tensor,
        k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        根据注意力权重选择 Top-K 节点，并返回对应的掩码。
        """
        device = node_feats.device
        B, N, D = node_feats.shape
        k = max(0, min(k, N))

        if k == 0:
            zeros = torch.zeros(B, 0, D, device=device, dtype=node_feats.dtype)
            zeros_mask = torch.zeros(B, 0, device=device, dtype=torch.bool)
            return zeros, zeros_mask

        attn_masked = attn.clone()
        attn_masked = attn_masked.masked_fill(~mask, float("-inf"))

        _, topk_idx = torch.topk(attn_masked, k=k, dim=1)
        idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, D)
        gathered = torch.gather(node_feats, 1, idx_exp)

        sel_nodes = torch.zeros(B, k, D, device=device, dtype=node_feats.dtype)
        sel_nodes[:, :k] = gathered

        valid_counts = mask.sum(dim=1).clamp(max=k)
        sel_mask = torch.arange(k, device=device).unsqueeze(0) < valid_counts.unsqueeze(1)
        sel_nodes = sel_nodes.masked_fill(~sel_mask.unsqueeze(-1), 0.0)
        return sel_nodes, sel_mask

    def _fallback(
        self,
        z_ct: torch.Tensor,
        z_wsi: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B = z_ct.size(0)
        device = z_ct.device
        dtype = z_ct.dtype
        z_joint = torch.zeros(B, self.hidden_dim, device=device, dtype=dtype)
        fused = torch.cat([z_ct, z_wsi, z_joint], dim=-1)
        return {"fused": fused, "z_ct": z_ct, "z_wsi": z_wsi, "z_joint": z_joint}

    def forward(
        self,
        modal_features: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None,
        bags: Optional[Dict[str, List[torch.Tensor]]] = None,
        aggregator_outputs: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    ) -> Dict[str, torch.Tensor]:
        z_ct = modal_features[self.ct_modality]
        z_wsi = modal_features[self.wsi_modality]
        device = z_ct.device

        if (
            aggregator_outputs is None
            or aggregator_outputs.get(self.ct_modality) is None
            or aggregator_outputs.get(self.wsi_modality) is None
        ):
            return self._fallback(z_ct, z_wsi)

        ct_out = aggregator_outputs[self.ct_modality]
        wsi_out = aggregator_outputs[self.wsi_modality]

        required_keys = ("node_feats", "attn_weights", "mask")
        if any(ct_out.get(k) is None for k in required_keys) or any(
            wsi_out.get(k) is None for k in required_keys
        ):
            return self._fallback(z_ct, z_wsi)

        ct_nodes = ct_out["node_feats"]
        wsi_nodes = wsi_out["node_feats"]
        ct_attn = ct_out["attn_weights"]
        wsi_attn = wsi_out["attn_weights"]
        ct_mask = ct_out["mask"].bool()
        wsi_mask = wsi_out["mask"].bool()

        ct_sel, ct_sel_mask = self._select_topk(
            ct_nodes, ct_attn, ct_mask, self.topk_ct
        )
        wsi_sel, wsi_sel_mask = self._select_topk(
            wsi_nodes, wsi_attn, wsi_mask, self.topk_wsi
        )

        ct_sel = self.ct_proj(ct_sel)
        wsi_sel = self.wsi_proj(wsi_sel)

        all_nodes = torch.cat([ct_sel, wsi_sel], dim=1)
        all_mask = torch.cat([ct_sel_mask, wsi_sel_mask], dim=1)

        cross_out = self.cross_encoder(all_nodes, mask=all_mask)
        z_joint = cross_out["bag_repr"].to(device)

        fused = torch.cat([z_ct, z_wsi, z_joint], dim=-1)
        return {"fused": fused, "z_ct": z_ct, "z_wsi": z_wsi, "z_joint": z_joint}

