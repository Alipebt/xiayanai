"""
MRePath-style modality fusion for multimodal survival analysis.

This module implements dynamic modality weighting and interactive alignment fusion
for three modalities: WSI (pathology), CT, and clinical data.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import nn


class DynamicModalityWeighting(nn.Module):
    """
    MRePath-style dynamic weighting for 3 modalities (wsi, ct, clin).

    This module computes modality-specific weights using a combination of
    mono-confidence (individual modality confidence) and holo-confidence
    (holistic confidence considering all modalities).

    Inputs:
        feats: dict[str, Tensor], e.g. {"wsi": z_wsi, "ct": z_ct, "clin": z_clin}.
               Each tensor can be of shape (B, D) or (B, T, D). If T is present,
               we pool over T (mean) before feeding into the MLP.

    Outputs:
        weights: dict[str, Tensor] with scalar weights per modality (B, 1)
        weighted_feats: dict[str, Tensor] with the same shape as the input,
                       but multiplied by the corresponding weight along the feature dimension.
    """

    def __init__(
        self,
        modality_dims: Dict[str, int],
        hidden_dim: int = 128,
    ) -> None:
        """
        Initialize the dynamic modality weighting module.

        Args:
            modality_dims: dict[str, int], input dimension for each modality,
                          e.g. {"wsi": 256, "ct": 256, "clin": 64}
            hidden_dim: int, hidden dimension for the MLP that computes mono-confidence
        """
        super().__init__()
        self.modality_dims = modality_dims
        self.modalities = list(modality_dims.keys())
        self.hidden_dim = hidden_dim

        # Create MLP for each modality to compute mono-confidence
        self.mono_mlps = nn.ModuleDict()
        for modality, in_dim in modality_dims.items():
            self.mono_mlps[modality] = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

    def forward(
        self, feats: Dict[str, torch.Tensor]
    ) -> tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Compute dynamic weights and apply them to features.

        Args:
            feats: dict[str, Tensor], input features for each modality.
                   Each tensor can be (B, D) or (B, T, D).

        Returns:
            weights: dict[str, Tensor], scalar weights per modality (B, 1)
            weighted_feats: dict[str, Tensor], weighted features with same shape as input
        """
        # Step 1: Pool features if needed and compute mono-confidence
        mono_scores: List[torch.Tensor] = []

        for modality in self.modalities:
            if modality not in feats:
                raise ValueError(f"Missing modality '{modality}' in input features")

            x = feats[modality]  # (B, D) or (B, T, D)

            # Pool over temporal dimension if present
            if x.dim() == 3:
                p_m = x.mean(dim=1)  # (B, D)
            else:
                p_m = x  # (B, D)

            # Compute mono-confidence: MLP -> softplus
            s_m = self.mono_mlps[modality](p_m)  # (B, 1)
            s_m = F.softplus(s_m)  # (B, 1), ensures positivity
            mono_scores.append(s_m)

        # Step 2: Stack mono-confidence scores
        s = torch.cat(mono_scores, dim=-1)  # (B, 3)

        # Step 3: Compute holo-confidence
        eps = 1e-8
        log_s = torch.log(s + eps)  # (B, 3)
        sum_log = log_s.sum(dim=-1, keepdim=True)  # (B, 1)
        h = log_s / (sum_log + eps)  # (B, 3), sums to 1 along dim=-1

        # Step 4: Combine mono + holo and apply softmax
        logits = s + h  # (B, 3)
        weights_all = torch.softmax(logits, dim=-1)  # (B, 3)

        # Step 5: Split weights back to dict
        weights = {}
        for i, modality in enumerate(self.modalities):
            weights[modality] = weights_all[:, i : i + 1]  # (B, 1)

        # Step 6: Apply weights to original features
        weighted_feats = {}
        for modality in self.modalities:
            x = feats[modality]
            w = weights[modality]  # (B, 1)

            # Broadcast weight along feature dimension (and temporal if present)
            if x.dim() == 3:
                # (B, T, D) -> broadcast (B, 1) to (B, 1, 1) then multiply
                w = w.unsqueeze(-1)  # (B, 1, 1)
            weighted_feats[modality] = x * w

        return weights, weighted_feats


class InteractiveAlignmentFusion(nn.Module):
    """
    A simple interactive alignment fusion over modality tokens.

    This module uses a small Transformer encoder to allow each modality token
    to attend to the others, enabling cross-modal interaction.

    Inputs:
        feats: dict[str, Tensor] with modality-level features after weighting,
               all of shape (B, D) (assume we have already pooled bag features).

    Outputs:
        fused: Tensor of shape (B, D), obtained as the mean of the 3 output tokens
        per_modality: dict[str, Tensor] with updated modality-specific tokens,
                     shape (B, D) for each.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        num_layers: int = 1,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        modalities: list[str] | None = None,
    ) -> None:
        """
        Initialize the interactive alignment fusion module.

        Args:
            dim: int, feature dimension (all modalities should have this dimension)
            num_heads: int, number of attention heads for the Transformer
            num_layers: int, number of Transformer encoder layers
            dim_feedforward: int, feedforward dimension (default: 4 * dim)
            dropout: float, dropout rate
            modalities: list[str], fixed modality order (default: ["wsi", "ct", "clin"])
        """
        super().__init__()
        self.dim = dim
        self.modalities = modalities or ["wsi", "ct", "clin"]
        self.num_modalities = len(self.modalities)

        if dim_feedforward is None:
            dim_feedforward = 4 * dim

        # Create Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(
        self, feats: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Apply interactive alignment fusion.

        Args:
            feats: dict[str, Tensor], modality features, each of shape (B, D)

        Returns:
            fused: Tensor of shape (B, D), mean-pooled fused representation
            per_modality: dict[str, Tensor], updated modality tokens, each (B, D)
        """
        # Stack modality features into tokens
        tokens_list = []
        for modality in self.modalities:
            if modality not in feats:
                raise ValueError(f"Missing modality '{modality}' in input features")
            tokens_list.append(feats[modality])

        tokens = torch.stack(tokens_list, dim=1)  # (B, 3, D)

        # Apply Transformer encoder
        tokens_fused = self.encoder(tokens)  # (B, 3, D)

        # Extract per-modality outputs
        per_modality = {
            modality: tokens_fused[:, i, :]
            for i, modality in enumerate(self.modalities)
        }

        # Fused representation: mean pooling over modalities
        z_fused = tokens_fused.mean(dim=1)  # (B, D)

        return z_fused, per_modality


class MRePathLikeFusion(nn.Module):
    """
    Wrapper that combines DynamicModalityWeighting + InteractiveAlignmentFusion.

    This module provides a complete fusion pipeline:
    1. Projects each modality to a common fusion_dim if needed
    2. Applies dynamic modality weighting
    3. Applies interactive alignment fusion
    4. Returns the fused representation and per-modality outputs

    Inputs:
        feats: dict[str, Tensor], e.g. {"wsi": z_wsi, "ct": z_ct, "clin": z_clin}.
               Each tensor can be (B, D) or (B, T, D).

    Outputs:
        z_fused: Tensor of shape (B, fusion_dim), ready for the survival head
        per_modality: dict[str, Tensor] with updated modality tokens, each (B, fusion_dim)
    """

    def __init__(
        self,
        modality_in_dims: Dict[str, int],
        fusion_dim: int = 128,
        weighting_hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 1,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        modalities: list[str] | None = None,
    ) -> None:
        """
        Initialize the MRePath-like fusion module.

        Args:
            modality_in_dims: dict[str, int], input dimensions for each modality,
                             e.g. {"wsi": 256, "ct": 256, "clin": 64}
            fusion_dim: int, common hidden dimension for fusion
            weighting_hidden_dim: int, hidden dimension for the weighting MLP
            num_heads: int, number of attention heads for the Transformer
            num_layers: int, number of Transformer encoder layers
            dim_feedforward: int, feedforward dimension (default: 4 * fusion_dim)
            dropout: float, dropout rate
            modalities: list[str], fixed modality order (default: ["wsi", "ct", "clin"])
        """
        super().__init__()
        if not modality_in_dims:
            raise ValueError("modality_in_dims 不能为空")

        default_modalities = list(modality_in_dims.keys())
        self.modalities = modalities or default_modalities
        missing = [m for m in self.modalities if m not in modality_in_dims]
        if missing:
            raise ValueError(
                f"以下模态缺少输入维度: {missing}. "
                "请在 modality_in_dims 中提供对应维度。"
            )

        self.modality_in_dims = modality_in_dims
        self.fusion_dim = fusion_dim

        # Projection layers: project each modality to fusion_dim if needed
        self.projections = nn.ModuleDict()
        for modality in self.modalities:
            in_dim = modality_in_dims[modality]
            if in_dim == fusion_dim:
                self.projections[modality] = nn.Identity()
            else:
                self.projections[modality] = nn.Linear(in_dim, fusion_dim)

        # Dynamic modality weighting (operates on fusion_dim)
        weighting_dims = {m: fusion_dim for m in self.modalities}
        self.weighting = DynamicModalityWeighting(
            modality_dims=weighting_dims,
            hidden_dim=weighting_hidden_dim,
        )

        # Interactive alignment fusion
        self.alignment = InteractiveAlignmentFusion(
            dim=fusion_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            modalities=self.modalities,
        )
        self._last_weights: Optional[Dict[str, torch.Tensor]] = None
        self._last_per_modality: Optional[Dict[str, torch.Tensor]] = None

    def forward(
        self,
        feats: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None,  # unused, kept for API parity
        bags: Optional[Dict[str, List[torch.Tensor]]] = None,  # unused
        **_: object,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Apply the complete fusion pipeline.

        Args:
            feats: dict[str, Tensor], input features for each modality.
                   Each tensor can be (B, D) or (B, T, D).
            mask: unused placeholder to match CrossModalAttentionFusion API.
            bags: unused placeholder kept for compatibility.

        Returns:
            z_fused: Tensor of shape (B, fusion_dim), fused representation
            per_modality: dict[str, Tensor], updated modality tokens, each (B, fusion_dim)
        """
        # Step 1: Project each modality to fusion_dim if needed
        projected_feats = {}
        for modality in self.modalities:
            if modality not in feats:
                raise ValueError(f"Missing modality '{modality}' in input features")

            x = feats[modality]  # (B, D) or (B, T, D)

            # Apply projection
            if x.dim() == 3:
                # (B, T, D_in) -> (B, T, fusion_dim)
                B, T, D = x.shape
                x_flat = x.reshape(B * T, D)
                x_proj = self.projections[modality](x_flat)
                x_proj = x_proj.reshape(B, T, self.fusion_dim)
            else:
                # (B, D_in) -> (B, fusion_dim)
                x_proj = self.projections[modality](x)

            projected_feats[modality] = x_proj

        # Step 2: Apply dynamic modality weighting
        weights, weighted_feats = self.weighting(projected_feats)
        self._last_weights = weights

        # Step 3: Pool weighted features if needed (for alignment fusion)
        pooled_feats = {}
        for modality in self.modalities:
            x = weighted_feats[modality]
            if x.dim() == 3:
                # (B, T, D) -> (B, D), mean pooling
                pooled_feats[modality] = x.mean(dim=1)
            else:
                pooled_feats[modality] = x

        # Step 4: Apply interactive alignment fusion
        z_fused, per_modality = self.alignment(pooled_feats)
        self._last_per_modality = per_modality

        return z_fused, per_modality

    def output_dim(self) -> int:
        """Return the fusion output dimension."""
        return self.fusion_dim

