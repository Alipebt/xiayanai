from typing import Dict, List

from surv_mm.fusion.cross_modal_attention import CrossModalAttentionFusion
from surv_mm.fusion.concat_fusion import ConcatFusion
from surv_mm.fusion.cross_modal_hypergraph import CrossModalHypergraphFusion
from surv_mm.fusion.mrepath import MRePathLikeFusion

__all__ = [
    "ConcatFusion",
    "CrossModalAttentionFusion",
    "CrossModalHypergraphFusion",
    "MRePathLikeFusion",
    "build_fusion_from_config",
]


def build_fusion_from_config(
    cfg,
    feature_dims: Dict[str, int],
    bag_info=None,
):
    aggregation_cfg = cfg.get("fusion", {})
    fusion_type = (aggregation_cfg.get("type") or "late_concat").strip().lower()
    modalities = list(cfg.modalities)
    
    if fusion_type in {"cross_modal_hg", "cross_modal_hypergraph"}:
        fusion = CrossModalHypergraphFusion(
            feature_dims=feature_dims,
            ct_modality="ct",
            wsi_modality="wsi",
            hidden_dim=aggregation_cfg.get("hidden_dim", 256),
            topk_ct=aggregation_cfg.get("topk_ct", 16),
            topk_wsi=aggregation_cfg.get("topk_wsi", 64),
            k_nearest=aggregation_cfg.get("k_nearest", 8),
            similarity=aggregation_cfg.get("similarity", "cosine"),
            dropout=aggregation_cfg.get("dropout", 0.1),
        )
    elif fusion_type in {"cross_modal", "cross_modal_attention", "cross_attention"}:
        fusion = CrossModalAttentionFusion(
            modalities=modalities,
            feature_dims=feature_dims,
            hidden_dim=aggregation_cfg.get("hidden_dim", 256),
            num_heads=aggregation_cfg.get("num_heads", 8),
            num_layers=aggregation_cfg.get("num_layers", 1),
            dropout=aggregation_cfg.get("dropout", 0.1),
            normalize=aggregation_cfg.get("normalize", True),
        )
    elif fusion_type in {"mrepath", "mrepath_like", "mrepath_fusion"}:
        fusion_dim = aggregation_cfg.get(
            "fusion_dim",
            aggregation_cfg.get("hidden_dim", 256),
        )
        weighting_hidden_dim = aggregation_cfg.get("weighting_hidden_dim", 128)
        fusion = MRePathLikeFusion(
            modality_in_dims=feature_dims,
            fusion_dim=fusion_dim,
            weighting_hidden_dim=weighting_hidden_dim,
            num_heads=aggregation_cfg.get("num_heads", 4),
            num_layers=aggregation_cfg.get("num_layers", 1),
            dim_feedforward=aggregation_cfg.get("dim_feedforward"),
            dropout=aggregation_cfg.get("dropout", 0.1),
            modalities=modalities,
        )
    else:
        fusion = ConcatFusion(
            modalities=modalities,
            feature_dims=feature_dims,
        )

    return fusion

