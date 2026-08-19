"""MIL aggregation modules for bag-level feature aggregation."""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

from .attention import AttentionMILAggregator
from .base import BaseMIL
from .hypergraph import HypergraphMILAggregator
from .transformer import TransMILAggregator

__all__ = [
    "BaseMIL",
    "AttentionMILAggregator",
    "TransMILAggregator",
    "HypergraphMILAggregator",
    "build_bag_aggregator",
]


def _normalize_type(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    value = value.strip().lower()
    return value or None


def build_bag_aggregator(
    aggregator_cfg: Optional[Dict],
    feature_dims: Dict[str, int],
    bag_modalities: Iterable[str],
    default_hidden_dim: int,
) -> Tuple[Optional[BaseMIL], Optional[int]]:
    """Instantiate a MIL aggregator (if requested) for the provided bag modalities."""
    if not aggregator_cfg:
        return None, None

    agg_type = _normalize_type(aggregator_cfg.get("type"))
    if agg_type in {None, "none", "identity"}:
        return None, None

    modalities = [m for m in bag_modalities if m in feature_dims]
    if not modalities:
        return None, None

    params = aggregator_cfg.get("config") or {}
    hidden_dim = int(params.get("hidden_dim", default_hidden_dim))
    temperature = float(params.get("temperature", params.get("mil_temperature", 1.0)))
    topk_ratio = float(params.get("topk_ratio", params.get("mil_topk_ratio", 1.0)))

    if agg_type in {"transmil", "transformer"}:
        aggregator = TransMILAggregator(
            feature_dims=feature_dims,
            bag_modalities=modalities,
            hidden_dim=hidden_dim,
            num_heads=int(params.get("mil_num_heads", params.get("num_heads", 4))),
            num_layers=int(params.get("mil_num_layers", params.get("num_layers", 2))),
            dropout=float(params.get("mil_dropout", params.get("dropout", 0.1))),
            temperature=temperature,
            topk_ratio=topk_ratio,
            use_positional_encoding=bool(params.get("use_positional_encoding", False)),
            normalize_out=bool(params.get("normalize_out", True)),
        )
    elif agg_type in {"attention", "abmil"}:
        projection_dim = int(
            params.get(
                "projection_dim",
                params.get("mil_projection_dim", max(1, hidden_dim // 2)),
            )
        )
        aggregator = AttentionMILAggregator(
            feature_dims=feature_dims,
            bag_modalities=modalities,
            hidden_dim=hidden_dim,
            projection_dim=projection_dim,
            temperature=temperature,
            topk_ratio=topk_ratio,
        )
    elif agg_type == "hypergraph":
        aggregator = HypergraphMILAggregator(
            feature_dims=feature_dims,
            bag_modalities=modalities,
            hidden_dim=hidden_dim,
            num_layers=int(params.get("mil_num_layers", params.get("num_layers", 3))),
            dropout=float(params.get("mil_dropout", params.get("dropout", 0.1))),
            temperature=temperature,
            topk_ratio=topk_ratio,
            k_nearest=int(params.get("k_nearest", 8)),
            similarity=params.get("similarity", "cosine"),
            pooling=params.get("pooling", "max"),
            graph_mode=params.get("graph_mode", "knn"),  # 新增：图构建模式
            sequential_window=int(params.get("sequential_window", 2)),  # 新增：sequential 模式的窗口大小
        )
    else:
        raise ValueError(f"Unsupported aggregator type: {aggregator_cfg.get('type')}")

    return aggregator, aggregator.output_dim()

