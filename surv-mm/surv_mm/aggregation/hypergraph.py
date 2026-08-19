from __future__ import annotations

import math
from typing import Dict, Iterable, Optional

import torch
from torch import nn
import torch.nn.functional as F

from surv_mm.aggregation.base import BaseMIL


class _HypergraphConv(nn.Module):
    """单层超图卷积：采用 Dv^{-1/2} H D_e^{-1} H^T Dv^{-1/2} 规范化."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, V, C_in] 或 [V, C_in] 节点特征
            H: [B, E, V] 或 [E, V] 超图关联矩阵
        """
        if x.numel() == 0:
            return x
        
        # 处理单样本情况（向后兼容）
        is_batch = x.ndim == 3
        if not is_batch:
            x = x.unsqueeze(0)  # [V, C_in] -> [1, V, C_in]
            H = H.unsqueeze(0)  # [E, V] -> [1, E, V]
        
        x = self.linear(x)

        if H.numel() == 0:
            result = self.activation(x + self.bias)
            return result if is_batch else result.squeeze(0)

        # 批处理版本：H 形状为 [B, E, V]
        dv = torch.clamp(H.sum(dim=1), min=1.0)           # [B, V]
        de = torch.clamp(H.sum(dim=2), min=1.0)           # [B, E]

        dv_inv_sqrt = dv.pow(-0.5).unsqueeze(-1)          # [B, V, 1]
        de_inv = (1.0 / de).unsqueeze(-1)                 # [B, E, 1]

        # Dv^{-1/2} X
        norm_x = x * dv_inv_sqrt                          # [B, V, C_out]
        # H (Dv^{-1/2} X)
        edge_feat = torch.bmm(H, norm_x)                  # [B, E, C_out]
        # De^{-1} *
        edge_feat = edge_feat * de_inv
        # H^T *
        node_feat = torch.bmm(H.transpose(1, 2), edge_feat)  # [B, V, C_out]
        # Dv^{-1/2} *
        node_feat = node_feat * dv_inv_sqrt

        node_feat = self.dropout(node_feat)
        result = self.activation(node_feat + self.bias)
        return result if is_batch else result.squeeze(0)


class _HypergraphEncoder(nn.Module):
    """将 bag 内的 patch 表示为超图并堆叠多层超图卷积."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        k_nearest: int,
        similarity: str,
        pooling: str,
        temperature: float,
        graph_mode: str = "knn",
        sequential_window: int = 2,
    ) -> None:
        super().__init__()
        num_layers = max(1, num_layers)
        dims = [in_dim] + [hidden_dim] * num_layers
        self.layers = nn.ModuleList(
            _HypergraphConv(dims[i], dims[i + 1], dropout=dropout) for i in range(num_layers)
        )
        self.k_nearest = max(1, k_nearest)
        self.similarity = similarity
        self.pooling = pooling
        self.temperature = temperature
        self.graph_mode = graph_mode.lower()
        self.sequential_window = max(1, sequential_window)
        
        # 验证 graph_mode
        if self.graph_mode not in {"knn", "sequential", "combined", "spatial", "knn_spatial"}:
            raise ValueError(
                f"graph_mode 必须是 'knn'、'sequential'、'combined'、'spatial' 或 'knn_spatial'，当前为 {graph_mode}"
            )
        
        # 如果使用 attention pooling，添加 attention 网络
        if self.pooling == "attention":
            self.attention_net = nn.Sequential(
                nn.Linear(hidden_dim, 128),
                nn.Tanh(),
                nn.Linear(128, 1)
            )
        else:
            self.attention_net = None

    def forward(
        self,
        bag_tensor: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            bag_tensor: [B, N, F] 或 [N, F] 节点特征
            mask: [B, N] 或 None，1 表示有效节点，0 表示填充
        Returns:
            字典，包含：
            - 'bag_repr': [B, hidden_dim] 或 [hidden_dim] 聚合后的 bag 表示
            - 'node_feats': [B, N, hidden_dim] 或 [N, hidden_dim] 节点特征
            - 'attn_weights': [B, N] 或 [N] 注意力权重（如果使用 attention pooling）
        """
        # 处理单样本情况（向后兼容）
        is_batch = bag_tensor.ndim == 3
        if not is_batch:
            bag_tensor = bag_tensor.unsqueeze(0)  # [N, F] -> [1, N, F]
            if mask is not None:
                mask = mask.unsqueeze(0)  # [N] -> [1, N]
            if coords is not None and coords.ndim == 2:
                coords = coords.unsqueeze(0)  # [N, 2] -> [1, N, 2]
        
        B, N, feat_dim = bag_tensor.shape
        device = bag_tensor.device
        
        if bag_tensor.numel() == 0:
            hidden_dim = self.layers[-1].bias.shape[0]
            result = torch.zeros((B, hidden_dim), device=device)
            attn_weights = torch.zeros((B, N), device=device) if N > 0 else torch.zeros((B, 0), device=device)
            return {
                'bag_repr': result if is_batch else result.squeeze(0),
                'node_feats': torch.zeros((B, N, hidden_dim), device=device) if is_batch else torch.zeros((N, hidden_dim), device=device),
                'attn_weights': attn_weights if is_batch else attn_weights.squeeze(0),
            }

        # 如果没有提供 mask，假设所有节点都有效
        if mask is None:
            mask = torch.ones(B, N, device=device, dtype=torch.bool)
        else:
            mask = mask.bool()

        if coords is not None:
            if coords.shape[0] != B or coords.shape[1] != N:
                raise ValueError("coords 形状必须与 bag_tensor 对齐")
            coords = coords.to(device, non_blocking=True)
        feats = bag_tensor
        H = self._build_incidence(feats, mask, coords=coords)
        x = feats
        for layer in self.layers:
            x = layer(x, H)

        # 应用 mask 到 pooling：只对有效节点进行 pooling
        attn_weights = None
        if self.pooling == "attention":
            # Gated Attention Pooling
            # 计算注意力分数
            attn_scores = self.attention_net(x).squeeze(-1)  # [B, N]
            # 对 padding 节点应用 -inf mask
            attn_scores_masked = attn_scores.clone()
            attn_scores_masked[~mask] = float('-inf')
            # Softmax 归一化（安全处理全 -inf 行）
            attn_weights = F.softmax(attn_scores_masked, dim=1)  # [B, N]
            # 处理全 -inf 行产生的 NaN：替换为均匀权重
            nan_rows = torch.isnan(attn_weights).any(dim=1)  # [B]
            if nan_rows.any():
                uniform = (mask.float() / mask.sum(dim=1, keepdim=True).clamp(min=1.0))
                attn_weights = torch.where(nan_rows.unsqueeze(1), uniform, attn_weights)
            # 加权求和
            pooled = torch.sum(attn_weights.unsqueeze(-1) * x, dim=1)  # [B, hidden_dim]
        elif self.pooling == "mean":
            # 对于 mean pooling，需要除以有效节点数
            x_masked = x * mask.unsqueeze(-1)  # [B, N, hidden_dim]
            pooled = x_masked.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, hidden_dim]
        elif self.pooling == "lse":  # log-sum-exp pooling
            x_masked = x.clone()
            x_masked[~mask.unsqueeze(-1).expand_as(x)] = float('-inf')
            pooled = torch.logsumexp(x_masked / self.temperature, dim=1) * self.temperature  # [B, hidden_dim]
            # 处理全 -inf 的情况
            pooled = torch.nan_to_num(pooled, nan=0.0, posinf=0.0, neginf=0.0)
        else:  # default max
            x_masked = x.clone()
            x_masked[~mask] = float('-inf')
            pooled, _ = x_masked.max(dim=1)  # [B, hidden_dim]
        
        # 如果使用非 attention pooling，创建均匀权重用于 TV loss 计算（可选）
        if attn_weights is None:
            attn_weights = mask.float() / mask.sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, N]
        
        result = {
            'bag_repr': pooled if is_batch else pooled.squeeze(0),
            'node_feats': x if is_batch else x.squeeze(0),
            'attn_weights': attn_weights if is_batch else attn_weights.squeeze(0),
        }
        return result

    def _build_incidence(
        self,
        feats: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        根据 patch 特征构造超图关联矩阵。
        
        Args:
            feats: [B, N, D] 节点特征
            mask: [B, N] 掩码，1 表示有效节点，0 表示填充
        Returns:
            [B, N, N] 超图关联矩阵（批处理版本）或 [N, N]（单样本版本）
            对于 'combined' 模式，返回 [B, N, 2*N] 或 [N, 2*N]
        """
        # 处理单样本情况（向后兼容）
        is_batch = feats.ndim == 3
        if not is_batch:
            feats = feats.unsqueeze(0)  # [N, D] -> [1, N, D]
            if mask is not None:
                mask = mask.unsqueeze(0)  # [N] -> [1, N]
            if coords is not None and coords.ndim == 2:
                coords = coords.unsqueeze(0)
        
        B, N, D = feats.shape
        device = feats.device
        
        # 如果没有提供 mask，假设所有节点都有效
        if mask is None:
            mask = torch.ones(B, N, device=device, dtype=torch.bool)
        else:
            mask = mask.bool()
        
        # 处理特殊情况
        if N == 1:
            result = torch.ones(B, 1, 1, device=device)
            return result if is_batch else result.squeeze(0)
        
        if self.graph_mode == "sequential":
            H = self._build_sequential_incidence(B, N, mask, device, feats.dtype)
        elif self.graph_mode == "combined":
            H_knn = self._build_knn_incidence(feats, mask, True)  # 始终使用批处理模式
            H_seq = self._build_sequential_incidence(B, N, mask, device, feats.dtype)
            # 连接两个矩阵：H_knn [B, N, N] 和 H_seq [B, N, N] -> [B, 2*N, N]
            # 超图卷积期望 H 的形状为 [B, E, V]，其中 E 是超边数，V 是节点数
            # 在 combined 模式下，每个节点有两个超边（KNN 和 sequential），所以 E = 2*N
            H = torch.cat([H_knn, H_seq], dim=1)  # [B, 2*N, N]
        elif self.graph_mode == "spatial":
            if coords is None:
                raise ValueError("graph_mode=spatial 需要提供 coords")
            H = self._build_spatial_incidence(coords, mask, feats.dtype, True)
        elif self.graph_mode == "knn_spatial":
            if coords is None:
                raise ValueError("graph_mode=knn_spatial 需要提供 coords")
            H_knn = self._build_knn_incidence(feats, mask, True)
            H_spatial = self._build_spatial_incidence(coords, mask, feats.dtype, True)
            H = torch.cat([H_knn, H_spatial], dim=1)
        else:  # default "knn"
            H = self._build_knn_incidence(feats, mask, True)  # 始终使用批处理模式
        
        return H
    
    def _build_knn_incidence(self, feats: torch.Tensor, mask: torch.Tensor, is_batch: bool) -> torch.Tensor:
        """
        构建基于 KNN 的超图关联矩阵。
        
        Args:
            feats: [B, N, D] 节点特征
            mask: [B, N] 掩码
            is_batch: 是否为批处理模式
        Returns:
            [B, N, N] 或 [N, N] 超图关联矩阵
        """
        B, N, D = feats.shape
        device = feats.device
        
        # 计算相似度矩阵 [B, N, N]
        if self.similarity == "cosine":
            normalized = F.normalize(feats, dim=-1)  # [B, N, D]
            sim = torch.bmm(normalized, normalized.transpose(1, 2))  # [B, N, N]
        else:
            # 余弦之外使用欧氏距离 -> 转为相似度
            dist = torch.cdist(feats, feats, p=2)  # [B, N, N]
            sim = torch.exp(-dist)  # 距离转相似度
        
        # 创建掩码矩阵：防止填充节点被选为邻居，也防止填充节点有边
        mask_mat = mask.unsqueeze(2) * mask.unsqueeze(1)  # [B, N, N]
        
        # 将对角线设为 0（节点不与自己连接，除非只有一个节点）
        eye = torch.eye(N, device=device, dtype=torch.bool).unsqueeze(0).expand(B, -1, -1)
        mask_mat = mask_mat & (~eye)
        
        # 应用掩码：将无效位置的相似度设为 -inf
        sim_masked = sim.clone()
        sim_masked[~mask_mat] = float('-inf')
        
        k = min(self.k_nearest, N)
        
        # 批处理 top-k 选择
        topk_values, topk_indices = torch.topk(sim_masked, k, dim=-1)  # [B, N, k]
        
        # 向量化构建 H 矩阵
        H = torch.zeros(B, N, N, device=device, dtype=feats.dtype)
        
        # 过滤掉 -inf 值（无效邻居）
        valid_mask = topk_values > float('-inf')  # [B, N, k]
        
        # 对 topk_values 应用 softmax（只对有效值）
        topk_values_for_softmax = topk_values.clone()
        topk_values_for_softmax[~valid_mask] = float('-inf')
        
        # 对每个节点的 top-k 值应用 softmax，并在无效位置置 0
        topk_weights = F.softmax(topk_values_for_softmax, dim=-1)  # [B, N, k]
        # 处理全 -inf 行产生的 NaN
        topk_weights = torch.nan_to_num(topk_weights, nan=0.0)
        topk_weights = torch.where(
            valid_mask,
            topk_weights,
            torch.zeros_like(topk_weights),
        )
        
        # 使用 scatter_add 将权重填充到 H 矩阵
        H = H.scatter_add_(
            dim=2,
            index=topk_indices,
            src=topk_weights
        )
        
        # 确保填充节点对应的行和列都是 0
        mask_expanded = mask.unsqueeze(2) * mask.unsqueeze(1)  # [B, N, N]
        H = H * mask_expanded
        
        return H if is_batch else H.squeeze(0)
    
    def _build_spatial_incidence(
        self,
        coords: torch.Tensor,
        mask: Optional[torch.Tensor],
        dtype: torch.dtype,
        is_batch: bool,
    ) -> torch.Tensor:
        """
        基于坐标空间的 KNN 超图构建。
        """
        if coords.ndim == 2:
            coords = coords.unsqueeze(0)
        B, N, _ = coords.shape
        device = coords.device
        
        if mask is None:
            mask = torch.ones(B, N, device=device, dtype=torch.bool)
        else:
            mask = mask.bool()
        
        if N == 1:
            result = torch.ones(B, 1, 1, device=device, dtype=dtype)
            return result if is_batch else result.squeeze(0)
        
        dist = torch.cdist(coords, coords)  # [B, N, N]
        mask_mat = mask.unsqueeze(2) * mask.unsqueeze(1)
        eye = torch.eye(N, device=device, dtype=torch.bool).unsqueeze(0).expand(B, -1, -1)
        mask_mat = mask_mat & (~eye)
        dist_masked = dist.clone()
        dist_masked[~mask_mat] = float("inf")
        
        k = min(max(1, self.k_nearest), max(1, N - 1))
        topk_dist, topk_idx = torch.topk(dist_masked, k, dim=-1, largest=False)
        valid_mask = torch.isfinite(topk_dist)
        sim = -topk_dist
        sim[~valid_mask] = float("-inf")
        topk_weights = F.softmax(sim, dim=-1)
        topk_weights = torch.where(
            valid_mask,
            topk_weights,
            torch.zeros_like(topk_weights),
        )
        
        H = torch.zeros(B, N, N, device=device, dtype=dtype)
        H = H.scatter_add_(dim=2, index=topk_idx, src=topk_weights)
        mask_expanded = mask.unsqueeze(2) * mask.unsqueeze(1)
        H = H * mask_expanded
        return H if is_batch else H.squeeze(0)
    
    def _build_sequential_incidence(self, B: int, N: int, mask: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """
        向量化构建基于序列（Z轴连续性）的超图关联矩阵。
        节点 i 连接到节点 [i-k, ..., i+k]（滑动窗口）。
        """
        k = self.sequential_window
        
        # 1. 构建带状矩阵的基础 (Band Matrix)
        # 我们想要 H[i, j] = 1 当且仅当 |i - j| <= k
        # 生成索引矩阵
        indices = torch.arange(N, device=device)
        # [N, 1] - [1, N] -> [N, N] 差值矩阵
        diff_matrix = torch.abs(indices.unsqueeze(1) - indices.unsqueeze(0))
        
        # 生成基础连接矩阵 (排除对角线自环，因为代码后面逻辑是 neighbors 不含 i)
        # base_H: [N, N]
        base_H = ((diff_matrix <= k) & (diff_matrix > 0)).to(dtype)
        
        # 归一化权重：每一行的和作为分母 (均匀权重)
        # row_sum: [N, 1]
        row_sum = base_H.sum(dim=1, keepdim=True).clamp(min=1.0)
        base_H = base_H / row_sum
        
        # 2. 扩展到 Batch 并应用 Mask
        # H: [B, N, N]
        H = base_H.unsqueeze(0).expand(B, -1, -1).clone()
        
        # 3. 严格应用 Mask 过滤
        # 只有当 i 和 j 都有效时，连接才存在
        # mask_mat[b, i, j] = 1 如果 i,j 都是有效节点
        mask_mat = mask.unsqueeze(2) * mask.unsqueeze(1)  # [B, N, N]
        
        # 将无效连接置为 0
        H = H * mask_mat.to(dtype)
        
        # 4. 处理孤立节点 (没有邻居的情况)
        # 如果某行全为 0 (除了padding节点)，说明它没有邻居 (比如 k=0 或 mask 导致)
        # 这里为了鲁棒性，可以给它加上自环 (可选，保持和你原代码一致)
        # 你原代码逻辑：如果 neighbors 为空，连接自身。
        # 在矩阵视角下，如果 H[b, i, :] 全为 0 且 i 是有效节点，则 H[b, i, i] = 1
        
        # 检查每行的和
        row_sums = H.sum(dim=2) # [B, N]
        # 找到孤立的有效节点
        isolated_mask = (row_sums == 0) & (mask == 1) # [B, N]
        
        if isolated_mask.any():
            # 添加自环
            # 构造对角线索引
            batch_idx, node_idx = isolated_mask.nonzero(as_tuple=True)
            H[batch_idx, node_idx, node_idx] = 1.0
            
        return H


class HypergraphMILAggregator(BaseMIL):
    """
    基于超图卷积的 bag 聚合器：仅依赖 patch 特征，不需要坐标信息。
    """

    def __init__(
        self,
        feature_dims: Dict[str, int],
        bag_modalities: Optional[Iterable[str]] = None,
        hidden_dim: int = 256,
        num_layers: int = 3,
        dropout: float = 0.1,
        temperature: float = 1.0,
        topk_ratio: float = 1.0,
        k_nearest: int = 8,
        similarity: str = "cosine",
        pooling: str = "max",
        graph_mode: str = "knn",
        sequential_window: int = 2,
    ) -> None:
        super().__init__(
            feature_dims=feature_dims,
            bag_modalities=bag_modalities,
            hidden_dim=hidden_dim,
            temperature=temperature,
            topk_ratio=topk_ratio,
        )

        if not self.bag_modalities:
            raise ValueError("HypergraphMILAggregator 至少需要一个 bag 模态（例如 WSI）。")

        pooling = pooling.lower()
        if pooling not in {"max", "mean", "lse", "attention"}:
            raise ValueError("pooling 仅支持 'max'、'mean'、'lse' 或 'attention'")

        self.encoders = nn.ModuleDict()
        for modality in self.bag_modalities:
            feat_dim = feature_dims.get(modality)
            if feat_dim is None or feat_dim <= 0:
                raise ValueError(f"模态 {modality} 缺少有效的特征维度，当前为 {feat_dim}")
            # 对于 CT 模态，默认使用 sequential 模式；对于其他模态，使用 knn 模式
            modality_graph_mode = graph_mode
            if isinstance(graph_mode, dict):
                modality_graph_mode = graph_mode.get(modality, "knn")
            elif modality == "ct" and graph_mode == "knn":
                # 如果全局设置为 knn 但当前是 CT 模态，可以自动切换到 sequential
                # 这里保持原样，让用户显式配置
                pass
            
            self.encoders[modality] = _HypergraphEncoder(
                in_dim=feat_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                k_nearest=k_nearest,
                similarity=similarity,
                pooling=pooling,
                temperature=temperature,
                graph_mode=modality_graph_mode,
                sequential_window=sequential_window,
            )

    def _aggregate_bag(
        self,
        modality: str,
        bag_tensor: torch.Tensor,
        device: torch.device,
        mask: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        encoder = self.encoders[modality]
        bag = bag_tensor.to(device, non_blocking=True)
        if mask is not None:
            mask = mask.to(device, non_blocking=True)
        coord_tensor = None
        if coords is not None:
            coord_tensor = coords.to(device, non_blocking=True)
        return encoder(bag, mask=mask, coords=coord_tensor)

    def output_dim(self) -> int:
        return self.hidden_dim

