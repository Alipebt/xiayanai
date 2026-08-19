from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def compute_time_bin_edges(
    times: Sequence[float],
    strategy: str = "quantile",
    num_bins: int | None = None,
    edges: Iterable[float] | None = None,
) -> np.ndarray:
    """根据配置生成离散时间区间边界。

    Args:
        times: 训练集中原始生存时间序列。
        strategy: "quantile" | "uniform"，当未显式给定 edges 时使用。
        num_bins: 区间数量，当未显式给定 edges 时必填。
        edges: 自定义边界（包含起点与终点，长度应为 num_bins+1）。

    Returns:
        单调递增的一维 numpy 数组，形如 [t0, t1, ..., tK]，其中 K = num_bins。
        最后一个边界会被设置为 +inf，以覆盖所有样本。
    """

    times_array = np.asarray(times, dtype=float)
    if times_array.ndim != 1:
        times_array = times_array.reshape(-1)

    if edges is not None:
        edge_array = np.asarray(list(edges), dtype=float)
        if edge_array.ndim != 1 or edge_array.size < 2:
            raise ValueError("edges 至少需要两个边界")
        if not np.all(np.diff(edge_array) > 0):
            raise ValueError("edges 需严格递增")
    else:
        if num_bins is None or num_bins <= 0:
            raise ValueError("未提供 edges 时必须指定正整数 num_bins")
        strategy = strategy.lower()
        if strategy not in {"quantile", "uniform"}:
            raise ValueError(f"不支持的区间划分策略: {strategy}")
        if strategy == "quantile":
            quantiles = np.linspace(0.0, 1.0, num_bins + 1)
            edge_array = np.quantile(times_array, quantiles, method="higher")
        else:  # uniform
            t_min = float(times_array.min())
            t_max = float(times_array.max())
            edge_array = np.linspace(t_min, t_max, num_bins + 1)

        # 确保严格递增，处理重复值
        edge_array = np.maximum.accumulate(edge_array)
        for i in range(1, edge_array.size):
            if edge_array[i] <= edge_array[i - 1]:
                edge_array[i] = edge_array[i - 1] + 1e-6

    edge_array = edge_array.astype(float)
    edge_array[-1] = np.inf
    return edge_array

