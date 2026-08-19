from __future__ import annotations

import torch
import torch.nn.functional as F


def cox_partial_ll(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Breslow 方式的 Cox 部分对数似然损失（取负平均）。"""
    if risk.ndim != 1:
        risk = risk.view(-1)
    if time.ndim != 1:
        time = time.view(-1)
    if event.ndim != 1:
        event = event.view(-1)

    order = torch.argsort(time, descending=True)
    risk_sorted = risk[order]
    event_sorted = event[order]
    with torch.autocast(device_type=risk.device.type, enabled=False):
        exp_risk = torch.exp(risk_sorted.to(torch.float64)).to(risk_sorted.dtype)
    cum_sum = torch.cumsum(exp_risk, dim=0)
    log_cum_sum = torch.log(cum_sum + 1e-8)
    partial = (risk_sorted - log_cum_sum) * event_sorted
    loss = -partial.sum() / torch.clamp(event_sorted.sum(), min=1.0)
    return loss


def discrete_time_nll(
    logits: torch.Tensor,
    time_bins: torch.Tensor,
    event: torch.Tensor,
    reduce: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """离散时间生存分析的负对数似然。

    Args:
        logits: 模型输出的 raw logits，形状为 (B, K)，K 为时间区间数。
        time_bins: 每个样本对应的区间索引 (0-based)，形状为 (B,)。
        event: 事件指示 (1=发生, 0=删失)，形状为 (B,)。
        reduce: 是否对 batch 取平均，默认 True。
        eps: 数值稳定性的下界。

    Returns:
        标量 loss（若 reduce=True）或每个样本的 loss。
    """

    if logits.ndim != 2:
        raise ValueError("logits 需为二维张量 [B, K]")

    hazards = torch.sigmoid(logits).clamp(min=eps, max=1.0 - eps)
    log_hazard = torch.log(hazards)
    log_survival = torch.log1p(-hazards)

    batch_size, n_bins = hazards.shape
    time_bins = time_bins.long().clamp(min=0, max=n_bins - 1)
    event = event.float().view(-1)

    bin_indices = torch.arange(n_bins, device=hazards.device).unsqueeze(0).expand(batch_size, -1)
    mask_before_event = (bin_indices < time_bins.unsqueeze(1)).float()
    mask_until_censor = (bin_indices <= time_bins.unsqueeze(1)).float()
    mask_event = F.one_hot(time_bins, num_classes=n_bins).float()

    loglik_event = (mask_before_event * log_survival).sum(dim=1) + (mask_event * log_hazard).sum(dim=1)
    loglik_censor = (mask_until_censor * log_survival).sum(dim=1)

    loglik = event * loglik_event + (1.0 - event) * loglik_censor
    loss = -loglik
    if reduce:
        loss = loss.mean()
    return loss
