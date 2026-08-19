from __future__ import annotations

import logging
from typing import Dict, Iterable

import numpy as np
import torch
from lifelines.utils import concordance_index

LOGGER = logging.getLogger(__name__)


def _compute_baseline_hazard(time: np.ndarray, event: np.ndarray, hr: np.ndarray) -> Dict[float, float]:
    order = np.argsort(time)
    unique_times = []
    cumulative = []
    h0 = 0.0
    for t in np.unique(time[event == 1]):
        risk_set = hr[time >= t].sum()
        if risk_set <= 0:
            continue
        events_at_t = event[(time == t)].sum()
        h0 += events_at_t / risk_set
        unique_times.append(t)
        cumulative.append(h0)
    return dict(zip(unique_times, cumulative))


def _baseline_to_array(baseline: Dict[float, float], eval_times: Iterable[float]) -> np.ndarray:
    times = np.array(sorted(baseline.keys()))
    values = np.array([baseline[t] for t in times])
    results = np.zeros(len(eval_times))
    for idx, t in enumerate(eval_times):
        mask = times <= t
        if mask.any():
            results[idx] = values[mask][-1]
        else:
            results[idx] = 0.0
    return results


def _analyze_concordance_pairs(
    time_np: np.ndarray,
    risk_np: np.ndarray,
    event_np: np.ndarray,
    max_pairs_to_log: int = 10
) -> None:
    """分析并输出真实排序和预测排序的详细对比情况。"""
    n = len(time_np)
    if n < 2:
        LOGGER.info("样本数少于2，无法计算排序对比")
        return

    # 创建患者索引
    indices = np.arange(n)

    # 真实排序：按生存时间排序（时间短的排前面）
    true_order = np.argsort(time_np)
    true_rank = np.empty_like(true_order)
    true_rank[true_order] = np.arange(n)

    # 预测排序：按风险评分排序（风险高的排前面）
    pred_order = np.argsort(-risk_np)  # 降序排列，风险高的在前面
    pred_rank = np.empty_like(pred_order)
    pred_rank[pred_order] = np.arange(n)

    LOGGER.info("=" * 80)
    LOGGER.info("真实排序 vs 预测排序对比 (样本按真实生存时间升序排列)")
    LOGGER.info(f"{'索引':<6} {'真实时间':<12} {'事件':<6} {'真实排名':<10} {'风险评分':<12} {'预测排名':<10} {'排名差异':<10}")
    LOGGER.info("-" * 80)

    # 按真实生存时间排序输出
    for idx in true_order[:min(n, 20)]:  # 只输出前20个样本
        rank_diff = true_rank[idx] - pred_rank[idx]
        LOGGER.info(
            f"{idx:<6} {time_np[idx]:<12.2f} {int(event_np[idx]):<6} "
            f"{true_rank[idx]:<10} {risk_np[idx]:<12.4f} {pred_rank[idx]:<10} {rank_diff:<+10}"
        )

    LOGGER.info("-" * 80)

    # 找出可比较的患者对并分析
    LOGGER.info("\n可比较患者对分析 (最多显示 %d 对):", max_pairs_to_log)
    LOGGER.info(f"{'患者i':<8} {'患者j':<8} {'时间i':<10} {'时间j':<10} {'风险i':<10} {'风险j':<10} {'是否正确':<10}")
    LOGGER.info("-" * 80)

    logged_pairs = 0
    correct_count = 0
    total_comparable = 0

    for i in range(n):
        for j in range(i + 1, n):
            # 检查是否可比较
            is_comparable = False
            if event_np[i] == 1 and event_np[j] == 1:
                # 两个都发生事件
                is_comparable = time_np[i] != time_np[j]
            elif event_np[i] == 1 and event_np[j] == 0:
                # i 发生事件，j 删失
                is_comparable = time_np[i] < time_np[j]
            elif event_np[i] == 0 and event_np[j] == 1:
                # i 删失，j 发生事件
                is_comparable = time_np[j] < time_np[i]

            if is_comparable:
                total_comparable += 1
                # 真实排序：生存时间短的应该先发生事件
                true_order_correct = time_np[i] < time_np[j]
                # 预测排序：风险高的应该先发生事件
                pred_order_correct = risk_np[i] > risk_np[j]
                # 是否一致
                is_correct = true_order_correct == pred_order_correct

                if is_correct:
                    correct_count += 1

                if logged_pairs < max_pairs_to_log:
                    LOGGER.info(
                        f"{i:<8} {j:<8} {time_np[i]:<10.2f} {time_np[j]:<10.2f} "
                        f"{risk_np[i]:<10.4f} {risk_np[j]:<10.4f} {'✓' if is_correct else '✗':<10}"
                    )
                    logged_pairs += 1

    LOGGER.info("-" * 80)
    if total_comparable > 0:
        cindex_manual = correct_count / total_comparable
        LOGGER.info(f"可比较对总数: {total_comparable}, 正确排序数: {correct_count}")
        LOGGER.info(f"手动计算 C-index: {cindex_manual:.4f}")
    LOGGER.info("=" * 80)


def cindex_and_ibs(
    risk: torch.Tensor,
    time: torch.Tensor,
    event: torch.Tensor,
    eval_times: Iterable[float] | None = None,
    verbose: bool = True,
    max_pairs_to_log: int = 10,
) -> Dict[str, float]:
    risk_np = risk.detach().cpu().numpy().astype(np.float64)
    time_np = time.detach().cpu().numpy().astype(np.float64)
    event_np = event.detach().cpu().numpy().astype(np.float64)
    mask = np.isfinite(risk_np) & np.isfinite(time_np) & np.isfinite(event_np)
    if not mask.all():
        risk_np = risk_np[mask]
        time_np = time_np[mask]
        event_np = event_np[mask]
    if risk_np.size == 0:
        # 在过滤后重新检查 NaN/Inf 状态
        risk_has_nan = np.isnan(risk.detach().cpu().numpy()).any()
        risk_has_inf = np.isinf(risk.detach().cpu().numpy()).any()
        time_has_nan = np.isnan(time.detach().cpu().numpy()).any()
        time_has_inf = np.isinf(time.detach().cpu().numpy()).any()
        event_has_nan = np.isnan(event.detach().cpu().numpy()).any()
        event_has_inf = np.isinf(event.detach().cpu().numpy()).any()
        LOGGER.error("所有验证样本都被过滤掉，原因：")
        LOGGER.error(f"risk 包含 NaN: {risk_has_nan}, risk 包含 Inf: {risk_has_inf}")
        LOGGER.error(f"time 包含 NaN: {time_has_nan}, time 包含 Inf: {time_has_inf}")
        LOGGER.error(f"event 包含 NaN: {event_has_nan}, event 包含 Inf: {event_has_inf}")
        raise ValueError("所有验证样本的指标计算都被过滤掉（存在 NaN/Inf）")

    # 输出详细的排序对比分析
    if verbose and risk_np.size > 0:
        _analyze_concordance_pairs(time_np, risk_np, event_np, max_pairs_to_log=max_pairs_to_log)

    cindex_value = concordance_index(time_np, -risk_np, event_np)

    if eval_times is None:
        eval_times = np.linspace(time_np.min(), time_np.max(), num=20)
    else:
        eval_times = np.array(list(eval_times))

    hr = np.exp(risk_np)
    baseline = _compute_baseline_hazard(time_np, event_np, hr)
    baseline_values = _baseline_to_array(baseline, eval_times)

    surv_probs = np.exp(-np.outer(hr, baseline_values))
    event_probs = 1.0 - surv_probs

    brier_scores = []
    auc_scores = []
    for t_idx, t_val in enumerate(eval_times):
        observed = (time_np <= t_val) & (event_np == 1)
        pred_event = event_probs[:, t_idx]
        brier = np.mean((observed.astype(float) - pred_event) ** 2)
        brier_scores.append(brier)
        unique_labels = np.unique(observed)
        if unique_labels.size == 2:
            from sklearn.metrics import roc_auc_score

            auc_scores.append(roc_auc_score(observed, pred_event))
        else:
            auc_scores.append(float("nan"))

    ibs = float(np.nanmean(brier_scores))
    auct = float(np.nanmean(auc_scores))
    return {
        "cindex": float(cindex_value),
        "ibs": ibs,
        "auct": auct,
    }
