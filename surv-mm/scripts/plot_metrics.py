#!/usr/bin/env python3
"""从 metrics.csv 生成训练曲线图（四张单图 + 一张 2x2 总览图）。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("错误: 需要安装 matplotlib: pip install matplotlib")
    exit(1)


def load_metrics(csv_path: Path) -> List[Dict[str, str]]:
    """从 CSV 文件加载指标数据。"""
    metrics: List[Dict[str, str]] = []
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            metrics.append(row)
    return metrics


def collect_series(
    metrics: List[Dict[str, str]],
    metric_name: str,
) -> Tuple[List[float], List[float]]:
    """收集指定指标的时间序列数据。"""
    epochs: List[float] = []
    values: List[float] = []

    for row in metrics:
        if metric_name not in row:
            continue

        val = row[metric_name]
        if val == "" or val is None:
            continue

        try:
            val_float = float(val)
        except (ValueError, TypeError):
            continue

        # 如果没有 epoch 字段，则按顺序自动编号
        epoch_str = row.get("epoch", None)
        try:
            epoch = float(epoch_str) if epoch_str not in ("", None) else float(len(epochs))
        except (ValueError, TypeError):
            epoch = float(len(epochs))

        epochs.append(epoch)
        values.append(val_float)

    return epochs, values


def plot_series(
    epochs: List[float],
    values: List[float],
    ylabel: str,
    title: str,
    ax=None,
) -> None:
    """在给定的 Axes 上绘制一条时间序列（如果 ax 为 None 则新建图像）。"""
    if not epochs or not values:
        # 调用者负责打印 warning，这里只什么都不画
        return

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
        own_fig = True
    else:
        own_fig = False

    ax.plot(epochs, values, marker="o", markersize=3, linewidth=1.5, alpha=0.7)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel(ylabel.replace("_", " ").title(), fontsize=12)
    ax.set_title(title.replace("_", " ").title(), fontsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)

    if own_fig:
        fig.tight_layout()
        return  # 保存由调用者完成
    # 如果是使用外部 fig 的子图，这里不做 tight_layout，由总图统一处理


def save_single_plot(
    epochs: List[float],
    values: List[float],
    output: Path,
    metric_name: str,
) -> None:
    """为单个 metric 生成单图并保存。"""
    if not epochs or not values:
        print(f"警告: {metric_name} 没有数据，跳过绘图")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    plot_series(
        epochs,
        values,
        ylabel=metric_name,
        title=f"{metric_name} over epochs",
        ax=ax,
    )
    fig.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存: {output}")


def main():
    parser = argparse.ArgumentParser(description="从 metrics.csv 生成训练曲线图")
    parser.add_argument(
        "csv_path",
        type=str,
        help="metrics.csv 文件路径",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="输出目录（默认与 CSV 文件同目录）",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    if not csv_path.exists():
        print(f"错误: 文件不存在: {csv_path}")
        exit(1)

    output_dir = Path(args.output_dir) if args.output_dir else csv_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = load_metrics(csv_path)
    if not metrics:
        print("错误: CSV 文件为空")
        exit(1)

    # 想要绘制的 metric 及对应输出文件名
    metric_names = [
        "train_cindex",
        "train_loss",
        "val_cindex",
        "val_loss",
    ]
    metric_to_filename = {
        name: output_dir / f"{name}.png" for name in metric_names
    }

    # 先收集所有数据，避免重复遍历 CSV
    series: Dict[str, Tuple[List[float], List[float]]] = {}
    for metric_name in metric_names:
        epochs, values = collect_series(metrics, metric_name)
        series[metric_name] = (epochs, values)

    # 1）生成 4 张单独的图
    for metric_name, file_path in metric_to_filename.items():
        epochs, values = series[metric_name]
        if epochs and values:
            save_single_plot(epochs, values, file_path, metric_name)
        else:
            print(f"警告: {metric_name} 没有数据")

    # 2）生成一张 2x2 总览图（如果至少有一个 metric 有数据）
    if any(series[m][0] and series[m][1] for m in metric_names):
        fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)
        axes_flat = axes.flatten()

        for ax, metric_name in zip(axes_flat, metric_names):
            epochs, values = series[metric_name]
            if epochs and values:
                plot_series(
                    epochs,
                    values,
                    ylabel=metric_name,
                    title=metric_name,
                    ax=ax,
                )
            else:
                # 没有数据的子图简单标注一下
                ax.text(
                    0.5,
                    0.5,
                    f"No data for\n{metric_name}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    alpha=0.7,
                )
                ax.set_axis_off()

        fig.tight_layout()
        overview_path = output_dir / "metrics_overview.png"
        fig.savefig(overview_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"已保存总览图: {overview_path}")
    else:
        print("警告: 所有 metric 都没有数据，跳过总览图绘制")


if __name__ == "__main__":
    main()
