from __future__ import annotations

import csv
import logging
import math
from pathlib import Path
from typing import Iterable, Optional

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None
import torch
from pytorch_lightning.callbacks import Callback

logger = logging.getLogger(__name__)


def _to_float(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item()
    if isinstance(value, (float, int)):
        return float(value)
    return value


class PerStageMetricsLogger(Callback):
    """分 stage 记录指标的 Callback，训练结束后统一写出三个 CSV 文件：

    - train_metrics.csv  — 每个 train epoch 结束后追加一行
    - val_metrics.csv    — 每个 val epoch 结束后追加一行
    - test_metrics.csv   — test 结束后追加一行

    训练过程中所有行缓存在内存，列集合在训练结束后确定，
    确保每个 CSV 的 header 与实际列数完全匹配。
    """

    STAGE_FILES = {
        "train": "train_metrics.csv",
        "val":   "val_metrics.csv",
        "test":  "test_metrics.csv",
    }
    STAGE_PREFIXES = {
        "train": "train_",
        "val":   "val_",
        "test":  "test_",
    }

    def __init__(
        self,
        output_dir: Path,
        metric_keys: Optional[Iterable[str]] = None,
    ) -> None:
        super().__init__()
        self.output_dir = Path(output_dir)
        self.metrics_dir = self.output_dir / "metrics"
        self.metric_keys = list(metric_keys) if metric_keys is not None else None
        self._rows: dict[str, list[dict]] = {
            "train": [], "val": [], "test": []
        }

    # ─── internal helpers ────────────────────────────────────────────────────

    def _collect_metrics(self, metrics: dict) -> dict:
        row = {}
        if self.metric_keys is None:
            for key in sorted(metrics.keys()):
                if key.startswith(("train_", "val_", "test_")):
                    row[key] = _to_float(metrics[key])
        else:
            for key in self.metric_keys:
                if key in metrics:
                    row[key] = _to_float(metrics[key])
        return row

    def _append_row(self, stage: str, row: dict) -> None:
        prefix = self.STAGE_PREFIXES[stage]
        row = {k: v for k, v in row.items() if k.startswith(prefix) or k == "epoch"}
        if self.metric_keys:
            row = {k: v for k, v in row.items() if k in self.metric_keys or k == "epoch"}
        if not row:
            return
        self._rows[stage].append(row)

    def _flush(self) -> None:
        """将缓存的行写出到 CSV 文件。"""
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

        for stage, rows in self._rows.items():
            if not rows:
                continue

            fpath = self.metrics_dir / self.STAGE_FILES[stage]

            # 收集所有列并排序
            all_cols_set = {"epoch"}
            for row in rows:
                all_cols_set.update(row.keys())
            all_cols = sorted(all_cols_set, key=lambda x: (x != "epoch", x))

            try:
                with fpath.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=all_cols, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(rows)
                logger.info(f"  保存 {fpath.name}，{len(rows)} 行，列: {all_cols}")
            except PermissionError as e:
                logger.error(f"权限错误，无法写入 {fpath}: {e}")
            except OSError as e:
                logger.error(f"IO错误，写入 {fpath}: {e}")
            except Exception as e:
                logger.error(f"写入 {fpath} 失败: {e}")

    # ─── lifecycle ──────────────────────────────────────────────────────────

    def on_fit_start(self, trainer, pl_module) -> None:  # type: ignore[override]
        for key in self._rows:
            self._rows[key].clear()
        logger.info(f"PerStageMetricsLogger: 输出目录 {self.output_dir}")

    # ─── train epoch ─────────────────────────────────────────────────────────

    def on_train_epoch_end(self, trainer, pl_module) -> None:  # type: ignore[override]
        epoch = trainer.current_epoch
        row = self._collect_metrics(trainer.callback_metrics)
        if not row:
            logger.warning(
                f"  epoch {epoch}: train 指标为空，"
                f"callback_keys={list(trainer.callback_metrics.keys())}"
            )
            return
        row["epoch"] = epoch
        self._append_row("train", row)

    # ─── validation epoch ───────────────────────────────────────────────────

    def on_validation_epoch_end(self, trainer, pl_module) -> None:  # type: ignore[override]
        epoch = trainer.current_epoch
        row = self._collect_metrics(trainer.callback_metrics)
        val_metrics = {k: v for k, v in row.items() if k.startswith("val_")}
        if not val_metrics:
            logger.debug(f"  validation epoch {epoch}: val 指标为空")
            return
        row["epoch"] = epoch
        self._append_row("val", row)

    # ─── test ───────────────────────────────────────────────────────────────

    def on_test_epoch_end(self, trainer, pl_module) -> None:  # type: ignore[override]
        row = self._collect_metrics(trainer.callback_metrics)
        if not row:
            logger.warning(
                f"  test: 指标为空，callback_keys={list(trainer.callback_metrics.keys())}"
            )
            return
        row["epoch"] = trainer.current_epoch
        self._append_row("test", row)
        logger.info(f"  test  | test_cindex={row.get('test_cindex', 'N/A')}")

    # ─── flush & plot ───────────────────────────────────────────────────────

    def on_fit_end(self, trainer, pl_module) -> None:  # type: ignore[override]
        self._flush()

    def on_test_end(self, trainer, pl_module) -> None:  # type: ignore[override]
        """test stage 在单独流程中，在其自己的 on_test_epoch_end 已收集，这里直接 flush。"""
        self._flush()

    # ─── plotting ───────────────────────────────────────────────────────────

    @staticmethod
    def _collect_series(csv_path: Path, metric_name: str):
        if not csv_path.exists():
            return [], []
        try:
            import pandas as pd
            df = pd.read_csv(csv_path)
            if metric_name not in df.columns:
                return [], []
            epochs = df["epoch"].tolist()
            vals = df[metric_name].tolist()
            # 成对过滤 NaN，保证长度一致
            paired = [(e, v) for e, v in zip(epochs, vals) if not math.isnan(v)]
            if not paired:
                return [], []
            epochs, vals = zip(*paired)
            return list(epochs), list(vals)
        except Exception:
            return [], []

    @staticmethod
    def _save_plot(epochs, values, output: Path, title: str, ylabel: str) -> None:
        if not epochs or not values or plt is None:
            return
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(epochs, values, marker="o", linewidth=1.5)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
        fig.tight_layout()
        fig.savefig(output, dpi=150)
        plt.close(fig)
        logger.info(f"  生成曲线图: {output.name}")

    def plot(self) -> None:
        """根据 CSV 生成训练曲线图。"""
        if plt is None:
            logger.warning("matplotlib 未安装，跳过生成训练曲线图。")
            return

        metrics_to_plot = [
            ("train_loss", self.metrics_dir / "train_metrics.csv"),
            ("val_cindex", self.metrics_dir / "val_metrics.csv"),
            ("val_loss",   self.metrics_dir / "val_metrics.csv"),
        ]

        for metric_name, csv_path in metrics_to_plot:
            epochs, values = self._collect_series(csv_path, metric_name)
            if not epochs:
                continue
            name_base = metric_name.replace("train_", "").replace("val_", "")
            prefix = "train" if "train" in metric_name else "val"
            output = self.metrics_dir / f"{prefix}_{name_base}.png"
            self._save_plot(epochs, values, output, f"{metric_name} over epochs", metric_name)
