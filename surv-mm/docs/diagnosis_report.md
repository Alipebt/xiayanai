# 模型训练问题诊断报告

> 生成日期: 2026-04-25
> 项目: surv-mm (多模态生存分析)
> 训练脚本: `scripts/40_train_cox_3dct.sh` (configs/exp/clin_wsi_3dct.yaml)

---

## 一、问题现象

模型训练集 C-index 持续上升至 0.80，但验证集和测试集 C-index 始终在 0.50 附近徘徊，接近随机猜测水平。

**典型训练曲线 (fold_01, 20260425-081130)**:

| Epoch | train_cindex | val_cindex | train_loss | val_loss |
|-------|-------------|------------|------------|----------|
| 初期 (~6)   | 0.520 | 0.525 | 1.022 | 1.077 |
| 中期 (~111) | 0.700 | 0.612 | 0.843 | 1.030 |
| 末期 (~391) | **0.801** | 0.557 | 0.568 | **1.856** |
| 最终 (~426)  | **0.797** | 0.500 | 0.701 | 1.776 |

**跨折测试集结果**:

| Fold | best_val_cindex | test_cindex | test_ibs | test_auct |
|------|-----------------|-------------|----------|-----------|
| 1 | 0.651 | 0.543 | 0.256 | 0.516 |
| 2 | 0.659 | 0.490 | 0.200 | 0.507 |

**核心症状**: 训练指标持续改善，验证/测试指标恶化 → **严重的过拟合**，而非欠拟合。

---

## 二、根因分析

### 根因 1: MRePath 单模态配置下退化为无意义的 Transformer (CRITICAL)

**位置**: `configs/exp/clin_wsi_3dct.yaml` 第 9 行

```yaml
modalities: [ct]   # 仅 CT 模态
defaults:
  - /fusion: mrepath_triple  # 但使用三模态设计的 MRePath 融合
```

**问题**: `MRePathLikeFusion` (`surv_mm/fusion/mrepath.py`) 是为三模态 (wsi, ct, clin) 设计的。在单模态配置下：

1. `DynamicModalityWeighting` 中 `self.modalities = ["ct"]` → 单元素 softmax 退化为均匀加权
2. `InteractiveAlignmentFusion` 中 `self.modalities = ["ct"]` → `tokens` shape = (B, 1, 128) → 单 token 的 Transformer 无交叉注意力可做 → 退化为简单的 Linear 投影

**单模态下 MRePath 退化为**: CT(531D) → Linear(531→128) → risk

**修复**: 单模态配置应使用 `ConcatFusion` (`surv_mm/fusion/concat_fusion.py`)，而非 `MRePathLikeFusion`。

### 根因 2: 小样本高维过拟合 (CRITICAL)

**数据规模**:

| 统计项 | 值 |
|--------|-----|
| 训练集样本数 | 206 |
| 事件数 (event=1) | ~143 (69.3%) |
| CT 特征维度 | 531 |
| 模型参数 (head) | 531→256→128→1 ≈ 83K |

**分析**: 531 维特征 + [256, 128] MLP = ~83K 可训练参数 vs 143 个事件样本。Cox 损失需要约 10-15 倍事件数的有效样本量，当前勉强够但非常紧张。模型在训练集上学到了虚假的噪声模式。

**修复**: 大幅降低模型容量 → hidden_dims: [64, 32]，提高 dropout → 0.5。

### 根因 3: 早停策略选择过拟合最轻的时刻 (CRITICAL)

**位置**: `configs/exp/clin_wsi_3dct.yaml` 第 24-30 行

```yaml
early_stopping:
  monitor: val_cindex  # 验证集 cindex 剧烈震荡 (0.44~0.65)
  mode: max
  patience: 20
```

**问题**:
1. 验证集仅 52 个样本，C-index 指标极度不稳定（方差大）
2. 早停选中 val_cindex=0.651 的时刻（step 286），但此时训练 C-index=0.756 仍在上升
3. 之后训练 C-index 继续上升到 0.80，验证 C-index 持续下降
4. 最终选择的"最优"模型仍然严重过拟合

**修复**: 改为监控 `val_loss` (更稳定)，或增加 `patience` 容忍更多波动。

### 根因 4: 正则化损失在单模态下全部失效 (MEDIUM)

**位置**: `surv_mm/modeling/pl_modules.py` 第 556-565 行

```python
if z_ct is not None and z_wsi is not None:
    contrast_loss = self._contrastive_loss(z_ct, z_wsi)
if z_joint is not None and z_ct is not None and z_wsi is not None:
    align_loss = self._align_loss(z_joint, z_ct, z_wsi)
```

- `contrast_loss`: 需要 wsi 和 ct → `z_wsi=None` → loss=0
- `align_loss`: 需要 wsi/ct/joint → `z_wsi=None` → loss=0
- `tv_loss`: 需要 ct_hg_encoder → `ct_hg.enabled=false` → loss=0

所有结构化正则化损失都为 0，只有 Cox 损失驱动学习，没有任何防止过拟合的机制。

**修复**: 加入 L2 正则化（weight_decay）或切换到包含临床特征的模态配置。

### 根因 5: 数据缺失导致零填充干扰 (MEDIUM)

**位置**: `configs/data/cohort_local_3dct.yaml` 第 15 行

```yaml
require_complete_modalities: false
```

- Master 323 患者中，有 CT 特征者 242 人 (75%)
- 无 CT 的 81 人被填充为 531 维全零向量
- 零向量通过 Linear(531→128) → 低 risk → 被预测为长生存
- 这些错误预测影响 Cox 损失的梯度方向

**修复**: 设置 `require_complete_modalities: true`，或改用仅包含有 CT 患者的 master 列表。

### 根因 6: EpochMetricsLogger 静默失败 (MEDIUM)

**位置**: `surv_mm/utils/callbacks.py` 第 154-159 行

```python
except PermissionError as e:
    return  # 静默失败
except OSError as e:
    return  # 静默失败
except Exception as e:
    return  # 静默失败
```

所有异常都被静默吞掉，导致 `metrics.csv` 文件为空（0 行），无法追踪训练曲线。

### 根因 7: metrics.py 引用未定义变量 (LOW)

**位置**: `surv_mm/modeling/metrics.py` 第 148-152 行

```python
if risk_np.size == 0:
    LOGGER.error(f"risk 包含 NaN: {risk_has_nan}, ...")  # risk_has_nan 等变量未定义
    LOGGER.error(f"time 包含 NaN: {time_has_nan}, ...")
    LOGGER.error(f"event 包含 NaN: {event_has_nan}, ...")
```

`risk_has_nan` 等变量在第 143-147 行被定义后，`risk_np` 被重新赋值，导致这些变量变成陈旧的（未定义引用）。

---

## 三、修复方案

### 修复 1: 简化模型配置 (configs/exp/clin_wsi_3dct.yaml)

- `fusion: concat` 替代 `fusion: mrepath_triple`
- `hidden_dims: [64, 32]` 替代 `[256, 128]`
- `dropout: 0.5` 替代 `0.3`
- `lr: 3e-4` 替代 `1e-3`
- `weight_decay: 1e-3` 替代 `1e-4`
- `early_stopping.monitor: val_loss` + `mode: min`

### 修复 2: 修复 EpochMetricsLogger 静默失败

增加错误日志记录。

### 修复 3: 修复 metrics.py 未定义变量

正确引用过滤后的 NaN 状态。

---

## 四、数据统计摘要

| 模态 | 特征维度 | 患者覆盖 | 备注 |
|------|---------|---------|------|
| CT (tabular) | 531 | 242/323 (75%) | 主模态，零填充 81 人 |
| WSI (tabular) | 64 | 314/323 (97%) | 未使用 |
| Clin (tabular) | 38 | 323/323 (100%) | 未使用 |
| WSI (bag) | ? | 333 bags | 未使用 |
| 全部 4 种 | - | 236/323 (73%) | 理想子集 |

---

## 五、验证修复的标准

修复后，预期训练曲线应满足：
1. **训练 C-index** 在 0.60~0.70 区间稳定（而非冲到 0.80）
2. **验证 C-index** 与训练 C-index 差距 < 0.05
3. **验证 C-index** 在后期 epoch 不持续恶化
4. **测试 C-index** 在 0.55~0.65 区间
5. `metrics.csv` 文件包含完整的 epoch 指标
