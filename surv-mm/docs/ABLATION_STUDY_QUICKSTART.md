# 消融实验快速入门

本指南帮助你快速设置和运行模态消融实验。

## 快速开始

### 1. 单模态实验

```bash
# WSI 单模态（严格模式）
python train.py --config-name ablation_wsi_only_strict

# CT 单模态（严格模式）
python train.py modalities=[ct] data.require_complete_modalities=true

# Clin 单模态（严格模式）
python train.py modalities=[clin] data.require_complete_modalities=true
```

### 2. 双模态实验

```bash
# WSI + CT（宽松模式）
python train.py --config-name ablation_wsi_ct_loose

# WSI + Clin（严格模式）
python train.py modalities=[wsi,clin] data.require_complete_modalities=true fusion.type=cross_modal

# CT + Clin（严格模式）
python train.py modalities=[ct,clin] data.require_complete_modalities=true fusion.type=cross_modal
```

### 3. 三模态实验

```bash
# WSI + CT + Clin（严格模式）
python train.py --config-name ablation_all_modalities_strict

# WSI + CT + Clin（宽松模式）
python train.py modalities=[wsi,ct,clin] data.require_complete_modalities=false fusion.type=cross_modal
```

---

## 命令行覆盖

你可以在命令行中覆盖任何配置：

```bash
# 改变模态完整性要求
python train.py --config-name ablation_wsi_only_strict data.require_complete_modalities=false

# 改变融合方式
python train.py modalities=[wsi,ct] fusion.type=late_concat

# 改变 bag 使用情况（如果不想用 bag 特征）
python train.py modalities=[wsi] data.features.bags.wsi=null

# 改变 batch size 和 learning rate
python train.py batch_size=64 optimizer.lr=1e-3

# 改变交叉验证 fold 数
python train.py cv.folds=10
```

---

## 完整消融实验流程示例

### 场景：比较所有模态组合

**目标**：公平比较 7 种模态组合（3个单模态 + 3个双模态 + 1个三模态）

**策略**：使用严格模式（`require_complete_modalities: true`），确保所有实验使用相同的患者子集

```bash
#!/bin/bash
# ablation_experiments.sh

# 设置公共参数
COMMON="data.require_complete_modalities=true seed=42 cv.folds=5"

# 单模态
echo "Running single-modality experiments..."
python train.py modalities=[wsi] fusion.type=late_concat $COMMON
python train.py modalities=[ct] fusion.type=late_concat $COMMON
python train.py modalities=[clin] fusion.type=late_concat $COMMON

# 双模态
echo "Running dual-modality experiments..."
python train.py modalities=[wsi,ct] fusion.type=cross_modal $COMMON
python train.py modalities=[wsi,clin] fusion.type=cross_modal $COMMON
python train.py modalities=[ct,clin] fusion.type=cross_modal $COMMON

# 三模态
echo "Running tri-modality experiment..."
python train.py modalities=[wsi,ct,clin] fusion.type=cross_modal $COMMON

echo "All experiments completed!"
```

---

## 结果分析

运行完成后，检查以下内容：

### 1. 数据统计

在每个实验的日志中查找：

```
模态完整性过滤: 500 -> 342 患者 (移除了 158 个缺失模态的患者)
```

**确保所有实验使用相同数量的患者！**

### 2. 性能指标

从 CSV 结果文件中提取 C-index 和 IBS：

```bash
# 查看所有实验的 C-index
grep "test_cindex" results/*/metrics.csv
```

### 3. 创建对比表格

| 模态组合 | 患者数 | C-index (mean±std) | IBS (mean±std) |
|---------|--------|-------------------|----------------|
| WSI     | 342    | 0.65 ± 0.03       | 0.18 ± 0.02    |
| CT      | 342    | 0.62 ± 0.04       | 0.20 ± 0.03    |
| Clin    | 342    | 0.60 ± 0.03       | 0.21 ± 0.02    |
| WSI+CT  | 342    | 0.68 ± 0.03       | 0.16 ± 0.02    |
| WSI+Clin| 342    | 0.67 ± 0.03       | 0.17 ± 0.02    |
| CT+Clin | 342    | 0.64 ± 0.04       | 0.19 ± 0.03    |
| WSI+CT+Clin | 342 | **0.71 ± 0.02**  | **0.14 ± 0.02** |

---

## 常见问题

### Q1: 如何知道有多少患者同时具有所有模态？

**方法 1**：先运行一次三模态实验，查看日志：
```bash
python train.py modalities=[wsi,ct,clin] data.require_complete_modalities=true
# 查看日志输出：模态完整性过滤: 500 -> 342 患者
```

**方法 2**：使用 Python 脚本检查：
```python
import pandas as pd

master = pd.read_csv("data/interim/master.csv")
wsi_meta = pd.read_parquet("data/features/wsi_bags_conch_titan_meta.parquet")
ct_meta = pd.read_parquet("data/features/ct_bags_resnet18_meta.parquet")
clin_feats = pd.read_parquet("data/features/clin/clin_feats.parquet")

wsi_patients = set(wsi_meta['patient_id'].astype(str))
ct_patients = set(ct_meta['patient_id'].astype(str))
clin_patients = set(clin_feats['patient_id'].astype(str))

complete = wsi_patients & ct_patients & clin_patients
print(f"同时具有 WSI, CT, Clin 的患者数: {len(complete)}")
```

### Q2: 严格模式下数据太少怎么办？

**选项 1**：切换到宽松模式（`require_complete_modalities: false`）
- 优点：数据量多
- 缺点：不同实验的患者可能不同，影响公平性

**选项 2**：完善数据收集
- 补充缺失的模态数据
- 或者重新定义实验范围（只用有完整数据的患者子集）

**选项 3**：混合策略
- 单模态和双模态实验用宽松模式（最大化数据）
- 三模态实验用严格模式（确保质量）
- 但要注意：这样比较结果时需要说明数据量差异

### Q3: 如何处理不同融合方式的消融？

可以结合模态消融和融合消融：

```bash
# WSI+CT, 使用简单拼接
python train.py modalities=[wsi,ct] fusion.type=late_concat data.require_complete_modalities=true

# WSI+CT, 使用交叉注意力
python train.py modalities=[wsi,ct] fusion.type=cross_modal data.require_complete_modalities=true

# WSI+CT, 使用 MRePath 融合
python train.py modalities=[wsi,ct] fusion.type=mrepath data.require_complete_modalities=true
```

---

## 高级用法

### 自定义实验配置

如果你需要更复杂的配置，创建自己的 YAML 文件：

```yaml
# configs/exp/my_ablation.yaml
defaults:
  - /data: cohort_local
  - /model: deepsurv
  - /fusion: cross_modal
  - _self_

modalities: [wsi, ct]

data:
  require_complete_modalities: true
  # 可以覆盖其他数据配置
  splits:
    seed: 123
    ratios: {train: 0.6, val: 0.2, test: 0.2}

fusion:
  num_layers: 3
  hidden_dim: 512

model:
  hidden_dims: [512, 256, 128]
  dropout: 0.3

optimizer:
  name: adamw
  lr: 1e-3
  weight_decay: 1e-4

trainer:
  max_epochs: 500
  
# ... 其他自定义参数 ...
```

然后运行：
```bash
python train.py --config-name my_ablation
```

---

## 总结

1. **严格模式**（`require_complete_modalities: true`）：推荐用于消融实验
2. **宽松模式**（`require_complete_modalities: false`）：推荐用于实际应用
3. **命令行覆盖**：灵活调整任何参数
4. **日志检查**：确保所有实验使用相同的患者数量
5. **结果对比**：创建表格比较不同模态组合的性能

