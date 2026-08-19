# 模态缺失处理指南

本文档说明如何在多模态生存分析框架中处理模态缺失的情况。

## 核心机制：Mask

### Mask 的工作原理

在 `MultiModalSurvDataset` 中，每个样本都会生成一个 **mask 张量**，用于标记每个模态的可用性：

```python
mask = [1.0, 0.0, 1.0]  # 例如：clin存在, wsi缺失, ct存在
```

- **mask=1.0**：该模态的数据存在
- **mask=0.0**：该模态的数据缺失，用零向量填充

### Mask 在融合模块中的使用

#### 1. ConcatFusion（简单拼接）

```python
# 缺失模态的特征被零化后再拼接
feature = feature * mask_value
concat_result = torch.cat([clin_feat, wsi_feat, ct_feat], dim=-1)
```

#### 2. CrossModalAttentionFusion（交叉注意力）

```python
# 缺失模态在注意力计算中被屏蔽
attention_mask = (mask < 0.5)  # 将缺失模态标记为True
attended = self.cross_attention(stacked, src_key_padding_mask=attention_mask)
```

这样，注意力机制会自动忽略缺失的模态，只在存在的模态之间进行交互。

---

## 配置选项：require_complete_modalities

### 位置
在 `configs/data/cohort_local.yaml` 中添加：

```yaml
# 模态完整性要求：true=只用所有模态都有的病人；false=允许模态缺失（用mask处理）
require_complete_modalities: false
```

### 两种模式

#### 模式 1：宽松模式（`require_complete_modalities: false`，默认）

**特点**：
- 允许患者缺失部分模态
- 使用 mask 机制处理缺失模态
- **数据量多**，但模型需要学习处理缺失情况

**适用场景**：
- 数据量较少时，需要充分利用所有患者
- 研究模态缺失对模型性能的影响
- 实际临床应用中，可能某些患者只有部分检查数据

**示例**：
```yaml
# configs/data/cohort_local.yaml
require_complete_modalities: false
```

训练 wsi-ct-clin 三模态模型时，即使某些患者缺失 wsi，也会被包含在训练集中。

#### 模式 2：严格模式（`require_complete_modalities: true`）

**特点**：
- 只使用所有所需模态都完整的患者
- 自动过滤掉任一模态缺失的患者
- **数据量少**，但数据质量高

**适用场景**：
- 消融实验，需要公平比较不同模态组合
- 数据量充足，可以牺牲部分样本换取数据完整性
- 研究多模态融合的上限性能

**示例**：
```yaml
# configs/data/cohort_local.yaml
require_complete_modalities: true
```

训练 wsi-ct-clin 三模态模型时，只有同时具有 wsi、ct、clin 数据的患者才会被使用。

---

## 消融实验指南

### 实验设计

假设你要做以下消融实验：
1. 单模态：wsi-only, clin-only, ct-only
2. 双模态：wsi-ct, wsi-clin, ct-clin
3. 三模态：wsi-ct-clin

### 推荐策略

#### 策略 A：严格模式（推荐用于公平比较）

**配置**：
```yaml
require_complete_modalities: true
```

**优点**：
- 所有实验使用相同的患者子集
- 消融结果可直接比较，不受数据量差异影响
- 模态组合的性能差异纯粹来自模型能力

**步骤**：
1. 先运行 wsi-ct-clin 三模态实验，确定有多少患者同时具有三种模态
2. 所有单模态和双模态实验都使用这个患者子集
3. 比较不同模态组合的性能

**示例**：
```bash
# 三模态（确定患者子集）
python train.py modalities=[wsi,ct,clin] data.require_complete_modalities=true

# 双模态（使用相同的患者过滤标准）
python train.py modalities=[wsi,ct] data.require_complete_modalities=true

# 单模态（使用相同的患者过滤标准）
python train.py modalities=[wsi] data.require_complete_modalities=true
```

#### 策略 B：宽松模式（用于最大化数据利用）

**配置**：
```yaml
require_complete_modalities: false
```

**优点**：
- 每个模态组合都能使用最多的可用数据
- 更接近真实临床场景
- 可以评估模型对缺失模态的鲁棒性

**缺点**：
- 不同实验的数据量不同，性能差异可能部分来自数据量差异
- 需要额外报告每个实验的有效样本数

**示例**：
```bash
# 三模态（可能只有100个患者同时有三种模态）
python train.py modalities=[wsi,ct,clin] data.require_complete_modalities=false

# 双模态（可能有150个患者有wsi和ct）
python train.py modalities=[wsi,ct] data.require_complete_modalities=false

# 单模态（可能有200个患者有wsi）
python train.py modalities=[wsi] data.require_complete_modalities=false
```

### 实验配置示例

创建不同的实验配置文件：

**1. wsi-only（严格模式）**
```yaml
# configs/exp/ablation_wsi_only_strict.yaml
defaults:
  - /data: cohort_local
  - /model: deepsurv
  - _self_

modalities: [wsi]

data:
  require_complete_modalities: true  # 只用所有模态都有的患者

fusion:
  type: late_concat

# ... 其他配置 ...
```

**2. wsi-ct（宽松模式）**
```yaml
# configs/exp/ablation_wsi_ct_loose.yaml
defaults:
  - /data: cohort_local
  - /model: deepsurv
  - _self_

modalities: [wsi, ct]

data:
  require_complete_modalities: false  # 允许其中一个模态缺失

fusion:
  type: cross_modal
  num_layers: 2
  hidden_dim: 256

# ... 其他配置 ...
```

---

## 日志输出

启用 `require_complete_modalities: true` 时，你会在日志中看到：

```
模态完整性过滤: 500 -> 342 患者 (移除了 158 个缺失模态的患者)
```

这告诉你有多少患者被过滤掉了。

---

## 注意事项

1. **Bag 模态的特殊性**：
   - 如果模态在 `data.features.bags` 中配置（如 wsi, ct），则必须有 bag 数据
   - 如果模态不在 `bags` 中（如 clin），则使用 tabular 特征

2. **过滤时机**：
   - 过滤在数据集初始化时完成，每个 split（train/val/test）独立过滤
   - 过滤后的数据集大小会在日志中报告

3. **交叉验证**：
   - 每个 fold 的 train/val/test split 会各自应用过滤
   - 不同 fold 可能有不同的有效样本数（取决于随机划分）

---

## 常见问题

**Q: 我应该用哪种模式？**

A: 
- **消融实验**：推荐严格模式（`true`），确保公平比较
- **实际应用**：推荐宽松模式（`false`），最大化数据利用
- **模型鲁棒性研究**：必须用宽松模式（`false`）

**Q: 严格模式会不会导致数据太少？**

A: 
- 先运行一次看看有多少患者被保留
- 如果保留的患者太少（<50），考虑切换到宽松模式
- 或者在你的数据处理流程中，先完善缺失模态的数据

**Q: 宽松模式下，如何确保模型不是因为数据量多才表现好？**

A: 
- 报告每个实验的实际有效样本数
- 可以做额外的控制实验：限制宽松模式使用的样本数量，与严格模式对齐

---

## 总结

- **Mask 机制**：自动处理缺失模态，在融合层面屏蔽或零化缺失数据
- **require_complete_modalities**：控制是否允许模态缺失
  - `false`（默认）：宽松模式，数据量多，适合实际应用
  - `true`：严格模式，数据量少但完整，适合消融实验
- **推荐**：消融实验用严格模式，确保公平比较

