# 模态缺失处理功能更新日志

## 更新概述

添加了 `require_complete_modalities` 配置选项，用于控制是否允许训练时使用模态缺失的患者。

---

## 修改的文件

### 1. `surv_mm/datasets/mm_dataset.py`

**新增参数**：
- `require_complete_modalities: bool = False`：是否要求所有模态完整

**新增方法**：
- `_filter_incomplete_patients()`：过滤掉任一所需模态缺失的患者

**功能说明**：
- 当 `require_complete_modalities=True` 时，在数据集初始化后自动过滤缺失模态的患者
- 过滤逻辑会检查每个模态的 tabular 特征和 bag 特征（如适用）
- 过滤结果会在日志中输出

### 2. `surv_mm/training/runner.py`

**修改位置**：`_build_datasets()` 函数

**更改内容**：
```python
# 从配置中读取 require_complete_modalities
require_complete = data_cfg.get("require_complete_modalities", False)

# 传递给 MultiModalSurvDataset
kwargs = dict(
    # ... 其他参数 ...
    require_complete_modalities=require_complete,
)
```

### 3. `configs/data/cohort_local.yaml`

**新增配置项**：
```yaml
# 模态完整性要求：true=只用所有模态都有的病人；false=允许模态缺失（用mask处理）
require_complete_modalities: false
```

**默认值**：`false`（向后兼容，保持原有行为）

---

## 新增的文件

### 1. `docs/MODALITY_MISSING_GUIDE.md`

详细说明 Mask 机制的工作原理和 `require_complete_modalities` 的使用方法。

**内容包括**：
- Mask 的生成和使用
- 两种模式的对比（严格/宽松）
- 消融实验指南
- 常见问题解答

### 2. `docs/ABLATION_STUDY_QUICKSTART.md`

快速入门指南，帮助用户快速设置和运行消融实验。

**内容包括**：
- 单模态/双模态/三模态实验命令
- 命令行参数覆盖
- 完整消融实验流程示例
- 结果分析方法

### 3. `configs/exp/ablation_wsi_only_strict.yaml`

示例配置：WSI 单模态实验（严格模式）

### 4. `configs/exp/ablation_wsi_ct_loose.yaml`

示例配置：WSI-CT 双模态实验（宽松模式）

### 5. `configs/exp/ablation_all_modalities_strict.yaml`

示例配置：WSI-CT-Clin 三模态实验（严格模式）

---

## 使用示例

### 场景 1：消融实验（推荐严格模式）

确保所有实验使用相同的患者子集，公平比较不同模态组合：

```bash
# 单模态
python train.py modalities=[wsi] data.require_complete_modalities=true

# 双模态
python train.py modalities=[wsi,ct] data.require_complete_modalities=true fusion.type=cross_modal

# 三模态
python train.py modalities=[wsi,ct,clin] data.require_complete_modalities=true fusion.type=cross_modal
```

### 场景 2：实际应用（推荐宽松模式）

最大化数据利用，允许模态缺失：

```bash
python train.py modalities=[wsi,ct,clin] data.require_complete_modalities=false fusion.type=cross_modal
```

### 场景 3：命令行快速测试

```bash
# 临时改变配置，不修改 YAML 文件
python train.py --config-name clin_wsi data.require_complete_modalities=true
```

---

## 技术细节

### Mask 机制

**生成**（在 `MultiModalSurvDataset.__getitem__` 中）：
```python
mask_values = []
for modality in self.modalities:
    if 该模态数据存在:
        mask_values.append(1.0)
    else:
        mask_values.append(0.0)
        feature = torch.zeros(feature_dim)  # 用零向量填充
mask_tensor = torch.tensor(mask_values)
```

**使用**（在 Fusion 模块中）：

1. **ConcatFusion**：
   ```python
   feature = feature * mask_value  # 缺失模态被零化
   ```

2. **CrossModalAttentionFusion**：
   ```python
   attention_mask = (mask < 0.5)  # 缺失模态在注意力中被屏蔽
   attended = self.cross_attention(stacked, src_key_padding_mask=attention_mask)
   ```

### 过滤逻辑

**时机**：数据集初始化时（`MultiModalSurvDataset.__init__` 的最后）

**步骤**：
1. 遍历 cohort_df 中的每个患者
2. 检查每个所需模态的数据是否存在：
   - 如果是 bag 模态：检查 bag_meta 中是否有该患者
   - 如果不是 bag 模态：检查 feature table 中是否有该患者
3. 只保留所有模态都存在的患者
4. 更新 self.cohort_df 并记录过滤结果

**日志输出**：
```
模态完整性过滤: 500 -> 342 患者 (移除了 158 个缺失模态的患者)
```

---

## 向后兼容性

- **默认值**：`require_complete_modalities=false`
- **行为**：与之前相同，允许模态缺失，使用 mask 机制处理
- **升级建议**：现有代码无需修改，可以继续使用

如果要启用严格模式，只需在配置文件中添加：
```yaml
data:
  require_complete_modalities: true
```

或在命令行中覆盖：
```bash
python train.py data.require_complete_modalities=true
```

---

## 测试建议

### 1. 检查数据过滤是否正确

```bash
# 运行一次三模态实验，检查日志
python train.py modalities=[wsi,ct,clin] data.require_complete_modalities=true

# 应该看到类似输出：
# 模态完整性过滤: 500 -> 342 患者 (移除了 158 个缺失模态的患者)
```

### 2. 验证消融实验的公平性

```bash
# 运行单模态和三模态实验
python train.py modalities=[wsi] data.require_complete_modalities=true
python train.py modalities=[wsi,ct,clin] data.require_complete_modalities=true

# 检查两个实验的日志，确保患者数量相同
```

### 3. 对比严格模式和宽松模式

```bash
# 严格模式
python train.py modalities=[wsi,ct] data.require_complete_modalities=true

# 宽松模式
python train.py modalities=[wsi,ct] data.require_complete_modalities=false

# 比较两者的患者数量和性能
```

---

## 未来改进方向

1. **按模态单独控制**：
   - 例如：允许 clin 缺失，但要求 wsi 和 ct 都存在
   - 配置示例：`require_modalities: [wsi, ct]`

2. **模态缺失比例控制**：
   - 例如：允许最多缺失 1 个模态
   - 配置示例：`max_missing_modalities: 1`

3. **缺失模态插补策略**：
   - 除了零填充，可以考虑均值插补、模型插补等
   - 配置示例：`missing_imputation: mean`

4. **数据增强**：
   - 训练时随机丢弃某些模态，增强模型鲁棒性
   - 配置示例：`modality_dropout: 0.1`

---

## 参考文档

- **详细指南**：`docs/MODALITY_MISSING_GUIDE.md`
- **快速入门**：`docs/ABLATION_STUDY_QUICKSTART.md`
- **示例配置**：`configs/exp/ablation_*.yaml`

