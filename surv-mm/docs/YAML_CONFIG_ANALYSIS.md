# YAML 配置文件设计分析

## 📋 当前配置结构

### 1. 特征提取配置 (`configs/features/`)

#### CT 特征提取 (`ct_resnet18.yaml`)
```yaml
name: ct_resnet18
input:
  ct_index_csv: data/interim/ct_index.csv
output:
  bag_dir: data/features/ct_bags_resnet18
  bag_meta: data/features/ct_bags_resnet18_meta.parquet
loader:
  path_col: folder_path
  num_slices: 64
  image_size: [224, 224]
  hu_window: [-1000, 400]
  # 切片筛选参数
  filter_background: true
  ...
model:
  model_name: resnet18
  pretrained: true
  device: cuda:0
  batch_size: 64
  num_workers: 8
```

#### WSI 特征提取 (`wsi_conch_titan.yaml`)
```yaml
name: wsi_conch_titan
input:
  tiles_dir: ...
  metadata_csv: ...
output:
  parquet: data/features/wsi/wsi_conch_titan.parquet
  bag_dir: data/features/wsi_bags_conch_titan
  bag_meta: data/features/wsi_bags_conch_titan_meta.parquet
model:
  backbone: titan_conch
  device: cuda:2
  batch_size: 256
aggregation:
  type: attention
  ...
sampling:
  max_patches: null
  ...
```

### 2. 数据配置 (`configs/data/`)

#### `cohort_local.yaml`
```yaml
defaults:
  - base
cohort_csv: data/interim/master.csv
features:
  paths:
    ct: data/features/ct/ct_feats.parquet
    wsi: data/features/wsi/wsi_feats.parquet
    clin: data/features/clin/clin_feats.parquet
  bags:
    wsi:
      meta: data/features/wsi_bags_conch_titan_meta.parquet
      dir: data/features/wsi_bags_conch_titan
    ct:
      meta: data/features/ct_bags_resnet18_meta.parquet
      dir: data/features/ct_bags_resnet18
      use_mil: false
```

### 3. 实验配置 (`configs/exp/`)

#### `clin_wsi.yaml`
```yaml
defaults:
  - /data: cohort_local
  - /model: deepsurv
  - /aggregator: transmil
  - /fusion: cross_modal
  - _self_

modalities: [wsi, clin]
loss:
  type: discrete
  ...
model:
  model_name: deepsurv
  hidden_dims: [256, 128]
  dropout: 0.0
  l2: 1e-4
...
```

## ✅ 设计优点

1. **模块化设计**: 使用 Hydra defaults 机制，配置可以组合和复用
2. **路径一致性**: 特征提取输出路径与数据配置中的路径匹配 ✅
3. **清晰的层级**: 特征提取、数据、实验配置分离，职责明确
4. **可扩展性**: 易于添加新的模态、模型、融合方式

## ⚠️ 发现的问题

### 1. **配置冗余** 🔴

**问题**: `clin_wsi.yaml` 中直接定义了 `model` 配置，但同时通过 defaults 引用了 `model/deepsurv.yaml`

```yaml
defaults:
  - /model: deepsurv  # 引用 model/deepsurv.yaml
  ...
model:
  model_name: deepsurv  # 又在这里定义了一次
  hidden_dims: [256, 128]
  dropout: 0.0  # 与 model/deepsurv.yaml 中的 0.3 不同
  l2: 1e-4
```

**影响**:
- 实验配置会覆盖 defaults 中的配置
- `dropout` 值不一致（defaults 中是 0.3，实验配置中是 0.0）
- 可能导致混淆：用户不知道最终使用的是哪个值

**建议**:
- 如果实验配置需要覆盖，应该只覆盖需要修改的字段
- 或者完全移除 defaults 中的 model 引用，直接在实验配置中定义

### 2. **特征提取配置结构不一致** 🟡

**问题**: CT 和 WSI 的特征提取配置结构不完全一致

| 配置项 | CT (`ct_resnet18.yaml`) | WSI (`wsi_conch_titan.yaml`) |
|--------|------------------------|------------------------------|
| `loader` | ✅ 有 | ❌ 无 |
| `aggregation` | ❌ 无 | ✅ 有 |
| `sampling` | ❌ 无 | ✅ 有 |
| `model.backbone` | ❌ 无（使用 `model_name`） | ✅ 有 |

**影响**:
- 不同模态的配置结构不统一，学习成本高
- 代码中需要针对不同模态做特殊处理

**建议**:
- 统一结构，或者明确说明为什么不同
- 可以考虑将共同部分提取到 base 配置中

### 3. **切片筛选参数位置** 🟡

**问题**: 切片筛选参数放在 `loader` 下，但它们是预处理步骤，不是加载步骤

```yaml
loader:
  path_col: folder_path
  num_slices: 64
  # 切片筛选参数（过滤纯背景/空气切片）
  filter_background: true  # 这个更像是预处理
  hu_thresh: -800.0
  ...
```

**建议**:
- 可以考虑将预处理参数单独放在 `preprocessing` 或 `filter` 下
- 或者保持现状，但添加注释说明这是预处理步骤

### 4. **路径硬编码** 🟡

**问题**: 某些路径是硬编码的绝对路径

```yaml
# wsi_conch_titan.yaml
input:
  tiles_dir: /workspace/data/xiayanaiWSI/croped_level1/JPEGImages
  patient_map_excel: ${oc.env:PATH_ID_EXCEL, '/workspace/Project/xiayanai_survival/pathID.xlsx'}
```

**建议**:
- 使用相对路径或环境变量
- 或者使用 Hydra 的路径解析功能

### 5. **配置文档缺失** 🟡

**问题**: 配置文件缺少字段说明和示例

**建议**:
- 添加字段说明注释
- 或者创建配置文档说明每个字段的含义

### 6. **`use_mil` 配置含义不清晰** 🟡

**问题**: `cohort_local.yaml` 中 CT 的 `use_mil: false` 含义不明确

```yaml
ct:
  meta: data/features/ct_bags_resnet18_meta.parquet
  dir: data/features/ct_bags_resnet18
  use_mil: false  # 这个 false 是什么意思？
```

**影响**:
- 用户可能不理解这个配置的作用
- 代码中 `use_mil` 用于决定是否使用 bag_aggregator，但命名可能不够直观

**建议**:
- 添加注释说明 `use_mil` 的含义
- 或者考虑重命名为更清晰的名称，如 `use_bag_aggregator`

## 🔧 改进建议

### 优先级 1: 修复配置冗余

**方案 A**: 移除实验配置中的 model 定义，完全使用 defaults
```yaml
defaults:
  - /model: deepsurv
  ...
# 不定义 model，直接使用 defaults
```

**方案 B**: 移除 defaults 中的 model 引用，在实验配置中完整定义
```yaml
defaults:
  # 移除 - /model: deepsurv
  ...
model:
  model_name: deepsurv
  hidden_dims: [256, 128]
  dropout: 0.0
  l2: 1e-4
```

**推荐**: 方案 A（使用 defaults），但需要确保 `model/deepsurv.yaml` 中的默认值合理

### 优先级 2: 统一特征提取配置结构

**建议**: 创建统一的特征提取配置模板
```yaml
# features/base.yaml
input: {}
output: {}
preprocessing: {}  # 统一预处理配置
model: {}
aggregation: {}    # 可选
sampling: {}       # 可选
```

### 优先级 3: 添加配置文档

**建议**: 在关键配置文件中添加字段说明
```yaml
# 切片筛选参数（在归一化前进行，过滤纯背景/空气切片）
filter_background: true  # 是否启用背景切片筛选
hu_thresh: -800.0        # 非空气像素 HU 阈值（超过此值认为是非空气）
...
```

### 优先级 4: 改进配置命名

**建议**: 考虑重命名或添加注释
```yaml
ct:
  meta: data/features/ct_bags_resnet18_meta.parquet
  dir: data/features/ct_bags_resnet18
  use_mil: false  # false 表示不使用独立的 MIL 聚合器，由 bag_aggregator 统一处理
```

## 📊 配置一致性检查

### ✅ 路径一致性
- CT bag 路径: `ct_resnet18.yaml` → `cohort_local.yaml` ✅
- WSI bag 路径: `wsi_conch_titan.yaml` → `cohort_local.yaml` ✅

### ⚠️ 配置覆盖
- `model/dropout`: defaults (0.3) vs 实验配置 (0.0) ⚠️
- 需要确认最终使用的值

## 🎯 总结

当前 YAML 配置设计**整体合理**，但存在以下问题：

1. **配置冗余** (🔴 高优先级): `model` 配置在 defaults 和实验配置中重复定义
2. **结构不一致** (🟡 中优先级): 不同模态的特征提取配置结构不统一
3. **文档缺失** (🟡 中优先级): 缺少字段说明和配置文档
4. **命名不清晰** (🟡 低优先级): `use_mil` 等配置含义不够直观

**建议优先修复配置冗余问题**，确保配置的一致性和可预测性。

