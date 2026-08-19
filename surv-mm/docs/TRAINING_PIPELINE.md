# 三模态（WSI / CT / clin）训练流程说明

## 整体概览

本系统采用**预提取特征 + 端到端训练**的架构，支持 WSI（病理切片）、CT（影像）和 clin（临床）三模态的联合生存分析。WSI 和 CT 以 bag 形式存储（多个 patch/slice 特征），通过 MIL 聚合为患者级特征；临床特征以表格形式直接使用；最终通过融合模块将三模态特征整合，送入生存预测头。

---

## 阶段 1：特征预提取

在训练开始前，需要为每个模态预提取特征并保存为标准化格式。

### 1.1 WSI 特征提取

**脚本**: `surv_mm/runners/extract_features.py`

**输入**:
- WSI tile 图像（`.jpg` 文件）
- 切片元数据 CSV（包含 `slide_name`, `save_ind` 等）
- 患者映射 Excel（`pathID.xlsx`，将切片映射到患者 ID）

**处理流程**:
1. 遍历每个切片的所有 tile 图像
2. 使用 backbone（CTransPath 或 ConchV15）提取每个 patch 的特征
3. 按患者 ID 聚合同一患者的所有 patch 特征
4. 可选：进行 patch 采样（随机或前 N 个）

**输出**:
- **Bag 特征**: `{patient_id}.npz` 文件，键名 `patch_feats`，shape `[n_patches, feature_dim]`
  - 例如：`[1000, 768]` 表示 1000 个 patch，每个 768 维
- **Bag 元数据**: `wsi_bags_*_meta.parquet`，包含 `patient_id`, `bag_path`, `n_patches`
- **聚合特征**（可选）: `wsi_feats.parquet`，每个患者一个聚合后的向量

**运行方式**:
```bash
python -m surv_mm.runners.extract_features --config-name=features/wsi_ctranspath
# 或使用脚本
./scripts/31_extract_wsi_feats.sh
```

### 1.2 CT 特征提取

**脚本**: `surv_mm/runners/extract_ct_features.py`

**输入**:
- CT DICOM/NIfTI 文件
- CT 索引 CSV（`ct_index.csv`，包含 `patient_id`, `folder_path`）

**处理流程**:
1. **序列筛选**: 自动选择文件最多的 CT 序列
   - 如果患者文件夹下有多个 `CT__*` 子文件夹，选择 DICOM 文件最多的
   - 如果 `CT__*` 文件夹内有多个序列（通过 `.1.dcm`, `.2.dcm` 等区分），选择文件最多的序列
2. 加载选定的 DICOM 序列，进行 HU 窗口化（默认 `[-1000, 400]`）和归一化
3. 采样固定数量的 slices（默认 64 个）
4. 使用 ResNet18 backbone 提取每个 slice 的特征

**输出**:
- **Bag 特征**: `{patient_id}.npz` 文件，键名 `slice_feats`，shape `[n_slices, feature_dim]`
  - 例如：`[64, 512]` 表示 64 个 slice，每个 512 维
- **Bag 元数据**: `ct_bags_*_meta.parquet`，包含 `patient_id`, `bag_path`, `n_slices`
- **聚合特征**（可选）: `ct_feats.parquet`，每个患者一个聚合后的向量

**运行方式**:
```bash
python -m surv_mm.runners.extract_ct_features --config-name=features/ct_resnet18
# 或使用脚本
./scripts/30_extract_ct_feats.sh
```

### 1.3 临床特征提取

**脚本**: `scripts/00_build_cohort.py`

**输入**:
- 临床数据 Excel 表格
- 病理号映射文件（`pathID.xlsx`）

**处理流程**:
1. 从 Excel 提取临床特征：
   - 基础特征：年龄、性别、吸烟史、饮酒史、多源性肿瘤
   - 扩展特征：吸烟指数、饮酒指数、TNM 分期（T、N、M 分别提取）
2. 缺失值处理：数值特征用中位数填充，分类特征用 0 填充
3. 生成 `master.csv`（包含 `has_wsi`, `has_ct` 标志）

**输出**:
- **特征表**: `clin_feats.parquet`，每行一个患者，列为 `feat_clin_*`
- **队列文件**: `master.csv`，包含患者 ID、生存时间、事件、模态标志等

---

## 阶段 2：数据加载

### 2.1 Dataset 结构

**类**: `surv_mm.datasets.MultiModalSurvDataset`

**初始化参数**:
- `cohort_df`: 患者队列 DataFrame（从 `master.csv` 读取）
- `feature_tables`: 各模态的特征表（从 parquet 文件加载）
- `modalities`: 模态列表，如 `["wsi", "ct", "clin"]`
- `bag_info`: Bag 元数据字典，如 `{"wsi": wsi_bag_meta_df, "ct": ct_bag_meta_df}`

### 2.2 `__getitem__` 输出结构

每个样本返回一个字典，包含以下字段：

```python
{
    "pid": str,                    # 患者 ID
    "modal_x": {                   # 表格特征字典
        "wsi": Tensor[feature_dim],    # WSI 表格特征（通常为空，由 bag 提供）
        "ct": Tensor[feature_dim],     # CT 表格特征（通常为空，由 bag 提供）
        "clin": Tensor[feature_dim],   # 临床特征向量
    },
    "bag": {                       # Bag 特征字典（仅 bag 模态）
        "wsi": Tensor[n_patches, D_wsi],  # WSI patch 特征
        "ct": Tensor[n_slices, D_ct],      # CT slice 特征
    },
    "mask": Tensor[3],             # 表格特征存在性掩码 [wsi, ct, clin]
    "bag_presence": {              # Bag 特征存在性标记
        "wsi": float,                  # 1.0=有数据, 0.0=无数据
        "ct": float,
    },
    "time": float,                 # 生存时间
    "event": float,                 # 事件标记（1=死亡, 0=删失）
    "time_bin": int,                # 离散时间 bin（如果使用离散时间模型）
}
```

### 2.3 Bag 特征加载逻辑

`_load_bag_tensor()` 方法负责从 npz 文件加载 bag 特征：

```python
def _load_bag_tensor(
    self,
    modality: str,
    bag_meta: pd.DataFrame,
    pid_str: str,
    feature_dim: int,
) -> Tuple[torch.Tensor, bool]:
    # 1. 从 bag_meta 查找患者的 bag_path
    # 2. 读取 npz 文件
    #    - WSI: 读取 "patch_feats" 键
    #    - CT: 读取 "slice_feats" 键
    # 3. 返回 (bag_tensor, has_data)
    #    - 成功: bag_tensor shape [n_instances, feature_dim], has_data=True
    #    - 失败: bag_tensor shape [0, feature_dim], has_data=False
```

**失败情况**（`has_data=False`）:
- 文件不存在（`FileNotFoundError`）
- 读取异常
- 患者不在 `bag_meta` 中
- 文件存在但数组为空（`size == 0`）

### 2.4 Collate 函数

`mm_collate_fn()` 将多个样本组织成 batch：

- `modal_x`: 按模态 stack，shape `[B, feature_dim]`
- `bag`: 保持为列表格式，`{"wsi": [Tensor_1, Tensor_2, ...], "ct": [...]}`
- `mask`: stack 为 `[B, num_modalities]`
- `bag_presence`: 转换为 tensor，`{"wsi": [B], "ct": [B]}`

---

## 阶段 3：模型前向传播

### 3.1 Bag 聚合（MIL）

**模块**: `surv_mm.modules.aggregators.BagAggregatorWrapper`

**功能**: 将 bag 特征（多个实例）聚合成患者级特征（单个向量）

**支持的聚合器**:
1. **AttentionMILAggregator** (ABMIL 风格)
   - 使用注意力机制加权聚合
   - 支持温度 softmax 和 Top-k 选择
2. **TransMILAggregator** (TransMIL 风格)
   - 使用 Transformer 编码器聚合
   - 支持可选的 positional encoding
3. **HypergraphMILAggregator** (Hypergraph 风格)
   - 使用超图卷积聚合
   - 支持多种相似度度量和池化方式

**关键特性**:

1. **按模态区分**: 每个模态有独立的投影层和聚合器（使用 `nn.ModuleDict`）
   ```python
   # AttentionMILAggregator 内部
   self.embedders["wsi"] = nn.Sequential(...)  # WSI 专用
   self.embedders["ct"] = nn.Sequential(...)   # CT 专用
   ```

2. **特征归一化**: 在聚合前对每个 bag 内的实例特征进行标准化
   ```python
   bag_mean = bag_tensor.mean(dim=-1, keepdim=True)
   bag_std = bag_tensor.std(dim=-1, keepdim=True) + 1e-5
   bag_tensor_norm = (bag_tensor - bag_mean) / bag_std
   ```
   解决 WSI（CTransPath）、CT（ResNet18）、clin 特征尺度不一致的问题。

3. **bag_presence 处理**: 跳过无效 bag，避免对零向量做 attention
   ```python
   if presence_mask[i] <= 0:
       # 返回零向量，跳过聚合
       zero_feat = torch.zeros(...)
       continue
   ```

**输入输出**:
- **输入**: `bags = {"wsi": [Tensor[n_patches, D_wsi], ...], "ct": [Tensor[n_slices, D_ct], ...]}`
- **输出**: `aggregated = {"wsi": Tensor[B, hidden_dim], "ct": Tensor[B, hidden_dim]}`

**调用位置**: `pl_modules.BaseSurvLightningModule._compute_x()`

```python
aggregated = aggregator(bags, self.device, bag_presence=bag_presence_tensors)
for modality, tensor in aggregated.items():
    modal_x[modality] = tensor.to(self.device)
```

### 3.2 多模态融合

**模块**: 通过 `build_fusion_from_config()` 构建

**支持的融合方式**:

1. **CrossModalAttentionFusion** (`cross_modal`)
   - 模态内先聚合（通过内置 MIL aggregator）
   - 模态间使用跨模态注意力交互
   - 支持 `num_layers=0` 的拼接模式

2. **MRePathLikeFusion** (`mrepath_triple`)
   - 动态模态权重（mono-confidence + holo-confidence）
   - 交互对齐融合（Transformer encoder）
   - 专为三模态（WSI、CT、clin）设计

3. **LateFusion** (`late_concat`)
   - 简单拼接各模态特征
   - 适用于基线对比

**输入输出**:
- **输入**: 
  - `modal_x`: `{"wsi": [B, D_wsi], "ct": [B, D_ct], "clin": [B, D_clin]}`
  - `mask`: `[B, num_modalities]`（标记各模态是否存在）
- **输出**: `[B, fusion_dim]` 融合后的特征向量

### 3.3 生存预测头

**支持的模型**:

1. **DeepSurvModule** (`deepsurv`)
   - 多层 MLP + Cox 比例风险模型
   - 输出风险分数（log hazard ratio）

2. **CoxPLModule** (`cox`)
   - 线性 Cox 模型
   - 输出风险分数

3. **DiscreteSurvModule** (`discrete`)
   - 离散时间生存模型
   - 输出每个时间 bin 的生存概率

**输入**: 融合后的特征 `[B, fusion_dim]`  
**输出**: 风险分数或生存概率，用于计算损失（Cox partial likelihood 或离散时间 NLL）

---

## mask 与 bag_presence 详解

### 定义与来源

#### `mask`: 表格特征存在性掩码

**定义**: 标记每个患者是否有有效的**表格特征**（`modal_x`）

**来源**: `MultiModalSurvDataset.__getitem__()`

```python
# 对每个模态检查表格特征是否存在
if has_dataframe and pid_str in index_str:
    values = modal_info.dataframe.loc[pid_str].to_numpy(dtype=np.float32)
    feature = torch.from_numpy(values)
    mask = 1.0  # 有数据
else:
    feature = torch.zeros(modal_info.feature_dim, dtype=torch.float32)
    mask = 0.0  # 无数据，用零向量填充
```

**格式**: `Tensor[B, num_modalities]`，例如 `[1.0, 1.0, 1.0]` 表示三模态都有表格特征

**用途**: 
- 在融合模块中使用，标记哪些模态特征有效
- 用于处理缺失模态的情况

#### `bag_presence`: Bag 特征存在性标记

**定义**: 标记每个患者是否有有效的**bag 特征**（`bag`）

**来源**: `MultiModalSurvDataset.__getitem__()` → `_load_bag_tensor()`

```python
bag_tensor, has_data = self._load_bag_tensor(...)
bag_presence[modality] = 1.0 if has_data else 0.0
```

**`has_data` 的判断逻辑**:
- `True`: npz 文件存在且成功读取，且数组 `size > 0`
- `False`: 文件不存在、读取失败、患者不在 bag_meta 中，或数组为空

**格式**: 
- 单个样本: `{"wsi": 1.0, "ct": 0.0}`
- Batch 后: `{"wsi": Tensor[B], "ct": Tensor[B]}`

**用途**: 
- 在 `BagAggregatorWrapper` 中跳过无效 bag，避免对零向量或空 bag 做 attention
- 提高训练稳定性，减少异常梯度

### 区别总结

| 字段 | 标记内容 | 数据来源 | 使用位置 |
|------|---------|---------|---------|
| **`mask`** | 表格特征（`modal_x`）是否存在 | `feature_tables` (parquet) | 融合模块 |
| **`bag_presence`** | Bag 特征（`bag`）是否存在 | npz 文件加载结果 | Bag 聚合器 |

**典型场景**:
- 患者有 WSI bag 特征（`bag_presence["wsi"] = 1.0`），但没有 WSI 表格特征（`mask[0] = 0.0`）
- 患者有 clin 表格特征（`mask[2] = 1.0`），但没有 CT bag 特征（`bag_presence["ct"] = 0.0`）

### bag_presence 在聚合中的使用

在 `BagAggregatorWrapper.forward()` 中：

```python
for i, bag_tensor in enumerate(bag_list):
    # 检查 bag_presence：如果为 0，跳过聚合，返回零向量
    if presence_mask is not None and i < presence_mask.shape[0]:
        if presence_mask[i] <= 0:
            # 返回零向量（维度与聚合后的特征一致）
            zero_feat = torch.zeros(
                self.aggregator.output_dim(),
                device=device,
                dtype=bag_tensor.dtype,
            )
            bag_features.append(zero_feat)
            continue  # 跳过后续的聚合计算
    
    # 检查 bag 是否为空（shape[0] == 0）
    if bag_tensor.shape[0] == 0:
        zero_feat = torch.zeros(...)
        bag_features.append(zero_feat)
        continue
    
    # 正常聚合流程
    bag_tensor_norm = normalize(bag_tensor)
    feat = self.aggregator._aggregate_bag(modality, bag_tensor_norm, device)
    bag_features.append(feat)
```

**效果**:
- 当 `bag_presence[modality][i] == 0` 时，直接返回零向量，不进行 attention 计算
- 避免对无效 bag（零向量或空 bag）做 attention，减少异常梯度
- 空 bag（`shape[0] == 0`）也会被正确处理

---

## 完整数据流图

```
预提取阶段:
  WSI tiles → CTransPath → patch_feats [n_patches, D] → 保存为 npz
  CT DICOM → ResNet18 → slice_feats [n_slices, D] → 保存为 npz
  临床数据 → 特征工程 → clin_feats [D] → 保存为 parquet

训练阶段:
  DataLoader
    ↓
  MultiModalSurvDataset.__getitem__()
    ├─ 加载 clin_feats → modal_x["clin"] [D_clin]
    ├─ 加载 WSI npz → bag["wsi"] [n_patches, D_wsi]
    ├─ 加载 CT npz → bag["ct"] [n_slices, D_ct]
    ├─ 生成 mask [3] (表格特征存在性)
    └─ 生成 bag_presence {"wsi": float, "ct": float}
    ↓
  pl_modules._compute_x()
    ├─ BagAggregatorWrapper
    │   ├─ 检查 bag_presence → 跳过无效 bag
    │   ├─ 特征归一化 (解决尺度不一致)
    │   ├─ WSI: [n_patches, D_wsi] → [D_wsi] (MIL 聚合)
    │   └─ CT: [n_slices, D_ct] → [D_ct] (MIL 聚合)
    │   ↓
    │   modal_x["wsi"] = [B, D_wsi]
    │   modal_x["ct"] = [B, D_ct]
    │   modal_x["clin"] = [B, D_clin] (已有)
    │
    └─ FusionModule
        ├─ 输入: modal_x + mask
        └─ 输出: [B, D_fused]
    ↓
  SurvivalHead
    └─ 输出: 风险分数/生存概率
```

---

## 关键设计要点

1. **对称架构**: WSI 和 CT 都使用预提取特征 + bag_aggregator，保持一致性
2. **统一聚合**: 通过 `bag_aggregator` 统一处理 bag 模态，支持多种 MIL 方法
3. **灵活融合**: 支持多种融合方式（cross_modal、mrepath、late_fusion）
4. **缺失处理**: 通过 `mask` 和 `bag_presence` 分别处理表格特征和 bag 特征的缺失
5. **特征归一化**: 在聚合前对 bag 特征进行标准化，解决不同模态特征尺度不一致的问题
6. **端到端训练**: 从多模态特征到生存预测，可端到端优化

---

## 配置文件示例

### 数据配置 (`configs/data/cohort_local.yaml`)

```yaml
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
```

### 实验配置 (`configs/exp/clin_wsi.yaml`)

```yaml
modalities: [wsi, clin]  # 或 [wsi, ct, clin] 用于三模态

aggregator:
  type: transmil  # 或 attention, hypergraph
  config:
    hidden_dim: 256
    mil_num_heads: 4
    mil_num_layers: 2

fusion:
  type: cross_modal  # 或 mrepath_triple, late_concat
  hidden_dim: 256
  num_heads: 8
  num_layers: 1
```

---

## 运行训练

```bash
python -m surv_mm.runners.train --config-name=exp/clin_wsi
```

或使用脚本：
```bash
./scripts/train.sh
```

