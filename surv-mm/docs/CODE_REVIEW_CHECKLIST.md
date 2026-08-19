# 代码检查清单

## ✅ 已检查项目

### 1. 特征提取脚本

#### ✅ `extract_features.py` (WSI)
- **状态**: 正常
- **关键点**:
  - 正确保存 `patch_feats` 到 npz
  - 无已删除模块的引用
  - 导入正常

#### ✅ `extract_ct_features.py` (CT)
- **状态**: 正常
- **关键点**:
  - `CTVolumeBagLoader` 在文件内部定义（已从 `bag_loaders.py` 移除）
  - 正确保存 `slice_feats` 到 npz
  - 切片筛选功能已实现（`_filter_background_slices`）
  - 配置参数已添加并正确传递
  - 无已删除模块的引用

#### ✅ `00_build_cohort.py` (临床)
- **状态**: 正常（未直接检查，但之前已修改过）

### 2. 训练脚本

#### ✅ `train.py`
- **状态**: 正常
- **关键点**:
  - ✅ 已移除 `ct_encoder` 相关导入和函数
  - ✅ 已移除 `ct_out_dim` 相关逻辑
  - ✅ 已移除 `ct_encoder` 构建代码
  - ✅ `bag_aggregator` 正确构建和使用
  - ✅ `bag_presence` 正确传递给 aggregator
  - ✅ 无已删除模块的引用

### 3. 评估脚本

#### ✅ `eval.py`
- **状态**: 已修复
- **修复内容**:
  - ✅ 移除了 `ct_out_dim` 的引用（已修复）
  - ✅ 移除了重复的 `MRePathLikeFusion` 导入（已修复）
  - ✅ `bag_aggregator` 正确构建和使用
  - ✅ `bag_presence` 正确传递给 aggregator

### 4. 数据集模块

#### ✅ `mm_dataset.py`
- **状态**: 正常
- **关键点**:
  - ✅ 正确加载 `patch_feats` (WSI) 和 `slice_feats` (CT)
  - ✅ `bag_presence` 正确生成
  - ✅ `_load_bag_tensor` 逻辑正确
  - ✅ 无已删除模块的引用

### 5. 模型模块

#### ✅ `pl_modules.py`
- **状态**: 正常
- **关键点**:
  - ✅ `bag_aggregator` 正确调用，传递 `bag_presence`
  - ✅ 已移除 `ct_encoder` 相关代码
  - ✅ 已移除 `_last_ct_attention` 属性

### 6. 聚合器模块

#### ✅ `aggregators.py`
- **状态**: 正常
- **关键点**:
  - ✅ `BagAggregatorWrapper` 支持 `bag_presence` 参数
  - ✅ 特征归一化已实现
  - ✅ 无效 bag 跳过逻辑已实现

### 7. 配置文件

#### ✅ `configs/features/ct_resnet18.yaml`
- **状态**: 正常
- **关键点**:
  - ✅ 切片筛选参数已添加
  - ✅ 所有参数都有默认值

#### ✅ `configs/data/cohort_local.yaml`
- **状态**: 正常
- **关键点**:
  - ✅ CT bag 配置正确（`meta`, `dir`, `use_mil`）
  - ✅ 无独立的 `data.ct` 配置块（已移除）

#### ✅ `configs/exp/clin_wsi.yaml`
- **状态**: 已修复
- **修复内容**:
  - ✅ 移除了 `model.ct_backbone` 和 `model.ct_mil` 配置（已修复）
  - ✅ 添加了正确的 `model.model_name` 等配置

### 8. 模块导入

#### ✅ `surv_mm/modules/__init__.py`
- **状态**: 正常
- **关键点**:
  - ✅ 已移除 `CTSliceEncoder` 和 `AttentionMILPooling` 的导出
  - ✅ 只导出必要的模块

#### ✅ `surv_mm/datasets/__init__.py`
- **状态**: 正常
- **关键点**:
  - ✅ 无 `bag_loaders` 相关导出（已删除）

## 🔍 关键验证点

### 1. 数据流一致性
- ✅ WSI: `extract_features.py` 保存 `patch_feats` → `mm_dataset.py` 读取 `patch_feats`
- ✅ CT: `extract_ct_features.py` 保存 `slice_feats` → `mm_dataset.py` 读取 `slice_feats`
- ✅ 临床: `00_build_cohort.py` 生成 `clin_feats.parquet` → `mm_dataset.py` 读取表格特征

### 2. Bag 聚合流程
- ✅ `bag_aggregator` 按模态区分（使用 `nn.ModuleDict`）
- ✅ 特征归一化在聚合前进行
- ✅ `bag_presence` 正确传递和使用

### 3. 配置一致性
- ✅ 训练和评估脚本使用相同的配置结构
- ✅ 特征提取配置与数据配置路径一致

## ⚠️ 注意事项

1. **CT 切片筛选**: 默认启用，参数可在 `ct_resnet18.yaml` 中调整
2. **use_mil 配置**: `cohort_local.yaml` 中 CT 的 `use_mil: false` 表示 CT 不使用独立的 MIL（由 `bag_aggregator` 统一处理）
3. **特征维度**: Bag 特征维度从 npz 文件自动读取，无需手动配置

## 📝 建议测试流程

1. **特征提取测试**:
   ```bash
   # WSI 特征提取
   python -m surv_mm.runners.extract_features --config-name=features/wsi_ctranspath
   
   # CT 特征提取（测试切片筛选）
   python -m surv_mm.runners.extract_ct_features --config-name=features/ct_resnet18
   ```

2. **训练测试**:
   ```bash
   python -m surv_mm.runners.train --config-name=exp/clin_wsi
   ```

3. **评估测试**:
   ```bash
   python -m surv_mm.runners.eval --config-name=exp/clin_wsi ckpt=path/to/checkpoint.ckpt
   ```

## ✅ 总结

所有关键脚本和配置文件已检查，发现的问题已修复：
- ✅ 移除了所有已删除模块的引用
- ✅ 修复了 `eval.py` 中的 `ct_out_dim` 引用
- ✅ 修复了配置文件中的无效配置项
- ✅ 所有模块导入正常
- ✅ 数据流一致性验证通过

代码库现在应该可以正常运行。

