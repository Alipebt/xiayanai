# 代码重构方案

## 当前问题分析

### 1. 职责混乱

#### `modules/` 文件夹
- `aggregators.py`: 包含 `BagAggregatorWrapper` 和 `build_bag_aggregator`
  - 这是 **MIL 聚合器**的包装和构建函数
- `mrepath_fusion.py`: 包含 `MRePathLikeFusion`、`DynamicModalityWeighting`、`InteractiveAlignmentFusion`
  - 这是 **多模态融合**模块

#### `fusion/` 文件夹
- `base_mil.py`: MIL 基类
- `attention_mil.py`: `AttentionMILAggregator` - **MIL 聚合器**
- `trans_mil.py`: `TransMILAggregator` - **MIL 聚合器**
- `hypergraph_mil.py`: `HypergraphMILAggregator` - **MIL 聚合器**
- `cross_modal_attention.py`: `CrossModalAttentionFusion` - **多模态融合**
- `late_fusion.py`: `LateFusion` - **多模态融合**
- `__init__.py`: 从 `modules.mrepath_fusion` 导入 `MRePathLikeFusion` - **多模态融合**

#### `modeling/` 文件夹
- `pl_modules.py`: PyTorch Lightning 模块（训练逻辑）
- `heads/`: 预测头（Cox, DeepSurv, DiscreteHazard）
- `losses.py`: 损失函数
- `metrics.py`: 评估指标

### 2. 核心问题

1. **MIL 聚合器分散**：
   - 实现在 `fusion/`（attention_mil, trans_mil, hypergraph_mil）
   - 包装器在 `modules/aggregators.py`
   - 基类在 `fusion/base_mil.py`

2. **融合模块分散**：
   - `CrossModalAttentionFusion` 在 `fusion/`
   - `LateFusion` 在 `fusion/`
   - `MRePathLikeFusion` 在 `modules/`，但 `fusion/__init__.py` 从 `modules` 导入

3. **命名混淆**：
   - `modules` 和 `modeling` 都包含模型组件，职责不清
   - `fusion` 既包含聚合又包含融合

## 重构方案

### 核心原则

1. **职责分离**：
   - **Aggregation（聚合）**：将 bag 内的多个实例（patches/slices）聚合成单个向量
   - **Fusion（融合）**：将多个模态的特征融合成单个向量
   - **Modeling（建模）**：模型定义、训练逻辑、预测头、损失、指标

2. **统一命名**：
   - 聚合器统一以 `*Aggregator` 结尾
   - 融合模块统一以 `*Fusion` 结尾

### 新目录结构

```
surv_mm/
├── aggregation/          # 新增：MIL 聚合器（bag-level 聚合）
│   ├── __init__.py
│   ├── base.py          # BaseMIL（从 fusion/base_mil.py 移动）
│   ├── attention.py     # AttentionMILAggregator（从 fusion/attention_mil.py 移动）
│   ├── transformer.py   # TransMILAggregator（从 fusion/trans_mil.py 移动）
│   ├── hypergraph.py    # HypergraphMILAggregator（从 fusion/hypergraph_mil.py 移动）
│   └── wrapper.py       # BagAggregatorWrapper, build_bag_aggregator（从 modules/aggregators.py 移动）
│
├── fusion/              # 重构：仅包含多模态融合
│   ├── __init__.py
│   ├── base.py          # 融合基类（可选）
│   ├── late.py          # LateFusion（保留）
│   ├── cross_modal.py   # CrossModalAttentionFusion（保留）
│   └── mrepath.py       # MRePathLikeFusion（从 modules/mrepath_fusion.py 移动）
│
├── modeling/            # 保持不变：模型定义、训练逻辑
│   ├── __init__.py
│   ├── pl_modules.py
│   ├── heads/
│   ├── losses.py
│   └── metrics.py
│
└── modules/             # 删除或保留为空（向后兼容）
    └── __init__.py      # 从新位置重新导出（向后兼容）
```

### 详细重构步骤

#### 步骤 1: 创建 `aggregation/` 目录

1. 创建 `aggregation/base.py`：
   - 从 `fusion/base_mil.py` 移动 `BaseMIL`

2. 创建 `aggregation/attention.py`：
   - 从 `fusion/attention_mil.py` 移动 `AttentionMILAggregator`
   - 更新导入：`from surv_mm.aggregation.base import BaseMIL`

3. 创建 `aggregation/transformer.py`：
   - 从 `fusion/trans_mil.py` 移动 `TransMILAggregator`
   - 更新导入

4. 创建 `aggregation/hypergraph.py`：
   - 从 `fusion/hypergraph_mil.py` 移动 `HypergraphMILAggregator`
   - 更新导入

5. 创建 `aggregation/wrapper.py`：
   - 从 `modules/aggregators.py` 移动 `BagAggregatorWrapper` 和 `build_bag_aggregator`
   - 更新导入：从 `surv_mm.aggregation.*` 导入聚合器

#### 步骤 2: 重构 `fusion/` 目录

1. 移动 `MRePathLikeFusion`：
   - 从 `modules/mrepath_fusion.py` 移动到 `fusion/mrepath.py`
   - 包含 `DynamicModalityWeighting`、`InteractiveAlignmentFusion`、`MRePathLikeFusion`

2. 重命名文件（可选，保持清晰）：
   - `late_fusion.py` → `late.py`
   - `cross_modal_attention.py` → `cross_modal.py`

3. 更新 `fusion/__init__.py`：
   - 移除从 `modules.mrepath_fusion` 的导入
   - 从 `fusion.mrepath` 导入 `MRePathLikeFusion`
   - 统一导出所有融合模块

#### 步骤 3: 更新 `modules/`（向后兼容）

1. 更新 `modules/__init__.py`：
   ```python
   # 向后兼容：从新位置重新导出
   from surv_mm.aggregation.wrapper import BagAggregatorWrapper, build_bag_aggregator
   from surv_mm.fusion.mrepath import MRePathLikeFusion, DynamicModalityWeighting, InteractiveAlignmentFusion
   
   __all__ = [
       "BagAggregatorWrapper",
       "build_bag_aggregator",
       "MRePathLikeFusion",
       "DynamicModalityWeighting",
       "InteractiveAlignmentFusion",
   ]
   ```

2. 保留 `modules/` 目录（向后兼容），但标记为 deprecated

#### 步骤 4: 更新所有导入

需要更新的文件：
- `surv_mm/training/runner.py`
- `surv_mm/modeling/pl_modules.py`
- 其他使用这些模块的文件

### 重构后的职责划分

| 目录 | 职责 | 包含内容 |
|------|------|----------|
| `aggregation/` | Bag-level 聚合 | MIL 聚合器（将多个实例聚合成单个向量） |
| `fusion/` | Multi-modal 融合 | 融合模块（将多个模态特征融合成单个向量） |
| `modeling/` | 模型定义与训练 | PyTorch Lightning 模块、预测头、损失、指标 |

### 优势

1. **职责清晰**：每个目录有明确的职责
2. **易于维护**：相关代码集中在一起
3. **易于扩展**：新增聚合器或融合模块时，位置明确
4. **向后兼容**：通过 `modules/__init__.py` 保持向后兼容

### 注意事项

1. **向后兼容**：通过 `modules/__init__.py` 重新导出，避免破坏现有代码
2. **测试**：重构后需要全面测试，确保功能正常
3. **文档**：更新相关文档，说明新的目录结构

## 实施建议

1. **分阶段实施**：
   - 第一阶段：创建新目录结构，移动文件
   - 第二阶段：更新导入
   - 第三阶段：测试验证
   - 第四阶段：清理旧文件（可选）

2. **保持向后兼容**：
   - 在 `modules/__init__.py` 中重新导出
   - 添加 deprecation 警告（可选）

3. **测试策略**：
   - 运行现有测试
   - 检查导入是否正常
   - 验证训练流程是否正常

