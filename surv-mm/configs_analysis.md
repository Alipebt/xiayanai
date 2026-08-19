# 配置文件分析

## clin_wsi_3dct.yaml 配置分析

### defaults 选项及其作用

在 `clin_wsi_3dct.yaml` 配置文件中，`defaults` 部分包含了以下选项：

1. **`/data: cohort_local_3dct`**
   - **作用**：指定数据配置，定义了数据集的基本信息和特征路径
   - **详细内容**：
     - 数据集CSV路径：`data/interim/master.csv`
     - 患者ID列：`patient_id`
     - 分层列：`strat_group`
     - 标签定义：时间列(`time`)、事件列(`event`)、时间单位(`days`)
     - 数据分割：使用分层抽样，训练:验证:测试 = 7:1:2
     - 特征路径：包含CT、WSI和临床特征的文件路径
     - WSI bag配置：指定了WSI bag的元数据和目录

2. **`/model: discrete`**
   - **作用**：指定生存模型的类型和参数
   - **详细内容**：
     - 模型名称：`discrete`（离散时间模型）
     - 隐藏层维度：`[256, 128]`
     - Dropout率：`0.3`
     - 时间分箱数：`20`
     - 分箱策略：`quantile`（分位数）

3. **`/aggregator: hypergraph`**
   - **作用**：指定特征聚合器的类型和参数，用于处理多实例数据（如WSI和CT）
   - **详细内容**：
     - 聚合器类型：`hypergraph`（超图卷积网络）
     - 超图卷积层数：`2`
     - Dropout率：`0.2`
     - k近邻数：`8`
     - 相似度计算方式：`cosine`（余弦相似度）
     - 池化方式：`attention`（注意力池化）
     - 图构建模式：
       - WSI：`knn`（基于相似度的k近邻图）
       - CT：`combined`（同时使用k近邻和序列图）
     - 序列窗口大小：`2`

4. **`/fusion: mrepath_triple`**
   - **作用**：指定多模态特征融合的方法和参数
   - **详细内容**：
     - 融合类型：`mrepath`（多模态关系增强路径）
     - 融合维度：`256`
     - 动态加权MLP隐藏层：`64`
     - 注意力头数：`4`
     - 层数：`1`
     - Transformer前馈维度：`512`
     - Dropout率：`0.1`

5. **`_self_`**
   - **作用**：表示使用当前配置文件中的设置，允许在当前文件中覆盖默认配置

## 配置文件的组织结构

该项目使用了分层配置结构，通过`defaults`字段引用不同模块的配置，使得配置更加模块化和可维护。这种结构允许：

1. **模块化管理**：将数据、模型、聚合器和融合方法的配置分离到不同文件
2. **灵活覆盖**：可以在当前配置文件中覆盖默认配置的值
3. **易于扩展**：可以轻松切换不同的模块实现（如不同的模型、聚合器或融合方法）

## 各类别可选配置选项

### 1. **data 类别选项**
- **cohort_local_3dct.yaml**：本地队列数据集配置，包含3D CT特征
- **cohort_local.yaml**：本地队列数据集配置
- **base.yaml**：基础数据配置
- **cohort_tcga.yaml**：TCGA队列数据集配置

### 2. **model 类别选项**
- **discrete.yaml**：离散时间生存模型
- **deepsurv.yaml**：DeepSurv生存模型

### 3. **aggregator 类别选项**
- **hypergraph.yaml**：超图卷积网络聚合器
- **transmil.yaml**：Transformer-based MIL聚合器
- **attention.yaml**：注意力机制聚合器
- **none.yaml**：无聚合器（直接使用特征）

### 4. **fusion 类别选项**
- **mrepath_triple.yaml**：多模态关系增强路径融合
- **cross_modal.yaml**：跨模态融合
- **late_concat.yaml**：后期拼接融合
- **cross_modal_hg.yaml**：基于超图的跨模态融合

这些选项可以根据具体任务需求进行组合使用，以构建不同的多模态生存预测模型。例如，您可以选择不同的数据配置、模型类型、特征聚合方式和多模态融合策略来适应不同的应用场景。