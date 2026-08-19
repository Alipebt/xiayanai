# 下咽癌多模态生存分析框架 (MVP)

## 快速上手
1. **准备环境**
   ```bash
   conda activate xiayanai
   
   ```
2. **生成示例数据**
   ```bash
   python scripts/00_build_cohort.py
   ```
3. **提取病理 CTransPath 特征**
   ```bash
   scripts/31_extract_wsi_feats.sh
   ```
4. **训练 CoxPH 多模态模型**
   ```bash
   scripts/40_train_cox.sh
   ```
5. **评估并生成图表**
   ```bash
   scripts/41_eval.sh outputs/<timestamp>/ckpt/best.ckpt
   ```

## 目录结构
- `configs/`：Hydra 配置模板，可通过 `exp=... data=...` 组合
- `data/`：原始数据、特征与中间产物，脚本会自动创建
- `surv_mm/`：核心代码（特征仓库、数据集、模型、训练器等）
- `scripts/`：数据准备、特征提取、训练/评估脚本
- `outputs/`：训练日志、权重与预测结果将按时间戳保存在此

## 常见问题
- **缺少 ckpt**：先执行 `scripts/40_train_cox.sh`，最佳模型保存在 `outputs/<timestamp>/ckpt/best.ckpt`。
- **WSI 权重缺失**：`configs/features/wsi_ctranspath.yaml` 的 `checkpoint` 可指向 CTransPath 预训练权重，如未提供将使用 ImageNet 预训练权重（效果有限）。
- **没有 GPU**：Lightning 会自动选择 CPU；如训练过慢可修改 `configs/exp/*` 中的 `trainer.devices`。
- **特征文件缺失**：`FeatureStore` 会提示具体模态，确认 `data/features/<modal>` 下的 Parquet 是否存在。

## 数据说明
- `scripts/00_build_cohort.py` 会解析 `下咽癌预后模型数据25.9.4.xlsx` 与 `pathID.xlsx`，建立 `master.csv` 及临床/CT/WSI 示范特征。
- WSI 瓦片默认为 `/workspace/data/xiayanaiWSI/croped_level1` 目录，可在配置中修改。

## 扩展
- 新增模态：在 `configs/features/` 中添加配置，并在 `surv_mm/featurizers/` 编写对应提取器。
- 新模型：在 `configs/model/` 新增 YAML，并在 `surv_mm/modeling/heads/` + `pl_modules.py` 中注册。
- 缺省模态鲁棒性：`MultiModalSurvDataset` 会自动填充 0 并生成 `mask`，融合策略由 `fusion/` 负责。
