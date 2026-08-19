#!/bin/bash
set -euo pipefail

# 运行多种“模态 × 聚合器 × 融合模块”组合：
#   模态：单模态（ct, wsi）、多模态（wsi+ct）
#   聚合器：TransMIL、Hypergraph
#   融合：单模态只能用 Concat，多模态可用所有融合方式
#
# 默认使用 configs/exp/clin_wsi.yaml，如需覆盖可传入其他 Hydra config：
#   ./scripts/run_agg_fusion_grid.sh exp/clin_wsi trainer.max_epochs=50

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
cd "${PROJECT_DIR}"

if [[ $# -ge 1 && "$1" != *=* ]]; then
  CONFIG_NAME="$1"
  shift
else
  CONFIG_NAME="exp/clin_wsi"
fi

EXTRA_ARGS=("$@")

AGGREGATORS=(transmil hypergraph)
SINGLE_MODALITIES=(ct wsi)
MULTI_MODALITIES="wsi,ct"
SINGLE_FUSIONS=(late_concat)  # 单模态只能用简单拼接
MULTI_FUSIONS=(late_concat cross_modal cross_modal_hg mrepath_triple)  # 多模态可用所有融合

RESULTS_FILE="${PROJECT_DIR}/.grid_search_results.txt"
rm -f "${RESULTS_FILE}"

# 1. 单模态实验（ct 和 wsi）
for modality in "${SINGLE_MODALITIES[@]}"; do
  for agg in "${AGGREGATORS[@]}"; do
    for fusion in "${SINGLE_FUSIONS[@]}"; do
      echo "============================================================"
      echo "启动训练：模态=${modality}, aggregator=${agg}, fusion=${fusion}, config=${CONFIG_NAME}"
      echo "============================================================"
      
      # 记录实验开始前最新的输出目录时间戳（用于排除）
      LAST_OUTPUT=$(ls -t "${PROJECT_DIR}/outputs" 2>/dev/null | head -1 || echo "")
      
      python -m surv_mm.runners.train \
        --config-name "${CONFIG_NAME}" \
        exp.modalities="[${modality}]" \
        aggregator@exp.aggregator="${agg}" \
        fusion@exp.fusion="${fusion}" \
        "${EXTRA_ARGS[@]}"
      
      # 查找最新的输出目录（应该是刚完成的实验）
      OUTPUT_DIR=$(ls -td "${PROJECT_DIR}/outputs"/*/ 2>/dev/null | head -1 | sed 's|/$||')
      
      if [[ -n "${OUTPUT_DIR}" && -f "${OUTPUT_DIR}/cv_metrics_summary.json" ]]; then
        # 检查是否是新的输出目录（避免重复记录）
        OUTPUT_NAME=$(basename "${OUTPUT_DIR}")
        if [[ "${OUTPUT_NAME}" != "${LAST_OUTPUT}" ]]; then
          echo "${modality}|${agg}|${fusion}|${OUTPUT_DIR}" >> "${RESULTS_FILE}"
          echo "已记录结果: ${OUTPUT_DIR}"
        else
          echo "警告: 输出目录未更新，可能实验未完成"
        fi
      else
        echo "警告: 未找到输出目录或汇总文件"
      fi
    done
  done
done

# 2. 多模态实验（wsi+ct）
for agg in "${AGGREGATORS[@]}"; do
  for fusion in "${MULTI_FUSIONS[@]}"; do
    echo "============================================================"
    echo "启动训练：模态=${MULTI_MODALITIES}, aggregator=${agg}, fusion=${fusion}, config=${CONFIG_NAME}"
    echo "============================================================"
    
    # 记录实验开始前最新的输出目录时间戳（用于排除）
    LAST_OUTPUT=$(ls -t "${PROJECT_DIR}/outputs" 2>/dev/null | head -1 || echo "")
    
    python -m surv_mm.runners.train \
      --config-name "${CONFIG_NAME}" \
      exp.modalities="[${MULTI_MODALITIES}]" \
      aggregator@exp.aggregator="${agg}" \
      fusion@exp.fusion="${fusion}" \
      "${EXTRA_ARGS[@]}"
    
    # 查找最新的输出目录（应该是刚完成的实验）
    OUTPUT_DIR=$(ls -td "${PROJECT_DIR}/outputs"/*/ 2>/dev/null | head -1 | sed 's|/$||')
    
    if [[ -n "${OUTPUT_DIR}" && -f "${OUTPUT_DIR}/cv_metrics_summary.json" ]]; then
      # 检查是否是新的输出目录（避免重复记录）
      OUTPUT_NAME=$(basename "${OUTPUT_DIR}")
      if [[ "${OUTPUT_NAME}" != "${LAST_OUTPUT}" ]]; then
        echo "${MULTI_MODALITIES}|${agg}|${fusion}|${OUTPUT_DIR}" >> "${RESULTS_FILE}"
        echo "已记录结果: ${OUTPUT_DIR}"
      else
        echo "警告: 输出目录未更新，可能实验未完成"
      fi
    else
      echo "警告: 未找到输出目录或汇总文件"
    fi
  done
done

# 生成汇总表格
echo ""
echo "============================================================"
echo "生成汇总表格..."
echo "============================================================"
python3 << 'PYTHON_SCRIPT'
import json
import sys
from pathlib import Path

results_file = Path(".grid_search_results.txt")
if not results_file.exists():
    print("错误: 未找到结果文件 .grid_search_results.txt")
    sys.exit(1)

results = []
with results_file.open("r") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split("|")
        # 支持两种格式：旧格式（3部分）和新格式（4部分，包含模态）
        if len(parts) == 3:
            # 旧格式：agg|fusion|output_dir（兼容性）
            agg, fusion, output_dir = parts
            modalities = "wsi,ct"  # 默认多模态
        elif len(parts) == 4:
            # 新格式：modalities|agg|fusion|output_dir
            modalities, agg, fusion, output_dir = parts
        else:
            continue
        
        summary_path = Path(output_dir) / "cv_metrics_summary.json"
        if summary_path.exists():
            try:
                with summary_path.open("r", encoding="utf-8") as sf:
                    summary = json.load(sf)
                    cindex = summary.get("test_cindex", "N/A")
                    results.append({
                        "modalities": modalities,
                        "aggregator": agg,
                        "fusion": fusion,
                        "test_cindex": cindex,
                        "output_dir": output_dir
                    })
            except Exception as e:
                print(f"警告: 读取汇总文件失败 {summary_path}: {e}")
        else:
            print(f"警告: 未找到汇总文件: {summary_path}")

if not results:
    print("错误: 没有找到任何有效结果")
    sys.exit(1)

# 按模态、聚合器和融合类型排序
modality_order = {"ct": 0, "wsi": 1, "wsi,ct": 2, "ct,wsi": 2}
agg_order = {"transmil": 0, "hypergraph": 1}
fusion_order = {"late_concat": 0, "cross_modal": 1, "cross_modal_hg": 2, "mrepath_triple": 3}
results.sort(key=lambda x: (
    modality_order.get(x["modalities"], 99),
    agg_order.get(x["aggregator"], 99),
    fusion_order.get(x["fusion"], 99)
))

# 生成表格
print("\n" + "=" * 110)
print("实验结果汇总表 (平均 C-Index ± 标准差)")
print("=" * 110)
print(f"{'模态':<12} {'聚合器':<15} {'融合模块':<25} {'Test C-Index':<25} {'输出目录'}")
print("-" * 110)

for r in results:
    modalities = r["modalities"]
    agg_name = "TransMIL" if r["aggregator"] == "transmil" else "Hypergraph"
    fusion_map = {
        "late_concat": "Concat",
        "cross_modal": "CrossModalAttention",
        "cross_modal_hg": "CrossModalHypergraph",
        "mrepath_triple": "MRePathLike"
    }
    fusion_name = fusion_map.get(r["fusion"], r["fusion"])
    cindex = r["test_cindex"]
    output_dir = Path(r["output_dir"]).name
    print(f"{modalities:<12} {agg_name:<15} {fusion_name:<25} {cindex:<25} {output_dir}")

print("=" * 110)

# 保存为 CSV
csv_path = Path("grid_search_results.csv")
with csv_path.open("w", encoding="utf-8") as f:
    f.write("modalities,aggregator,fusion,test_cindex,output_dir\n")
    for r in results:
        f.write(f"{r['modalities']},{r['aggregator']},{r['fusion']},{r['test_cindex']},{r['output_dir']}\n")
print(f"\n结果已保存为 CSV: {csv_path.absolute()}")
PYTHON_SCRIPT

echo ""
echo "汇总完成！"

