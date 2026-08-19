#!/usr/bin/env python3
"""
11_build_ct_index.py

从 data_map.csv 中提取 ct_id，对应到 CT 图像目录，生成 ct_index_mask.csv（包含 mask_path，用于 radiomics 特征提取）。

输出格式：patient_id, ct_id, ct_path, mask_path
"""
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).parent.resolve()
PROJECT_DIR = SCRIPT_DIR.parent  # scripts/ → surv-mm/

DATA_MAP_CSV = PROJECT_DIR / "data" / "data_map.csv"
CT_IMAGES_ROOT = Path("/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT-数据整理/images")
MASK_LABELS_ROOT = Path("/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT-数据整理/labels")
OUTPUT_CSV = PROJECT_DIR / "data" / "interim" / "ct_index.csv"


def main():
    # 1. 加载 data_map.csv
    if not DATA_MAP_CSV.exists():
        print(f"[错误] data_map.csv 不存在: {DATA_MAP_CSV}")
        sys.exit(1)

    df_map = pd.read_csv(DATA_MAP_CSV)
    print(f"data_map.csv: {len(df_map)} 行")

    # 过滤掉 ct_id 为空或 ct_exists 为 False 的行
    df_ct = df_map[df_map["ct_exists"] == True].copy()
    df_ct = df_ct.dropna(subset=["ct_id"])
    df_ct["ct_id"] = df_ct["ct_id"].astype(str).str.strip()
    print(f"有效 ct_id 行数: {len(df_ct)}")

    # 2. 扫描 CT 图像目录和 Mask 目录，获取所有子文件夹名称
    if not CT_IMAGES_ROOT.exists():
        print(f"[错误] CT 图像目录不存在: {CT_IMAGES_ROOT}")
        sys.exit(1)

    existing_ct_dirs = {
        d.name for d in CT_IMAGES_ROOT.iterdir() if d.is_dir()
    }
    print(f"CT 图像目录现有子文件夹: {len(existing_ct_dirs)} 个")

    existing_mask_dirs = {
        d.name: d for d in MASK_LABELS_ROOT.iterdir() if d.is_dir()
    } if MASK_LABELS_ROOT.exists() else {}
    print(f"Mask 目录现有子文件夹: {len(existing_mask_dirs)} 个")

    # 3. 匹配：ct_id 存在于目录中
    records = []
    matched = 0
    for _, row in df_ct.iterrows():
        ct_id = str(row["ct_id"])
        ct_folder = CT_IMAGES_ROOT / ct_id
        if ct_id in existing_ct_dirs and ct_folder.is_dir():
            record = {
                "patient_id": str(row["patient_id"]),
                "ct_id": ct_id,
                "ct_path": str(ct_folder),
            }
            if ct_id in existing_mask_dirs:
                nii_files = list(existing_mask_dirs[ct_id].glob("*.nii.gz"))
                record["mask_path"] = str(nii_files[0]) if nii_files else ""
            else:
                record["mask_path"] = ""
            records.append(record)
            matched += 1
        else:
            print(f"  [跳过] ct_id={ct_id} (目录不存在或不是文件夹)")

    print(f"\n匹配成功: {matched} 个")

    if not records:
        print("[警告] 没有匹配到任何 CT 目录！")
        sys.exit(1)

    # 4. 保存结果
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(records, columns=["patient_id", "ct_id", "ct_path", "mask_path"])
    df_out.to_csv(OUTPUT_CSV, index=False)
    print(f"\n已保存: {OUTPUT_CSV} ({len(df_out)} 行)")


if __name__ == "__main__":
    main()
