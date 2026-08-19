#!/usr/bin/env python3
"""
11_build_ct_index_roi.py

遍历 /home/ipmi2025/hyt/xiayanai/data/CT-roi/ 目录，生成 ct_index_roi.csv，
符合 extract_ct_features.py 的输入格式要求。

输出格式：patient_id, ct_id, ct_path
（ct_path 列对应 CTVolumeBagLoader 的 path_col 参数）
"""
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).parent.resolve()
PROJECT_DIR = SCRIPT_DIR.parent  # scripts/ → surv-mm/

CT_ROI_ROOT = Path("/home/ipmi2025/hyt/xiayanai/data/CT-roi")
OUTPUT_CSV = PROJECT_DIR / "data" / "interim" / "ct_index_roi.csv"


def main():
    if not CT_ROI_ROOT.exists():
        print(f"[错误] CT-roi 目录不存在: {CT_ROI_ROOT}")
        return

    records = []
    skipped = []

    for ct_folder in sorted(CT_ROI_ROOT.iterdir()):
        if not ct_folder.is_dir():
            skipped.append((ct_folder.name, "非文件夹"))
            continue

        ct_id = ct_folder.name
        # 查找 .nii.gz 或 .nii 文件
        nii_files = list(ct_folder.glob("*.nii.gz")) + list(ct_folder.glob("*.nii"))
        if not nii_files:
            skipped.append((ct_id, "文件夹内无 .nii.gz / .nii 文件"))
            continue

        records.append({
            "patient_id": ct_id,
            "ct_id": ct_id,
            "ct_path": str(ct_folder),
        })

    print(f"扫描完成：共 {len(records)} 个有效 CT-ROI，{len(skipped)} 个跳过")
    for name, reason in skipped:
        print(f"  [跳过] {name}: {reason}")

    if not records:
        print("[警告] 没有匹配到任何有效 CT-ROI 目录！")
        return

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(records, columns=["patient_id", "ct_id", "ct_path"])
    df_out.to_csv(OUTPUT_CSV, index=False)
    print(f"\n已保存: {OUTPUT_CSV} ({len(df_out)} 行)")


if __name__ == "__main__":
    main()
