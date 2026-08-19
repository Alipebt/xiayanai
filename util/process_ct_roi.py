#!/usr/bin/env python3
"""
处理 /home/ipmi2025/hyt/xiayanai/data/CT/ 目录下的 nii.gz 和 .seg.nrrd 文件。

对于同时包含 .nii.gz 和 .seg.nrrd 文件的子目录：
1. 读取 nii.gz 作为 CT 数据
2. 读取 .seg.nrrd 作为标注
3. 通过点乘提取 ROI 区域
4. 保存为新的 .nii.gz 文件
5. 删除旧的 .nii.gz 和 .seg.nrrd 文件
"""

import os
import SimpleITK as sitk
import numpy as np
from pathlib import Path


def process_ct_directory(ct_root_dir):
    """
    处理 CT 根目录，查找同时包含 nii.gz 和 .seg.nrrd 文件的子目录。

    参数:
        ct_root_dir: CT 根目录路径
    """
    ct_root = Path(ct_root_dir)

    if not ct_root.exists():
        print(f"错误: 目录不存在 - {ct_root_dir}")
        return

    # 遍历所有子目录
    subdirs = [d for d in ct_root.iterdir() if d.is_dir()]
    print(f"共找到 {len(subdirs)} 个子目录")

    processed_count = 0
    skipped_count = 0
    error_count = 0

    for subdir in subdirs:
        # 查找 .nii.gz 文件
        nii_files = list(subdir.glob("*.nii.gz"))
        # 过滤掉已经是 ROI 的文件（通常是 xxx_roi.nii.gz）
        nii_files = [f for f in nii_files if "_roi" not in f.stem]

        # 查找 .seg.nrrd 文件
        nrrd_files = list(subdir.glob("*.seg.nrrd"))

        # 同时存在 nii.gz 和 .seg.nrrd 文件才处理
        if not nii_files or not nrrd_files:
            if nii_files or nrrd_files:
                print(f"  跳过 {subdir.name}: 缺少配对文件 (nii.gz: {len(nii_files)}, .seg.nrrd: {len(nrrd_files)})")
                skipped_count += 1
            continue

        # 只处理第一个匹配的 .nii.gz 文件（通常每个子目录只有一个 CT 数据）
        nii_file = nii_files[0]
        nrrd_file = nrrd_files[0]

        print(f"\n处理: {subdir.name}")
        print(f"  CT数据: {nii_file.name}")
        print(f"  标注: {nrrd_file.name}")

        try:
            # 读取 CT 数据 (nii.gz)
            ct_image = sitk.ReadImage(str(nii_file))
            ct_array = sitk.GetArrayFromImage(ct_image)
            print(f"  CT尺寸: {ct_image.GetSize()}, 形状: {ct_array.shape}")

            # 读取标注 (seg.nrrd)
            label_image = sitk.ReadImage(str(nrrd_file))
            label_array = sitk.GetArrayFromImage(label_image)
            print(f"  标注尺寸: {label_image.GetSize()}, 形状: {label_array.shape}")

            # 检查尺寸是否匹配
            if label_image.GetSize() != ct_image.GetSize():
                print(f"  警告: 尺寸不匹配! CT: {ct_image.GetSize()}, 标注: {label_image.GetSize()}")
                print(f"  跳过 {subdir.name}")
                skipped_count += 1
                continue

            # 点乘：提取 ROI 区域（标注区域保留原始值，其他区域设为 0）
            roi_array = label_array * ct_array

            # 转换回 SimpleITK 图像
            roi_image = sitk.GetImageFromArray(roi_array)
            roi_image.CopyInformation(ct_image)

            # 生成新的文件名：保留原名，添加 _roi 后缀
            roi_filename = nii_file.stem + "_roi.nii.gz"
            roi_file = subdir / roi_filename

            # 保存 ROI
            sitk.WriteImage(roi_image, str(roi_file))
            print(f"  保存ROI: {roi_filename}")

            # 删除旧的 nii.gz 文件
            os.remove(nii_file)
            print(f"  删除原CT: {nii_file.name}")

            # 删除 .seg.nrrd 文件
            os.remove(nrrd_file)
            print(f"  删除标注: {nrrd_file.name}")

            processed_count += 1
            print(f"  完成!")

        except Exception as e:
            print(f"  错误: 处理失败 - {e}")
            error_count += 1
            continue

    print(f"\n========== 处理完成 ==========")
    print(f"成功: {processed_count}")
    print(f"跳过: {skipped_count}")
    print(f"错误: {error_count}")


def main():
    ct_root_dir = "/home/ipmi2025/hyt/xiayanai/data/CT/"

    print("开始处理 CT 目录...")
    print(f"目录: {ct_root_dir}")
    print("=" * 50)

    process_ct_directory(ct_root_dir)

    print("\n完成!")


if __name__ == "__main__":
    main()