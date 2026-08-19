import os
import SimpleITK as sitk
import numpy as np
from pathlib import Path


def convert_nii_to_dcm(nii_file_path):
    """
    将 NIfTI 文件转换为 DICOM 系列
    DICOM 文件直接输出到 NIfTI 文件所在目录

    参数:
        nii_file_path: NIfTI 文件路径
    """
    nii_path = Path(nii_file_path)
    output_dir = nii_path.parent

    # 读取 NIfTI 图像
    print(f"  读取 NIfTI 文件: {nii_path.name}")
    try:
        nii_image = sitk.ReadImage(str(nii_path))
    except Exception as e:
        print(f"    读取 NIfTI 失败: {e}")
        return False

    # 获取图像信息
    size = nii_image.GetSize()
    spacing = nii_image.GetSpacing()
    origin = nii_image.GetOrigin()

    print(f"    图像尺寸: {size}, 间距: {spacing}")

    # 转换为 numpy 数组
    nii_array = sitk.GetArrayFromImage(nii_image)  # shape: (z, y, x)

    # 为每个切片创建 DICOM 文件
    n_slices = size[2]

    print(f"    准备转换 {n_slices} 个切片")

    for i in range(n_slices):
        # 提取单个切片
        slice_array = nii_array[i, :, :]

        # 创建 SimpleITK 图像
        slice_image = sitk.GetImageFromArray(slice_array)

        # 设置间距和原点
        slice_image.SetSpacing([spacing[0], spacing[1]])

        # 计算当前切片的 z 坐标
        z_position = origin[2] + i * spacing[2]
        slice_image.SetOrigin([origin[0], origin[1], z_position])

        # 保存为 DICOM 文件
        output_filename = f"{nii_path.stem}_{i+1:05d}.dcm"
        output_file = output_dir / output_filename

        try:
            sitk.WriteImage(slice_image, str(output_file))
            if i == 0 or (i + 1) % 20 == 0 or i == n_slices - 1:
                print(f"    已转换 {i+1}/{n_slices} 个切片")
        except Exception as e:
            print(f"    保存切片 {i} 失败: {e}")
            continue

    print(f"    转换完成，输出到: {output_dir}")
    return True


def batch_convert_nii_to_dcm(ct_roi_dir):
    """
    批量将 nii.gz 转换为 DICOM
    DICOM 文件直接输出到 nii 文件所在目录

    参数:
        ct_roi_dir: ct_roi 目录，包含 nii.gz 文件
    """
    ct_roi_path = Path(ct_roi_dir)

    print(f"开始批量转换...")
    print(f"  ct_roi 目录: {ct_roi_path}")
    print(f"  输出: DICOM 文件将直接输出到 nii 文件所在目录")
    print()

    converted_count = 0
    failed_count = 0

    for case_dir in ct_roi_path.iterdir():
        if not case_dir.is_dir():
            continue

        case_id = case_dir.name
        print(f"处理病例: {case_id}")

        # 查找该病例下的所有 nii.gz 和 nii 文件
        nii_files = list(case_dir.glob('*.nii.gz')) + list(case_dir.glob('*.nii'))

        if not nii_files:
            print(f"  未找到 nii.gz 文件，跳过")
            continue

        # 检查是否已经有 DCM 文件，如果有则跳过
        existing_dcm_files = list(case_dir.glob('*.dcm'))
        if existing_dcm_files:
            print(f"  已存在 {len(existing_dcm_files)} 个 DCM 文件，跳过")
            continue

        print(f"  找到 {len(nii_files)} 个 nii.gz 文件")

        # 处理每个 nii.gz 文件
        for nii_file in nii_files:
            print(f"  处理文件: {nii_file.name}")

            # 执行转换
            success = convert_nii_to_dcm(str(nii_file))

            if success:
                converted_count += 1
            else:
                failed_count += 1

        print()

    print(f"\n转换完成！")
    print(f"  成功: {converted_count} 个文件")
    print(f"  失败: {failed_count} 个文件")


def main():
    # 配置路径
    ct_roi_dir = r"/home/ipmi2025/hyt/xiayanai/data/CT/"

    batch_convert_nii_to_dcm(ct_roi_dir)


if __name__ == "__main__":
    main()