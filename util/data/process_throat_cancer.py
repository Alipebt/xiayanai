#!/usr/bin/env python3
"""
处理咽喉癌1-142例文件夹下的图像和标注文件

功能：
- 遍历咽喉癌1-142例文件夹下的子目录
- 检查重复的文件夹名
- 处理nii.gz文件作为image，复制到images文件夹
- 处理.seg.nrrd文件作为label，转换为nii.gz并放入labels文件夹
- 按照与dcm_to_nii.py相同的命名逻辑处理文件
- 支持跳过已存在文件（默认）或覆盖（可选）
- 显示处理进度和统计信息

输入：/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/咽喉癌1-142例/
输出：/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT-数据整理/images/ 和 /labels/
"""

import os
import shutil
import argparse
from pathlib import Path
from datetime import datetime
import SimpleITK as sitk

class ProgressTracker:
    """进度跟踪器"""
    def __init__(self):
        self.total_patients = 0
        self.current_patient = 0
        self.total_series = 0
        self.current_series = 0
        self.success_image_count = 0
        self.success_label_count = 0
        self.skip_existing_count = 0
        self.skip_duplicate_count = 0
        self.skip_no_files_count = 0
        self.error_count = 0
        self.start_time = None

    def init_patients(self, count):
        self.total_patients = count
        self.start_time = datetime.now()
        print(f"发现 {self.total_patients} 个患者目录")
        print("=" * 60)

    def next_patient(self, patient_id):
        self.current_patient += 1
        print(f"[{self.current_patient}/{self.total_patients}] 处理患者: {patient_id}")

    def next_series(self):
        self.current_series += 1

    def log_success_image(self, filename):
        self.success_image_count += 1

    def log_success_label(self, filename):
        self.success_label_count += 1

    def log_skip_existing(self, filename):
        self.skip_existing_count += 1
        print(f"    跳过: {filename} 已存在")

    def log_skip_duplicate(self, patient_id):
        self.skip_duplicate_count += 1
        print(f"    警告: 文件夹 {patient_id} 重复，跳过处理")

    def log_skip_no_files(self):
        self.skip_no_files_count += 1

    def log_error(self, filename, reason):
        self.error_count += 1
        print(f"    错误: {filename} - {reason}")

    def print_summary(self):
        elapsed = datetime.now() - self.start_time
        print("=" * 60)
        print("处理完成！")
        print("-" * 60)
        print(f"总耗时: {elapsed}")
        print(f"成功处理图像: {self.success_image_count}")
        print(f"成功处理标注: {self.success_label_count}")
        print(f"跳过（已存在）: {self.skip_existing_count}")
        print(f"跳过（重复文件夹）: {self.skip_duplicate_count}")
        print(f"跳过（无文件）: {self.skip_no_files_count}")
        print(f"处理错误: {self.error_count}")
        print("-" * 60)

def process_throat_cancer_files(input_dir, output_images_dir, output_labels_dir, overwrite=False, progress=None):
    """
    处理咽喉癌1-142例文件夹下的图像和标注文件

    Args:
        input_dir: 输入咽喉癌1-142例目录
        output_images_dir: 输出图像目录
        output_labels_dir: 输出标注目录
        overwrite: 是否覆盖已存在的文件，默认False（跳过）
        progress: 进度跟踪器
    """
    # 确保输出目录存在
    output_images_dir = Path(output_images_dir)
    output_images_dir.mkdir(parents=True, exist_ok=True)
    
    output_labels_dir = Path(output_labels_dir)
    output_labels_dir.mkdir(parents=True, exist_ok=True)

    # 递归遍历所有子目录，找到患者目录
    input_dir = Path(input_dir)
    patient_dirs = []
    
    for root, dirs, files in os.walk(input_dir):
        for dir_name in dirs:
            # 检查目录名是否包含下划线（姓名_患者ID格式）
            if '_' in dir_name:
                patient_dirs.append(Path(root) / dir_name)

    # 初始化进度跟踪
    if progress is None:
        progress = ProgressTracker()
    progress.init_patients(len(patient_dirs))

    for patient_dir in patient_dirs:
        # 从目录名中提取患者ID
        dir_name = patient_dir.name
        if '_' in dir_name:
            patient_id = dir_name.split('_')[-1]
        else:
            patient_id = dir_name
        
        progress.next_patient(patient_id)

        # 查找nii和nii.gz图像文件
        nii_files = list(patient_dir.glob("*.nii")) + list(patient_dir.glob("*.nii.gz"))
        # 查找.seg.nrrd标注文件
        seg_nrrd_files = list(patient_dir.glob("*.seg.nrrd"))

        if not nii_files and not seg_nrrd_files:
            progress.log_skip_no_files()
            print(f"    跳过: 没有nii、nii.gz或.seg.nrrd文件")
            continue

        # 处理nii和nii.gz图像文件
        for nii_file in nii_files:
            try:
                # 输出文件路径：XXX_image.nii.gz
                patient_output_dir = output_images_dir / patient_id
                output_file = patient_output_dir / f"{patient_id}_image.nii.gz"

                # 检查文件是否已存在
                if output_file.exists():
                    if not overwrite:
                        progress.log_skip_existing(output_file.name)
                        continue
                    else:
                        print(f"    覆盖: {output_file.name} 已存在，将重新处理")

                # 创建患者输出目录
                patient_output_dir.mkdir(parents=True, exist_ok=True)

                # 检查文件类型并处理
                if nii_file.suffix == '.gz':
                    # 对于nii.gz文件，直接复制
                    shutil.copy2(str(nii_file), str(output_file))
                    print(f"    成功: 复制图像 {output_file.name}")
                else:
                    # 对于nii文件，转换为nii.gz
                    image = sitk.ReadImage(str(nii_file))
                    sitk.WriteImage(image, str(output_file))
                    print(f"    成功: 转换图像 {output_file.name}")
                
                progress.log_success_image(output_file.name)

            except Exception as e:
                progress.log_error(nii_file.name, str(e))
                continue

        # 处理.seg.nrrd标注文件
        for seg_nrrd_file in seg_nrrd_files:
            try:
                # 输出文件路径：XXX_label.nii.gz
                patient_output_dir = output_labels_dir / patient_id
                output_file = patient_output_dir / f"{patient_id}_label.nii.gz"

                # 检查文件是否已存在
                if output_file.exists():
                    if not overwrite:
                        progress.log_skip_existing(output_file.name)
                        continue
                    else:
                        print(f"    覆盖: {output_file.name} 已存在，将重新转换")

                # 读取nrrd文件
                image = sitk.ReadImage(str(seg_nrrd_file))

                # 创建患者输出目录
                patient_output_dir.mkdir(parents=True, exist_ok=True)

                # 写入NIfTI文件
                sitk.WriteImage(image, str(output_file))
                progress.log_success_label(output_file.name)
                print(f"    成功: 转换标注 {output_file.name}")

            except Exception as e:
                progress.log_error(seg_nrrd_file.name, str(e))
                continue

def main():
    """
    主函数
    """
    # 命令行参数解析
    parser = argparse.ArgumentParser(description='处理咽喉癌1-142例文件夹下的图像和标注文件')
    parser.add_argument('-i', '--input', type=str,
                        default='/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/咽喉癌1-142例/',
                        help='输入咽喉癌1-142例目录路径')
    parser.add_argument('-o', '--output', type=str,
                        default='/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT-数据整理/',
                        help='输出根目录路径')
    parser.add_argument('-f', '--force', action='store_true',
                        help='强制覆盖已存在的文件')
    args = parser.parse_args()

    # 构建输出目录路径
    output_images_dir = Path(args.output) / "images"
    output_labels_dir = Path(args.output) / "labels"

    print("=" * 60)
    print("咽喉癌数据处理工具")
    print("=" * 60)
    print(f"输入目录: {args.input}")
    print(f"输出图像目录: {output_images_dir}")
    print(f"输出标注目录: {output_labels_dir}")
    if args.force:
        print("模式: 覆盖已存在的文件")
    else:
        print("模式: 跳过已存在的文件（默认）")
    print("=" * 60)
    print()

    # 创建进度跟踪器
    progress = ProgressTracker()

    # 执行处理
    process_throat_cancer_files(
        args.input, 
        output_images_dir, 
        output_labels_dir, 
        overwrite=args.force, 
        progress=progress
    )

    # 打印统计信息
    progress.print_summary()

if __name__ == "__main__":
    main()
