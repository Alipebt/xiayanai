#!/usr/bin/env python3
"""
将NRRD标注文件转换为NIfTI格式

功能：
- 深度扫描CT标注目录下的nrrd.zip文件
- 解压nrrd.zip文件
- 将NRRD文件转换为nii.gz格式
- 按照患者CT号组织输出目录
- 输出文件后缀为label
- 支持跳过已存在文件（默认）或覆盖（可选）
- 显示处理进度和统计信息

输入：/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT标注/
输出：/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT-数据整理/labels/
"""

import os
import re
import sys
import zipfile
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
        self.success_count = 0
        self.skip_existing_count = 0
        self.skip_no_nrrd_count = 0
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

    def log_success(self, filename):
        self.success_count += 1

    def log_skip_existing(self, filename):
        self.skip_existing_count += 1
        print(f"    跳过: {filename} 已存在")

    def log_skip_no_nrrd(self):
        self.skip_no_nrrd_count += 1

    def log_error(self, filename, reason):
        self.error_count += 1
        print(f"    错误: {filename} - {reason}")

    def print_summary(self):
        elapsed = datetime.now() - self.start_time
        print("=" * 60)
        print("处理完成！")
        print("-" * 60)
        print(f"总耗时: {elapsed}")
        print(f"成功转换: {self.success_count}")
        print(f"跳过（已存在）: {self.skip_existing_count}")
        print(f"跳过（无NRRD）: {self.skip_no_nrrd_count}")
        print(f"处理错误: {self.error_count}")
        print("-" * 60)

def convert_nrrd_to_nii(input_dir, output_dir, overwrite=False, progress=None):
    """
    转换NRRD文件到NIfTI格式

    Args:
        input_dir: 输入CT标注目录
        output_dir: 输出目录
        overwrite: 是否覆盖已存在的文件，默认False（跳过）
        progress: 进度跟踪器
    """
    # 确保输出目录存在
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 遍历CT标注目录下的所有子目录
    input_dir = Path(input_dir)
    patient_dirs = [d for d in input_dir.iterdir() if d.is_dir()]

    # 初始化进度跟踪
    if progress is None:
        progress = ProgressTracker()
    progress.init_patients(len(patient_dirs))

    for patient_dir in patient_dirs:
        patient_id = patient_dir.name
        progress.next_patient(patient_id)

        # 递归搜索所有子目录中的nrrd.zip文件
        nrrd_zip_files = []
        for root, dirs, files in os.walk(patient_dir):
            for file in files:
                if file.endswith('.nrrd.zip'):
                    nrrd_zip_files.append(Path(root) / file)

        if not nrrd_zip_files:
            progress.log_skip_no_nrrd()
            print(f"    跳过: 没有nrrd.zip文件")
            continue

        # 处理每个nrrd.zip文件
        for nrrd_zip_file in nrrd_zip_files:
            progress.next_series()

            # 向上遍历目录，找到第一个包含数字后缀的目录
            # 目录结构：患者ID/xxx.xxx.30/xxx/xxx/ -> 提取30
            current_dir = nrrd_zip_file.parent
            last_field = None
            
            # 最多向上遍历5层，避免无限循环
            for _ in range(5):
                if '.' in current_dir.name:
                    parts = current_dir.name.split('.')
                    if parts[-1].isdigit():
                        last_field = parts[-1]
                        break
                # 到达患者目录时停止
                if current_dir.name == patient_id:
                    break
                # 向上移动一层
                parent = current_dir.parent
                if parent == current_dir:  # 到达根目录
                    break
                current_dir = parent
            
            # 如果没有找到，使用当前目录
            if last_field is None:
                dir_name = nrrd_zip_file.parent.name
                last_field = dir_name.split('.')[-1] if '.' in dir_name else dir_name

            # 输出文件路径：XXX_X_label.nii.gz
            patient_output_dir = output_dir / patient_id
            output_file = patient_output_dir / f"{patient_id}_{last_field}_label.nii.gz"

            # 检查文件是否已存在
            if output_file.exists():
                if not overwrite:
                    progress.log_skip_existing(output_file.name)
                    continue
                else:
                    print(f"    覆盖: {output_file.name} 已存在，将重新转换")

            try:
                # 临时解压目录
                temp_dir = nrrd_zip_file.parent / "temp_nrrd"
                temp_dir.mkdir(exist_ok=True)

                # 解压nrrd.zip文件
                with zipfile.ZipFile(nrrd_zip_file, 'r') as zip_ref:
                    zip_ref.extractall(temp_dir)

                # 查找解压后的nrrd文件
                nrrd_files = list(temp_dir.glob("*.nrrd"))
                if not nrrd_files:
                    progress.log_error(output_file.name, "未找到解压后的nrrd文件")
                    # 清理临时目录
                    import shutil
                    shutil.rmtree(temp_dir, ignore_errors=True)
                    continue

                # 读取nrrd文件并提取额外字段
                nrrd_file = nrrd_files[0]
                extra_field = ""
                
                # 尝试从nrrd文件名或内容中提取"；"前的内容
                try:
                    # 首先尝试从文件名中提取
                    nrrd_filename = nrrd_file.name
                    if "；" in nrrd_filename:
                        extra_field = nrrd_filename.split("；")[0]
                    elif ";" in nrrd_filename:
                        extra_field = nrrd_filename.split(";" )[0]
                    
                    # 如果文件名中没有，尝试读取文件内容
                    if not extra_field:
                        with open(nrrd_file, 'r', encoding='utf-8', errors='ignore') as f:
                            first_line = f.readline()
                            if "；" in first_line:
                                extra_field = first_line.split("；")[0].strip()
                            elif ";" in first_line:
                                extra_field = first_line.split(";" )[0].strip()
                    
                    # 清理额外字段，移除特殊字符
                    if extra_field:
                        extra_field = ''.join(c for c in extra_field if c.isalnum() or c in ['_', '-'])
                        # 限制长度
                        extra_field = extra_field[:20]
                except Exception:
                    # 如果提取失败，使用空字符串
                    extra_field = ""

                # 读取nrrd文件
                image = sitk.ReadImage(str(nrrd_file))

                # 创建患者输出目录
                patient_output_dir.mkdir(parents=True, exist_ok=True)

                # 构建输出文件名
                if extra_field:
                    output_file = patient_output_dir / f"{patient_id}_{last_field}_{extra_field}_label.nii.gz"
                else:
                    output_file = patient_output_dir / f"{patient_id}_{last_field}_label.nii.gz"

                # 写入NIfTI文件
                sitk.WriteImage(image, str(output_file))
                progress.log_success(output_file.name)
                print(f"    成功: {output_file.name}")

                # 清理临时目录
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)

            except Exception as e:
                progress.log_error(output_file.name, str(e))
                # 清理临时目录
                try:
                    import shutil
                    shutil.rmtree(temp_dir, ignore_errors=True)
                except:
                    pass
                continue

def main():
    """
    主函数
    """
    # 命令行参数解析
    parser = argparse.ArgumentParser(description='将NRRD标注文件转换为NIfTI格式')
    parser.add_argument('-i', '--input', type=str,
                        default='/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT标注/',
                        help='输入CT标注目录路径')
    parser.add_argument('-o', '--output', type=str,
                        default='/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT-数据整理/labels/',
                        help='输出目录路径')
    parser.add_argument('-f', '--force', action='store_true',
                        help='强制覆盖已存在的文件')
    args = parser.parse_args()

    print("=" * 60)
    print("NRRD to NIfTI 转换工具")
    print("=" * 60)
    print(f"输入目录: {args.input}")
    print(f"输出目录: {args.output}")
    if args.force:
        print("模式: 覆盖已存在的文件")
    else:
        print("模式: 跳过已存在的文件（默认）")
    print("=" * 60)
    print()

    # 创建进度跟踪器
    progress = ProgressTracker()

    # 执行转换
    convert_nrrd_to_nii(args.input, args.output, overwrite=args.force, progress=progress)

    # 打印统计信息
    progress.print_summary()

if __name__ == "__main__":
    main()
