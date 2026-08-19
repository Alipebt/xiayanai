#!/usr/bin/env python3
"""
将DICOM文件转换为NIfTI格式

功能：
- 深度扫描CT目录下的DICOM文件
- 将DICOM序列转换为nii.gz格式
- 按照患者CT号组织输出目录
- 输出文件后缀为image
- 检测非均匀采样，过大则在文件夹名加后缀
- 支持跳过已存在文件（默认）或覆盖（可选）
- 显示处理进度和统计信息

输入：/home/ipmi2025/hyt/xiayanai/data/CT/
输出：/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT-数据整理/images/
"""

import os
import re
import sys
import fcntl
import argparse
import csv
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
        self.skip_no_dicom_count = 0
        self.error_count = 0
        self.nonuniformity_count = 0
        self.nonuniform_files = []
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

    def log_skip_no_dicom(self):
        self.skip_no_dicom_count += 1

    def log_error(self, filename, reason):
        self.error_count += 1
        print(f"    错误: {filename} - {reason}")

    def log_nonuniformity(self, filename, nonuniformity_value):
        self.nonuniformity_count += 1
        self.nonuniform_files.append({
            'filename': filename,
            'nonuniformity_value': nonuniformity_value
        })
        print(f"    警告: {filename} 不均匀程度较大，值为: {nonuniformity_value}")

    def print_summary(self):
        elapsed = datetime.now() - self.start_time
        print("=" * 60)
        print("处理完成！")
        print("-" * 60)
        print(f"总耗时: {elapsed}")
        print(f"成功转换: {self.success_count}")
        print(f"跳过（已存在）: {self.skip_existing_count}")
        print(f"跳过（无DICOM）: {self.skip_no_dicom_count}")
        print(f"非均匀度标记: {self.nonuniformity_count}")
        print(f"处理错误: {self.error_count}")
        print("-" * 60)

def convert_dicom_to_nii(input_dir, output_dir, overwrite=False, progress=None):
    """
    转换DICOM文件到NIfTI格式

    Args:
        input_dir: 输入CT目录
        output_dir: 输出目录
        overwrite: 是否覆盖已存在的文件，默认False（跳过）
        progress: 进度跟踪器
    """
    # 确保输出目录存在
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 非均匀度阈值，超过此值则添加后缀
    NONUNIFORMITY_THRESHOLD = 1.0
    # 非均匀度后缀（英文简写）
    NONUNIFORMITY_SUFFIX = "_nonuniform"

    # 遍历CT目录下的所有子目录
    input_dir = Path(input_dir)
    patient_dirs = [d for d in input_dir.iterdir() if d.is_dir()]

    # 初始化进度跟踪
    if progress is None:
        progress = ProgressTracker()
    progress.init_patients(len(patient_dirs))

    for patient_dir in patient_dirs:
        patient_id = patient_dir.name
        progress.next_patient(patient_id)

        # 递归搜索所有子目录
        dicom_dirs = []
        for root, dirs, files in os.walk(patient_dir):
            if any(f.endswith('.dcm') for f in files):
                dicom_dirs.append(Path(root))

        if not dicom_dirs:
            progress.log_skip_no_dicom()
            print(f"    跳过: 没有DICOM文件")
            continue

        # 处理每个DICOM序列
        for dicom_dir in dicom_dirs:
            progress.next_series()
            dicom_files = list(dicom_dir.glob("*.dcm"))
            if not dicom_files:
                continue

            # 提取目录最后一个字段
            dir_name = dicom_dir.name
            last_field = dir_name.split('.')[-1] if '.' in dir_name else dir_name

            # 输出文件路径：XXX_X_image.nii.gz
            patient_output_dir = output_dir / patient_id
            output_file = patient_output_dir / f"{patient_id}_{last_field}_image.nii.gz"

            # 检查文件是否已存在
            if output_file.exists():
                if not overwrite:
                    progress.log_skip_existing(output_file.name)
                    continue
                else:
                    print(f"    覆盖: {output_file.name} 已存在，将重新转换")

            # 创建临时文件捕获ITK警告
            temp_stderr_file = "/tmp/simpleitk_stderr_capture.txt"

            try:
                # 使用SimpleITK读取DICOM序列
                reader = sitk.ImageSeriesReader()

                # 设置读取选项
                reader.MetaDataDictionaryArrayUpdateOn()
                reader.LoadPrivateTagsOn()

                # 获取排序后的DICOM文件路径
                dicom_file_paths = [str(f) for f in dicom_files]
                # 按文件名排序，确保正确的切片顺序
                dicom_file_paths.sort()

                reader.SetFileNames(dicom_file_paths)

                # 保存原始stderr
                original_stderr = os.dup(sys.stderr.fileno())

                # 重定向stderr到临时文件
                with open(temp_stderr_file, 'w') as f:
                    fcntl.fcntl(f.fileno(), fcntl.F_SETFL, os.O_NONBLOCK)
                    os.dup2(f.fileno(), sys.stderr.fileno())

                    # 执行读取
                    image = reader.Execute()

                    # 刷新并恢复stderr
                    os.fsync(f.fileno())
                    os.dup2(original_stderr, sys.stderr.fileno())

                # 读取捕获的警告
                try:
                    with open(temp_stderr_file, 'r') as f:
                        stderr_content = f.read()
                except:
                    stderr_content = ""

                # 解析非均匀度值
                nonuniformity_match = re.search(r'maximum nonuniformity:\s*([\d.e+-]+)', stderr_content)

                # 检查是否存在非均匀度问题
                has_nonuniformity = False
                nonuniformity_value = None
                if nonuniformity_match:
                    nonuniformity_value = float(nonuniformity_match.group(1))
                    if nonuniformity_value > NONUNIFORMITY_THRESHOLD:
                        has_nonuniformity = True
                        progress.log_nonuniformity(output_file.name, nonuniformity_value)

                # 创建患者输出目录
                patient_output_dir.mkdir(parents=True, exist_ok=True)

                # 写入NIfTI文件
                sitk.WriteImage(image, str(output_file))
                progress.log_success(output_file.name)
                print(f"    成功: {output_file.name}")

            except Exception as e:
                # 确保恢复stderr
                try:
                    os.dup2(original_stderr, sys.stderr.fileno())
                except:
                    pass
                progress.log_error(output_file.name, str(e))
                continue
            finally:
                # 清理临时文件
                try:
                    os.remove(temp_stderr_file)
                except:
                    pass

def main():
    """
    主函数
    """
    # 命令行参数解析
    parser = argparse.ArgumentParser(description='将DICOM文件转换为NIfTI格式')
    parser.add_argument('-i', '--input', type=str,
                        default='/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT/',
                        help='输入CT目录路径')
    parser.add_argument('-o', '--output', type=str,
                        default='/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT-数据整理/images/',
                        help='输出目录路径')
    parser.add_argument('-f', '--force', action='store_true',
                        help='强制覆盖已存在的文件')
    args = parser.parse_args()

    print("=" * 60)
    print("DICOM to NIfTI 转换工具")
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
    convert_dicom_to_nii(args.input, args.output, overwrite=args.force, progress=progress)

    # 打印统计信息
    progress.print_summary()
    
    # 生成非均匀度文件CSV
    if progress.nonuniform_files:
        csv_path = Path(args.output) / 'nonuniform_files.csv'
        with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['filename', 'nonuniformity_value']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for file_info in progress.nonuniform_files:
                writer.writerow(file_info)
        print(f"生成非均匀度文件CSV: {csv_path}")

if __name__ == "__main__":
    main()
