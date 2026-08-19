#!/usr/bin/env python3
"""
将山东毓璜顶 CT 数据整理为 nnU-Net v2 数据集格式
"""
import os
import shutil
import json
import random
import nibabel as nib
import numpy as np
from pathlib import Path
from tqdm import tqdm

def get_image_shape(image_file):
    """获取图像形状"""
    img = nib.load(str(image_file))
    return img.get_fdata().shape

def merge_labels(label_files, output_path, target_shape):
    """合并多个二值 label 文件为一个二值分割图（所有 non-zero 合并为 1）"""
    matched_labels = []
    for label_file in label_files:
        img = nib.load(str(label_file))
        if img.get_fdata().shape == target_shape:
            matched_labels.append(label_file)

    if len(matched_labels) == 0:
        print(f"警告: 没有形状匹配的 label (目标形状: {target_shape})，跳过此病例")
        return None

    base_img = nib.load(str(matched_labels[0]))
    merged_data = np.zeros(target_shape, dtype=np.uint8)

    for label_file in matched_labels:
        label_data = nib.load(str(label_file)).get_fdata()
        merged_data[label_data > 0] = 1

    merged_img = nib.Nifti1Image(merged_data, base_img.affine, base_img.header)
    nib.save(merged_img, output_path)
    return True

def convert_dataset(test_split=0.2, random_seed=42):
    source_root = Path("/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT-数据整理")
    output_root = Path("/home/ipmi2025/hyt/xiayanai/data/CT-seg/dataset")

    dataset_name = "Dataset001_CT_SEG"
    dataset_dir = output_root / dataset_name

    images_tr_dir = dataset_dir / "imagesTr"
    labels_tr_dir = dataset_dir / "labelsTr"
    images_ts_dir = dataset_dir / "imagesTs"
    labels_ts_dir = dataset_dir / "labelsTs"

    for dir_path in [images_tr_dir, labels_tr_dir, images_ts_dir, labels_ts_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)

    images_dir = source_root / "images"
    labels_dir = source_root / "labels"

    case_ids = [d.name for d in images_dir.iterdir() if d.is_dir()]
    print(f"找到 {len(case_ids)} 个病例")

    random.seed(random_seed)
    random.shuffle(case_ids)

    split_idx = int(len(case_ids) * (1 - test_split))
    train_ids = case_ids[:split_idx]
    test_ids = case_ids[split_idx:]

    print(f"训练集: {len(train_ids)} 个病例")
    print(f"测试集: {len(test_ids)} 个病例")

    label_mapping = {"tumor": 1}
    train_count = 0
    test_count = 0

    for case_id in tqdm(train_ids, desc="转换训练数据"):
        case_image_dir = images_dir / case_id
        case_label_dir = labels_dir / case_id

        if not case_image_dir.exists() or not case_label_dir.exists():
            continue

        image_files = sorted(case_image_dir.glob("*.nii.gz"))
        label_files = sorted(case_label_dir.glob("*.nii.gz"))

        if len(image_files) == 0:
            continue

        image_file = image_files[0]
        image_dest = images_tr_dir / f"{case_id}_0000.nii.gz"
        if not image_dest.exists():
            shutil.copy(image_file, image_dest)

        image_shape = get_image_shape(image_file)

        if len(label_files) > 0:
            label_dest = labels_tr_dir / f"{case_id}.nii.gz"
            if not label_dest.exists():
                result = merge_labels(label_files, label_dest, image_shape)
                if result is None:
                    continue

        train_count += 1

    for case_id in tqdm(test_ids, desc="转换测试数据"):
        case_image_dir = images_dir / case_id
        case_label_dir = labels_dir / case_id

        if not case_image_dir.exists() or not case_label_dir.exists():
            continue

        image_files = sorted(case_image_dir.glob("*.nii.gz"))
        label_files = sorted(case_label_dir.glob("*.nii.gz"))

        if len(image_files) == 0:
            continue

        image_file = image_files[0]
        image_dest = images_ts_dir / f"{case_id}_0000.nii.gz"
        if not image_dest.exists():
            shutil.copy(image_file, image_dest)

        image_shape = get_image_shape(image_file)

        if len(label_files) > 0:
            label_dest = labels_ts_dir / f"{case_id}.nii.gz"
            if not label_dest.exists():
                result = merge_labels(label_files, label_dest, image_shape)
                if result is None:
                    continue

        test_count += 1

    label_dict = {"background": 0}
    for name, idx in sorted(label_mapping.items(), key=lambda x: x[1]):
        label_dict[name] = idx

    dataset_json = {
        "channel_names": {
            "0": "CT"
        },
        "labels": label_dict,
        "numTraining": train_count,
        "file_ending": ".nii.gz",
        "overwrite_image_reader_writer": "SimpleITKIO"
    }

    json_path = dataset_dir / "dataset.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dataset_json, f, indent=2, ensure_ascii=False)

    print(f"\n转换完成！")
    print(f"数据集保存位置: {dataset_dir}")
    print(f"训练图像: {images_tr_dir} ({train_count} 个)")
    print(f"训练标签: {labels_tr_dir} ({train_count} 个)")
    print(f"测试图像: {images_ts_dir} ({test_count} 个)")
    print(f"测试标签: {labels_ts_dir} ({test_count} 个)")
    print(f"标签类别: {label_dict}")
    print(f"\n请设置以下环境变量:")
    print(f"export nnUNet_raw=\"{output_root}\"")
    print(f"export nnUNet_preprocessed=\"{output_root.parent}/preprocessed\"")
    print(f"export nnUNet_results=\"{output_root.parent}/results\"")

if __name__ == "__main__":
    import sys
    test_split = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
    convert_dataset(test_split=test_split)