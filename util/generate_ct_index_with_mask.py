import os
import csv
from pathlib import Path

def generate_ct_index_with_mask(
    ct_index_csv: str,
    linux_ct_dir: str,
    labels_dir: str,
    output_csv: str
):
    """
    根据 Linux 服务器上的目录情况生成带 mask_path 的 ct_index.csv

    参数:
        ct_index_csv: 原始 ct_index.csv 文件路径
        linux_ct_dir: Linux 服务器上的 CT 目录路径 (如 CT-roi)
        labels_dir: label 文件目录路径 (如 山东毓璜顶/CT-数据整理/labels)
        output_csv: 输出的 CSV 文件路径
    """

    updated_rows = []
    missing_dirs = []
    missing_masks = []

    with open(ct_index_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            patient_id = row['patient_id']
            original_ct_number = row['ct_number']

            ct_number_numeric = original_ct_number.replace('C', '')

            linux_dirs = os.listdir(linux_ct_dir)

            matched_dir = None
            for linux_dir in linux_dirs:
                linux_dir_numeric = linux_dir.replace('C', '')
                if linux_dir_numeric == ct_number_numeric:
                    matched_dir = linux_dir
                    break

            if matched_dir:
                if matched_dir.startswith('C'):
                    updated_ct_number = matched_dir
                else:
                    updated_ct_number = ct_number_numeric

                folder_path = str(Path(linux_ct_dir) / matched_dir)

                mask_path = find_mask_for_patient(labels_dir, patient_id, matched_dir)

                row_data = {
                    'patient_id': patient_id,
                    'ct_number': updated_ct_number,
                    'folder_name': matched_dir,
                    'folder_path': folder_path,
                    'mask_path': mask_path if mask_path else ''
                }
                updated_rows.append(row_data)

                if not mask_path:
                    missing_masks.append({
                        'patient_id': patient_id,
                        'folder': matched_dir
                    })
            else:
                missing_dirs.append({
                    'patient_id': patient_id,
                    'ct_number': original_ct_number,
                    'ct_number_numeric': ct_number_numeric
                })

    with open(output_csv, 'w', encoding='utf-8', newline='') as f:
        fieldnames = ['patient_id', 'ct_number', 'folder_name', 'folder_path', 'mask_path']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(updated_rows)

    print(f"已生成更新后的文件: {output_csv}")
    print(f"成功匹配的记录数: {len(updated_rows)}")
    print(f"未找到 CT 目录的记录数: {len(missing_dirs)}")
    print(f"未找到 mask 文件的记录数: {len(missing_masks)}")

    if missing_dirs:
        print("\n未找到 CT 目录的记录:")
        for item in missing_dirs[:10]:
            print(f"  patient_id: {item['patient_id']}, ct_number: {item['ct_number']}")
        if len(missing_dirs) > 10:
            print(f"  ... 还有 {len(missing_dirs) - 10} 条记录")

    if missing_masks:
        print("\n未找到 mask 文件的记录:")
        for item in missing_masks[:10]:
            print(f"  patient_id: {item['patient_id']}, folder: {item['folder']}")
        if len(missing_masks) > 10:
            print(f"  ... 还有 {len(missing_masks) - 10} 条记录")


def find_mask_for_patient(labels_dir: str, patient_id: str, folder_name: str) -> str:
    """
    为患者查找 mask 文件路径

    优先规则:
    1. 在 labels_dir/{folder_name}/ 下查找第一个 *_label.nii.gz 文件
    2. 如果没找到，返回空字符串
    """
    label_folder = Path(labels_dir) / folder_name

    if not label_folder.exists():
        return ""

    label_files = sorted(label_folder.glob("*_label.nii.gz"))

    if label_files:
        return str(label_files[0])

    return ""


if __name__ == "__main__":
    csv_path = "/home/ipmi2025/hyt/xiayanai/xiayanai_surival/util/ct_index.csv"
    linux_ct_dir = "/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT-数据整理/images/"
    labels_dir = "/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/CT-数据整理/labels/"
    output_path = "/home/ipmi2025/hyt/xiayanai/xiayanai_surival/util/ct_index_with_mask.csv"

    print("开始生成带 mask_path 的 ct_index.csv...")
    generate_ct_index_with_mask(csv_path, linux_ct_dir, labels_dir, output_path)
    print("完成！")