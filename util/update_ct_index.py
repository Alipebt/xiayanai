import os
import csv
from pathlib import Path

def update_ct_index(csv_path, linux_ct_dir):
    """
    根据 Linux 服务器上的目录情况更新 ct_index.csv
    
    参数:
        csv_path: ct_index.csv 文件路径
        linux_ct_dir: Linux 服务器上的 CT 目录路径
    """
    
    # 读取现有的 ct_index.csv
    updated_rows = []
    missing_dirs = []
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            patient_id = row['patient_id']
            original_ct_number = row['ct_number']
            
            # 提取数字部分
            ct_number_numeric = original_ct_number.replace('C', '')
            
            # 查找 Linux 服务器上的目录
            linux_dirs = os.listdir(linux_ct_dir)
            
            # 尝试匹配目录（带 C 前缀和不带 C 前缀）
            matched_dir = None
            for linux_dir in linux_dirs:
                # 提取 Linux 目录的数字部分
                linux_dir_numeric = linux_dir.replace('C', '')
                
                if linux_dir_numeric == ct_number_numeric:
                    matched_dir = linux_dir
                    break
            
            if matched_dir:
                # 更新 ct_number 和 folder_path
                if matched_dir.startswith('C'):
                    updated_ct_number = matched_dir  # 使用带 C 前缀的
                else:
                    updated_ct_number = ct_number_numeric  # 使用不带 C 前缀的
                
                # 使用遍历找到的文件夹的实际完整路径
                folder_path = str(Path(linux_ct_dir) / matched_dir)
                
                updated_rows.append({
                    'patient_id': patient_id,
                    'ct_number': updated_ct_number,
                    'folder_name': matched_dir,
                    'folder_path': folder_path
                })
            else:
                missing_dirs.append({
                    'patient_id': patient_id,
                    'ct_number': original_ct_number,
                    'ct_number_numeric': ct_number_numeric
                })
    
    # 写入新的 ct_index.csv
    output_path = csv_path.replace('.csv', '_updated.csv')
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        fieldnames = ['patient_id', 'ct_number', 'folder_name', 'folder_path']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(updated_rows)
    
    print(f"已生成更新后的文件: {output_path}")
    print(f"成功匹配的记录数: {len(updated_rows)}")
    print(f"未找到匹配目录的记录数: {len(missing_dirs)}")
    
    if missing_dirs:
        print("\n未找到匹配目录的记录:")
        for item in missing_dirs:
            print(f"  patient_id: {item['patient_id']}, ct_number: {item['ct_number']} (数字部分: {item['ct_number_numeric']})")

if __name__ == "__main__":
    # 配置路径
    csv_path = r"/home/ipmi2025/hyt/xiayanai/xiayanai_surival/util/ct_index.csv"
    linux_ct_dir = r"/home/ipmi2025/hyt/xiayanai/data/CT-roi/"
    
    print("开始更新 ct_index.csv...")
    update_ct_index(csv_path, linux_ct_dir)
    print("完成！")