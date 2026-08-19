import os
import shutil
import re

def copy_and_rename_directories(source_root, target_root):
    """
    复制目录并根据下划线后的内容重命名
    
    Args:
        source_root: 源目录根路径
        target_root: 目标目录根路径
    """
    # 检查源目录是否存在
    if not os.path.exists(source_root):
        print(f"Source directory does not exist: {source_root}")
        return
    
    # 确保目标目录存在
    try:
        if not os.path.exists(target_root):
            os.makedirs(target_root)
            print(f"Created target directory: {target_root}")
    except Exception as e:
        print(f"Error creating target directory: {e}")
        return
    
    # 遍历源目录下的所有子目录
    try:
        for dirname in os.listdir(source_root):
            source_dir = os.path.join(source_root, dirname)
            
            # 只处理目录
            if os.path.isdir(source_dir):
                # 检查是否是包含下划线的目录名
                match = re.search(r'_(.+)$', dirname)
                if match:
                    # 这是需要处理的目录
                    new_dirname = match.group(1)
                    target_dir = os.path.join(target_root, new_dirname)
                    
                    # 复制目录
                    if os.path.exists(target_dir):
                        print(f"Target directory already exists, skipping: {target_dir}")
                        continue
                    
                    try:
                        shutil.copytree(source_dir, target_dir)
                        print(f"Copied: {source_dir} -> {target_dir}")
                    except Exception as e:
                        print(f"Error copying {source_dir}: {e}")
                else:
                    # 这是子目录，递归处理
                    print(f"Entering subdirectory: {source_dir}")
                    copy_and_rename_directories(source_dir, target_root)
    except Exception as e:
        print(f"Error processing source directory: {e}")

if __name__ == "__main__":
    # 使用 Linux 风格路径
    source_root = "/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/咽喉癌1-142例/"
    target_root = "/home/ipmi2025/hyt/xiayanai/data/CT/"
    
    print(f"Source root: {source_root}")
    print(f"Target root: {target_root}")
    
    copy_and_rename_directories(source_root, target_root)
    print("\nOperation completed!")
