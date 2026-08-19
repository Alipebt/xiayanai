#!/usr/bin/env python3
"""
将所有 surv_mm 目录下的 Python 代码文件和配置文件合并到一个 txt 文件中。
每个文件内容前会标注相对路径。
"""

from pathlib import Path
import sys


def export_all_code(output_path: str = "surv_mm_all_code.txt"):
    """导出所有代码和配置文件到单个文件"""
    # 获取项目根目录（脚本所在目录的父目录）
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    surv_mm_dir = project_root / "surv_mm"
    configs_dir = project_root / "configs"
    
    # 配置文件扩展名
    config_extensions = {".yaml", ".yml", ".json", ".toml", ".ini", ".cfg", ".conf"}
    
    # 收集所有 .py 文件
    py_files = sorted(surv_mm_dir.rglob("*.py")) if surv_mm_dir.exists() else []
    
    # 收集所有配置文件（从 configs 目录和 surv_mm 目录）
    config_files = []
    if configs_dir.exists():
        for ext in config_extensions:
            config_files.extend(sorted(configs_dir.rglob(f"*{ext}")))
    if surv_mm_dir.exists():
        for ext in config_extensions:
            config_files.extend(sorted(surv_mm_dir.rglob(f"*{ext}")))
    config_files = sorted(set(config_files))  # 去重并排序
    
    if not py_files and not config_files:
        print(f"错误: 在 {surv_mm_dir} 和 {configs_dir} 中未找到任何 .py 文件或配置文件")
        sys.exit(1)
    
    # 输出文件路径
    output_file = project_root / output_path
    
    print(f"找到 {len(py_files)} 个 Python 文件")
    print(f"找到 {len(config_files)} 个配置文件")
    print(f"输出文件: {output_file}")
    
    # 写入所有文件内容
    with open(output_file, "w", encoding="utf-8") as fout:
        # 先写入 Python 文件
        for py_file in py_files:
            # 计算相对路径（相对于 project_root）
            rel_path = py_file.relative_to(project_root)
            rel_path_str = str(rel_path).replace("\\", "/")  # 统一使用 / 作为路径分隔符
            
            print(f"处理: {rel_path_str}")
            
            try:
                # 读取文件内容
                content = py_file.read_text(encoding="utf-8")
                
                # 写入路径标识和内容
                fout.write("=" * 80 + "\n")
                fout.write(f"文件路径: {rel_path_str}\n")
                fout.write("=" * 80 + "\n")
                fout.write(content)
                fout.write("\n\n")
                
            except Exception as e:
                print(f"警告: 读取文件 {rel_path_str} 失败: {e}")
                fout.write("=" * 80 + "\n")
                fout.write(f"文件路径: {rel_path_str}\n")
                fout.write("=" * 80 + "\n")
                fout.write(f"[错误: 无法读取文件 - {e}]\n\n")
        
        # 再写入配置文件
        for config_file in config_files:
            # 计算相对路径（相对于 project_root）
            rel_path = config_file.relative_to(project_root)
            rel_path_str = str(rel_path).replace("\\", "/")  # 统一使用 / 作为路径分隔符
            
            print(f"处理: {rel_path_str}")
            
            try:
                # 读取文件内容
                content = config_file.read_text(encoding="utf-8")
                
                # 写入路径标识和内容
                fout.write("=" * 80 + "\n")
                fout.write(f"文件路径: {rel_path_str}\n")
                fout.write("=" * 80 + "\n")
                fout.write(content)
                fout.write("\n\n")
                
            except Exception as e:
                print(f"警告: 读取文件 {rel_path_str} 失败: {e}")
                fout.write("=" * 80 + "\n")
                fout.write(f"文件路径: {rel_path_str}\n")
                fout.write("=" * 80 + "\n")
                fout.write(f"[错误: 无法读取文件 - {e}]\n\n")
    
    print(f"\n完成! 所有代码和配置文件已导出到: {output_file}")
    print(f"文件大小: {output_file.stat().st_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    # 如果提供了命令行参数，使用它作为输出文件名
    output_path = sys.argv[1] if len(sys.argv) > 1 else "surv_mm_all_code.txt"
    export_all_code(output_path)

