#!/usr/bin/env python
"""
查看TensorBoard事件文件内容的工具脚本

用法:
    python view_tfevents.py <path_to_events_file>
    
示例:
    python view_tfevents.py /path/to/events.out.tfevents.xxxx
    python view_tfevents.py /path/to/events.out.tfevents.xxxx --output metrics.csv
    python view_tfevents.py /path/to/events.out.tfevents.xxxx --plot
"""

import argparse
import csv
from pathlib import Path
from typing import Dict, List

try:
    from tensorboard.backend.event_processing import event_accumulator
except ImportError:
    print("错误: 需要安装 tensorboard")
    print("请运行: pip install tensorboard")
    exit(1)

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def read_tfevents(events_path: str, output_dir: str = None, show_plot: bool = True):
    """读取TensorBoard事件文件并提取指标数据"""
    
    events_path = Path(events_path)
    if not events_path.exists():
        print(f"错误: 文件不存在: {events_path}")
        return
    
    print(f"正在读取事件文件: {events_path}")
    
    # 创建事件累加器（需要传入字符串路径）
    ea = event_accumulator.EventAccumulator(
        str(events_path),
        size_guidance={
            event_accumulator.TENSORS: 0,  # 0表示加载全部
            event_accumulator.SCALARS: 0,
        }
    )
    ea.Reload()
    
    # 获取所有可用的tags（指标名称）
    tags = ea.Tags()
    scalar_tags = tags.get('scalars', [])
    
    if not scalar_tags:
        print("警告: 事件文件中没有找到标量数据")
        return
    
    print(f"\n找到 {len(scalar_tags)} 个指标:")
    for tag in sorted(scalar_tags):
        print(f"  - {tag}")
    
    # 提取所有标量数据
    all_data: Dict[str, List] = {}
    max_steps = 0
    
    for tag in sorted(scalar_tags):
        events = ea.Scalars(tag)
        all_data[tag] = {
            'step': [e.step for e in events],
            'wall_time': [e.wall_time for e in events],
            'value': [e.value for e in events]
        }
        if events:
            max_steps = max(max_steps, len(events))
    
    # 打印摘要信息
    print(f"\n共 {max_steps} 个记录点")
    print("\n最新数据:")
    for tag in sorted(scalar_tags):
        if all_data[tag]['value']:
            latest_value = all_data[tag]['value'][-1]
            latest_step = all_data[tag]['step'][-1]
            print(f"  {tag}: {latest_value:.6f} (step {latest_step})")
    
    # 默认输出目录：在事件文件同级创建 tfevents_export 文件夹
    if output_dir is None:
        output_dir = events_path.parent / "tfevents_export"
    else:
        output_dir = Path(output_dir)
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n输出目录: {output_dir}")
    
    # 默认导出CSV
    csv_name = events_path.stem.replace('events.out.tfevents.', 'metrics_') + '.csv'
    output_csv = output_dir / csv_name
    print(f"正在导出CSV: {output_csv}")
    
    with output_csv.open('w', newline='') as f:
        writer = csv.writer(f)
        
        # 写入表头
        header = ['step', 'wall_time'] + list(scalar_tags)
        writer.writerow(header)
        
        # 写入数据
        for i in range(max_steps):
            row = []
            # step和wall_time从第一个tag获取（所有tag的step/wall_time相同）
            first_tag = scalar_tags[0]
            if i < len(all_data[first_tag]['step']):
                row.append(all_data[first_tag]['step'][i])
            else:
                row.append('')
            
            if i < len(all_data[first_tag]['wall_time']):
                row.append(all_data[first_tag]['wall_time'][i])
            else:
                row.append('')
            
            # 各个指标的值
            for tag in scalar_tags:
                if i < len(all_data[tag]['value']):
                    row.append(all_data[tag]['value'][i])
                else:
                    row.append('')
            
            writer.writerow(row)
    
    print(f"✓ CSV文件已保存: {output_csv}")
    
    # 默认绘制图表
    if show_plot:
        if not HAS_MATPLOTLIB:
            print("\n警告: matplotlib未安装，无法绘图")
            print("请运行: pip install matplotlib")
        else:
            print("\n正在生成图表...")
            plot_metrics(all_data, scalar_tags, output_dir)
    
    print(f"\n✓ 所有文件已导出到: {output_dir}")
    return all_data


def plot_metrics(all_data: Dict, scalar_tags: List[str], output_dir: Path):
    """绘制指标曲线图"""
    
    # 分离训练和验证指标
    train_tags = [t for t in scalar_tags if 'train' in t.lower()]
    val_tags = [t for t in scalar_tags if 'val' in t.lower() or 'test' in t.lower()]
    other_tags = [t for t in scalar_tags if t not in train_tags and t not in val_tags]
    
    # 为每个指标创建图表
    for tag in scalar_tags:
        if not all_data[tag]['value']:
            continue
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        steps = all_data[tag]['step']
        values = all_data[tag]['value']
        
        ax.plot(steps, values, marker='o', linewidth=2, markersize=4)
        ax.set_xlabel('Step', fontsize=12)
        ax.set_ylabel(tag, fontsize=12)
        ax.set_title(f'{tag}', fontsize=14)
        ax.grid(True, linestyle='--', alpha=0.7)
        
        # 保存图表
        safe_name = tag.replace('/', '_').replace('\\', '_')
        output_path = output_dir / f"{safe_name}.png"
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        
        print(f"  ✓ 图表已保存: {output_path}")
    
    # 如果有训练和验证指标，创建对比图
    if train_tags and val_tags:
        # 按指标类型分组（如loss, cindex等）
        metric_types = set()
        for tag in train_tags + val_tags:
            # 提取指标类型（去掉train/val前缀）
            parts = tag.split('/')
            if parts:
                metric_name = parts[-1]
                metric_types.add(metric_name)
        
        for metric_name in sorted(metric_types):
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # 找到对应的训练和验证tag
            train_tag = next((t for t in train_tags if metric_name in t), None)
            val_tag = next((t for t in val_tags if metric_name in t), None)
            
            if train_tag and all_data[train_tag]['value']:
                ax.plot(
                    all_data[train_tag]['step'],
                    all_data[train_tag]['value'],
                    marker='o',
                    linewidth=2,
                    label=f'Train: {metric_name}'
                )
            
            if val_tag and all_data[val_tag]['value']:
                ax.plot(
                    all_data[val_tag]['step'],
                    all_data[val_tag]['value'],
                    marker='s',
                    linewidth=2,
                    label=f'Val: {metric_name}'
                )
            
            ax.set_xlabel('Step', fontsize=12)
            ax.set_ylabel(metric_name, fontsize=12)
            ax.set_title(f'{metric_name} Comparison', fontsize=14)
            ax.legend(fontsize=11)
            ax.grid(True, linestyle='--', alpha=0.7)
            
            output_path = output_dir / f"comparison_{metric_name}.png"
            fig.tight_layout()
            fig.savefig(output_path, dpi=150)
            plt.close(fig)
            
            print(f"  ✓ 对比图已保存: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='查看TensorBoard事件文件内容')
    parser.add_argument('events_file', help='TensorBoard事件文件路径')
    parser.add_argument('--output-dir', '-o', help='输出目录路径（默认：事件文件同级的tfevents_export文件夹）')
    parser.add_argument('--no-plot', action='store_true', help='不生成图表（默认会生成）')
    
    args = parser.parse_args()
    
    read_tfevents(args.events_file, args.output_dir, not args.no_plot)


if __name__ == '__main__':
    main()
