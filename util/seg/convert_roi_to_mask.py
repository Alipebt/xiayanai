#!/usr/bin/env python3
"""
将JSON标注的ROI转换为mask图像

该脚本用于从JSON标注文件中提取ROI多边形，并生成对应的mask图像。
mask图像与原始WSI图像的尺寸和分辨率对应。

使用方法:
    python convert_roi_to_mask.py --json_dir /path/to/json --wsi_dir /path/to/wsi --output_dir /path/to/output

作者: iFlow CLI
日期: 2026-04-14
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import openslide
from PIL import Image
from tqdm import tqdm

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='将JSON标注的ROI转换为mask图像',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # 输入路径参数
    parser.add_argument(
        '--json_dir',
        type=str,
        default='/home/ipmi2025/hyt/xiayanai/xiayanai_surival/surv-mm/data/roi_annotations/',
        help='存放JSON标注文件的目录路径'
    )
    
    parser.add_argument(
        '--wsi_dir',
        type=str,
        default='/home/ipmi2025/hyt/xiayanai/data/xiayanaiWSI/WSI_data/',
        help='存放原始WSI文件的目录路径'
    )
    
    # 输出路径参数
    parser.add_argument(
        '--output_dir',
        type=str,
        default='/home/ipmi2025/hyt/xiayanai/data/xiayanaiWSI/WSI_Segment/masks',
        help='输出mask图像的目录路径'
    )
    
    # 处理参数
    parser.add_argument(
        '--mask_value',
        type=int,
        default=255,
        help='mask图像中ROI区域的像素值（0-255）'
    )
    
    parser.add_argument(
        '--background_value',
        type=int,
        default=0,
        help='mask图像中背景区域的像素值（0-255）'
    )
    
    parser.add_argument(
        '--downsample',
        type=int,
        default=32,
        help='mask相对于WSI的下采样倍数（1表示与WSI同分辨率）'
    )
    
    parser.add_argument(
        '--skip_existing',
        action='store_true',
        help='跳过已处理的文件'
    )
    
    parser.add_argument(
        '--label_filter',
        type=str,
        default=None,
        help='只处理特定标签的ROI（如"肿瘤病变范围"）'
    )
    
    return parser.parse_args()


def find_json_files(json_dir: Path) -> List[Path]:
    """
    查找JSON标注文件
    
    Args:
        json_dir: JSON目录
        
    Returns:
        JSON文件列表
    """
    json_files = list(json_dir.glob("*.json"))
    if not json_files:
        LOGGER.warning(f"未找到JSON文件: {json_dir}")
    return json_files


def load_json_annotations(json_path: Path) -> Dict:
    """
    加载JSON标注文件
    
    Args:
        json_path: JSON文件路径
        
    Returns:
        标注数据字典
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def find_wsi_file(wsi_dir: Path, slide_id: str) -> Path:
    """
    根据slide_id查找对应的WSI文件
    
    Args:
        wsi_dir: WSI目录
        slide_id: 幻灯片ID
        
    Returns:
        WSI文件路径，如果找不到返回None
    """
    # 常见的WSI文件格式
    common_formats = ['mrxs', 'svs', 'ndpi', 'tiff', 'tif', 'scn', 'bif', 'vms']
    
    for fmt in common_formats:
        wsi_path = wsi_dir / f"{slide_id}.{fmt}"
        if wsi_path.exists():
            return wsi_path
    
    # 也尝试查找包含slide_id的文件
    for fmt in common_formats:
        matching_files = list(wsi_dir.glob(f"*{slide_id}*.{fmt}"))
        if matching_files:
            return matching_files[0]
    
    return None


def get_wsi_dimensions(wsi_path: Path) -> Tuple[int, int]:
    """
    获取WSI的原始尺寸
    
    Args:
        wsi_path: WSI文件路径
        
    Returns:
        (width, height)
    """
    try:
        wsi = openslide.OpenSlide(str(wsi_path))
        dimensions = wsi.dimensions
        wsi.close()
        return dimensions
    except Exception as e:
        LOGGER.error(f"无法读取WSI尺寸: {wsi_path}, 错误: {e}")
        return None


def create_mask_from_polygon(
    points: List[List[float]],
    width: int,
    height: int,
    mask_value: int = 255,
    downsample: int = 1
) -> np.ndarray:
    """
    从多边形点创建mask
    
    Args:
        points: 多边形点列表 [[x1, y1], [x2, y2], ...]
        width: 图像宽度
        height: 图像高度
        mask_value: mask值
        downsample: 下采样倍数
        
    Returns:
        mask图像（numpy数组）
    """
    # 计算下采样后的尺寸
    if downsample > 1:
        mask_width = width // downsample
        mask_height = height // downsample
        # 调整点坐标
        scaled_points = [[x / downsample, y / downsample] for x, y in points]
    else:
        mask_width = width
        mask_height = height
        scaled_points = points
    
    # 创建空白mask
    mask = np.zeros((mask_height, mask_width), dtype=np.uint8)
    
    # 转换点为numpy数组
    pts = np.array(scaled_points, dtype=np.int32)
    
    # 绘制多边形
    cv2.fillPoly(mask, [pts], mask_value)
    
    return mask


def process_json_to_mask(
    json_path: Path,
    wsi_dir: Path,
    output_dir: Path,
    mask_value: int = 255,
    background_value: int = 0,
    downsample: int = 1,
    skip_existing: bool = False,
    label_filter: str = None
) -> bool:
    """
    处理单个JSON文件，生成mask图像
    
    Args:
        json_path: JSON文件路径
        wsi_dir: WSI目录
        output_dir: 输出目录
        mask_value: mask值
        background_value: 背景值
        downsample: 下采样倍数
        skip_existing: 是否跳过已存在
        label_filter: 标签过滤器
        
    Returns:
        是否成功
    """
    # 加载JSON标注
    data = load_json_annotations(json_path)
    slide_id = data.get('slide_id', json_path.stem)
    
    # 确定输出文件名
    output_filename = f"{slide_id}_mask.png"
    
    output_path = output_dir / output_filename
    
    # 检查是否已存在
    if skip_existing and output_path.exists():
        LOGGER.info(f"跳过已存在的文件: {output_filename}")
        return True
    
    LOGGER.info(f"处理: {slide_id}")
    
    # 查找对应的WSI文件
    wsi_path = find_wsi_file(wsi_dir, slide_id)
    if not wsi_path:
        LOGGER.error(f"未找到对应的WSI文件: {slide_id}")
        return False
    
    # 获取WSI尺寸
    dimensions = get_wsi_dimensions(wsi_path)
    if not dimensions:
        return False
    
    width, height = dimensions
    LOGGER.info(f"  WSI尺寸: {width} x {height}")
    
    # 获取标注
    annotations = data.get('annotations', [])
    if not annotations:
        LOGGER.warning(f"  未找到标注")
        return False
    
    # 过滤标注
    if label_filter:
        annotations = [ann for ann in annotations if ann.get('label') == label_filter]
        if not annotations:
            LOGGER.warning(f"  未找到标签为'{label_filter}'的标注")
            return False
    
    LOGGER.info(f"  标注数量: {len(annotations)}")
    
    # 创建初始mask
    if downsample > 1:
        mask_width = width // downsample
        mask_height = height // downsample
    else:
        mask_width = width
        mask_height = height
    
    mask = np.full((mask_height, mask_width), background_value, dtype=np.uint8)
    
    # 处理每个标注
    for ann in annotations:
        ann_type = ann.get('type')
        if ann_type != 'polygon':
            LOGGER.warning(f"  跳过非多边形标注: {ann.get('id')}, 类型: {ann_type}")
            continue
        
        points = ann.get('points', [])
        if not points:
            LOGGER.warning(f"  标注无点数据: {ann.get('id')}")
            continue
        
        # 创建该标注的mask
        ann_mask = create_mask_from_polygon(
            points=points,
            width=width,
            height=height,
            mask_value=mask_value,
            downsample=downsample
        )
        
        # 合并到总mask
        mask = np.maximum(mask, ann_mask)
    
    # 保存mask
    mask_image = Image.fromarray(mask)
    mask_image.save(output_path)
    
    LOGGER.info(f"  保存: {output_filename}")
    LOGGER.info(f"  Mask尺寸: {mask_width} x {mask_height}")
    
    return True


def main():
    """主函数"""
    args = parse_args()
    
    # 设置日志级别
    logging.getLogger().setLevel(logging.INFO)
    
    # 转换路径为Path对象
    json_dir = Path(args.json_dir)
    wsi_dir = Path(args.wsi_dir)
    output_dir = Path(args.output_dir)
    
    LOGGER.info("=" * 60)
    LOGGER.info("开始将ROI标注转换为mask图像")
    LOGGER.info("=" * 60)
    LOGGER.info(f"JSON目录: {json_dir}")
    LOGGER.info(f"WSI目录: {wsi_dir}")
    LOGGER.info(f"输出目录: {output_dir}")
    LOGGER.info(f"下采样倍数: {args.downsample}")
    LOGGER.info(f"Mask值: {args.mask_value}")
    LOGGER.info(f"背景值: {args.background_value}")
    if args.label_filter:
        LOGGER.info(f"标签过滤: {args.label_filter}")
    else:
        LOGGER.info(f"标签过滤: 无（处理所有标注）")
    LOGGER.info(f"跳过已存在: {args.skip_existing}")
    LOGGER.info("=" * 60)
    
    # 检查输入目录
    if not json_dir.exists():
        LOGGER.error(f"JSON目录不存在: {json_dir}")
        sys.exit(1)
    
    if not wsi_dir.exists():
        LOGGER.error(f"WSI目录不存在: {wsi_dir}")
        sys.exit(1)
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 查找JSON文件
    json_files = find_json_files(json_dir)
    
    if not json_files:
        LOGGER.error(f"未找到JSON文件: {json_dir}")
        sys.exit(1)
    
    LOGGER.info(f"找到 {len(json_files)} 个JSON文件")
    
    # 处理每个JSON文件
    success_count = 0
    fail_count = 0
    skipped_count = 0
    
    for json_file in tqdm(json_files, desc="转换mask"):
        success = process_json_to_mask(
            json_path=json_file,
            wsi_dir=wsi_dir,
            output_dir=output_dir,
            mask_value=args.mask_value,
            background_value=args.background_value,
            downsample=args.downsample,
            skip_existing=args.skip_existing,
            label_filter=args.label_filter
        )
        
        if success:
            success_count += 1
        else:
            fail_count += 1
    
    # 输出统计信息
    LOGGER.info("=" * 60)
    LOGGER.info("处理完成!")
    LOGGER.info(f"成功处理: {success_count} 个文件")
    LOGGER.info(f"失败处理: {fail_count} 个文件")
    LOGGER.info(f"输出目录: {output_dir}")
    LOGGER.info("=" * 60)


if __name__ == "__main__":
    main()