#!/usr/bin/env python3
"""
从WSI图像中提取缩略图

该脚本用于从WSI文件中提取不同级别的缩略图，
适用于快速浏览、可视化等场景。

使用方法:
    python extract_wsi_thumbnails.py --wsi_dir /path/to/wsi --output_dir /path/to/output

作者: iFlow CLI
日期: 2026-04-14
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List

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
        description='从WSI图像中提取缩略图',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # 输入路径参数
    parser.add_argument(
        '--wsi_dir',
        type=str,
        default='/home/ipmi2025/hyt/xiayanai/data/xiayanaiWSI/WSI_data/',
        help='存放原始WSI文件（如.mrxs, .svs, .ndpi）的目录路径'
    )
    
    # 输出路径参数
    parser.add_argument(
        '--output_dir',
        type=str,
        default='/home/ipmi2025/hyt/xiayanai/data/xiayanaiWSI/WSI_Segment/images/',
        help='输出缩略图的目录路径'
    )
    
    # 处理参数
    parser.add_argument(
        '--downsample',
        type=int,
        default=32,
        help='下采样倍数（64表示缩略图是原图的1/64）'
    )
    
    parser.add_argument(
        '--max_size',
        type=int,
        default=None,
        help='缩略图最大边长（像素），与downsample二选一'
    )
    
    parser.add_argument(
        '--wsi_format',
        type=str,
        default=None,
        help='WSI文件格式扩展名（如mrxs, svs, ndpi）。如果不指定，自动检测'
    )
    
    parser.add_argument(
        '--jpeg_quality',
        type=int,
        default=85,
        help='JPEG保存质量（1-100）'
    )
    
    parser.add_argument(
        '--skip_existing',
        action='store_true',
        help='跳过已处理的文件'
    )
    
    return parser.parse_args()


def find_wsi_files(wsi_dir: Path, wsi_format: str = None) -> List[Path]:
    """
    查找WSI文件
    
    Args:
        wsi_dir: WSI目录
        wsi_format: 指定的文件格式
        
    Returns:
        WSI文件列表
    """
    if wsi_format:
        # 使用指定格式
        wsi_files = list(wsi_dir.glob(f"*.{wsi_format}"))
        if not wsi_files:
            LOGGER.warning(f"未找到指定格式的WSI文件: *.{wsi_format}")
        return wsi_files
    else:
        # 自动检测格式
        common_formats = ['mrxs', 'svs', 'ndpi', 'tiff', 'tif', 'scn', 'bif', 'vms']
        wsi_files = []
        for fmt in common_formats:
            wsi_files.extend(wsi_dir.glob(f"*.{fmt}"))
        
        if not wsi_files:
            LOGGER.error(f"未找到WSI文件，尝试的格式: {common_formats}")
        
        return wsi_files


def extract_thumbnail(
    wsi_path: Path,
    output_dir: Path,
    downsample: int = 32,
    max_size: int = None,
    jpeg_quality: int = 85,
    skip_existing: bool = False
) -> bool:
    """
    从单个WSI文件中提取缩略图
    
    Args:
        wsi_path: WSI文件路径
        output_dir: 输出目录
        downsample: 下采样倍数
        max_size: 最大边长（像素）
        jpeg_quality: JPEG保存质量
        skip_existing: 是否跳过已存在的文件
        
    Returns:
        是否成功
    """
    slide_id = wsi_path.stem
    
    # 确定输出文件名
    if max_size:
        output_filename = f"{slide_id}_thumb.jpg"
    else:
        output_filename = f"{slide_id}_thumb.jpg"
    
    output_path = output_dir / output_filename
    
    # 检查是否已存在
    if skip_existing and output_path.exists():
        LOGGER.info(f"跳过已存在的文件: {output_filename}")
        return True
    
    LOGGER.info(f"处理: {slide_id}")
    
    try:
        # 打开WSI文件
        wsi = openslide.OpenSlide(str(wsi_path))
        
        # 获取缩略图
        if max_size:
            # 基于最大边长获取缩略图
            thumbnail = wsi.get_thumbnail((max_size, max_size))
            LOGGER.info(f"  缩略图尺寸: {thumbnail.size}")
        else:
            # 基于下采样倍数获取缩略图
            thumbnail = wsi.get_thumbnail(
                (wsi.dimensions[0] // downsample, wsi.dimensions[1] // downsample)
            )
            LOGGER.info(f"  原图尺寸: {wsi.dimensions}")
            LOGGER.info(f"  缩略图尺寸: {thumbnail.size}")
        
        # 转换为RGB格式（如果是RGBA）
        if thumbnail.mode == 'RGBA':
            # 创建白色背景
            background = Image.new('RGB', thumbnail.size, (255, 255, 255))
            background.paste(thumbnail, mask=thumbnail.split()[-1])
            thumbnail = background
        elif thumbnail.mode != 'RGB':
            thumbnail = thumbnail.convert('RGB')
        
        # 保存缩略图
        thumbnail.save(output_path, 'JPEG', quality=jpeg_quality)
        LOGGER.info(f"  保存: {output_filename}")
        
        # 关闭WSI文件
        wsi.close()
        
        return True
        
    except Exception as e:
        LOGGER.error(f"处理失败: {slide_id}, 错误: {e}")
        return False


def main():
    """主函数"""
    args = parse_args()
    
    # 设置日志级别
    logging.getLogger().setLevel(logging.INFO)
    
    # 转换路径为Path对象
    wsi_dir = Path(args.wsi_dir)
    output_dir = Path(args.output_dir)
    
    LOGGER.info("=" * 60)
    LOGGER.info("开始提取WSI缩略图")
    LOGGER.info("=" * 60)
    LOGGER.info(f"WSI目录: {wsi_dir}")
    LOGGER.info(f"输出目录: {output_dir}")
    
    if args.max_size:
        LOGGER.info(f"缩略图最大边长: {args.max_size} 像素")
    else:
        LOGGER.info(f"下采样倍数: {args.downsample}")
    
    LOGGER.info(f"WSI格式: {args.wsi_format or '自动检测'}")
    LOGGER.info(f"JPEG质量: {args.jpeg_quality}")
    LOGGER.info(f"跳过已存在: {args.skip_existing}")
    LOGGER.info("=" * 60)
    
    # 检查输入目录
    if not wsi_dir.exists():
        LOGGER.error(f"WSI目录不存在: {wsi_dir}")
        sys.exit(1)
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 查找WSI文件
    wsi_files = find_wsi_files(wsi_dir, args.wsi_format)
    
    if not wsi_files:
        LOGGER.error(f"未找到WSI文件: {wsi_dir}")
        sys.exit(1)
    
    LOGGER.info(f"找到 {len(wsi_files)} 个WSI文件")
    
    # 处理每个WSI文件
    success_count = 0
    fail_count = 0
    skipped_count = 0
    
    for wsi_file in tqdm(wsi_files, desc="提取缩略图"):
        success = extract_thumbnail(
            wsi_path=wsi_file,
            output_dir=output_dir,
            downsample=args.downsample,
            max_size=args.max_size,
            jpeg_quality=args.jpeg_quality,
            skip_existing=args.skip_existing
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