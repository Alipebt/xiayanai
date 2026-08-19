#!/usr/bin/env python3
"""
可视化mask和对应JPG图片的对应关系

该脚本将mask图像半透明覆盖在对应的JPG缩略图上，
用于直观查看ROI标注在原始图像中的位置。

使用方法:
    python visualize_mask_overlay.py --image_dir /path/to/images --mask_dir /path/to/masks --output_dir /path/to/output

作者: iFlow CLI
日期: 2026-04-14
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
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
        description='可视化mask和对应JPG图片的对应关系',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # 输入路径参数
    parser.add_argument(
        '--image_dir',
        type=str,
        default='/home/ipmi2025/hyt/xiayanai/data/xiayanaiWSI/WSI_Segment/images/',
        help='存放JPG缩略图的目录路径'
    )
    
    parser.add_argument(
        '--mask_dir',
        type=str,
        default='/home/ipmi2025/hyt/xiayanai/data/xiayanaiWSI/WSI_Segment/masks',
        help='存放mask图像的目录路径'
    )
    
    # 输出路径参数
    parser.add_argument(
        '--output_dir',
        type=str,
        default='/home/ipmi2025/hyt/xiayanai/data/xiayanaiWSI/WSI_Segment/overlays',
        help='输出叠加图像的目录路径'
    )
    
    # 处理参数
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.5,
        help='mask的透明度（0.0-1.0，0.0完全透明，1.0完全不透明）'
    )
    
    parser.add_argument(
        '--mask_color',
        type=str,
        default='red',
        choices=['red', 'green', 'blue', 'yellow', 'cyan', 'magenta'],
        help='mask叠加颜色'
    )
    
    parser.add_argument(
        '--create_comparison',
        action='store_true',
        help='创建对比图（原图 | mask | 叠加图）'
    )
    
    parser.add_argument(
        '--skip_existing',
        action='store_true',
        help='跳过已处理的文件'
    )
    
    parser.add_argument(
        '--show',
        action='store_true',
        help='显示结果（不保存）'
    )
    
    return parser.parse_args()


def get_color_mapping(color_name: str) -> Tuple[int, int, int]:
    """
    获取颜色映射
    
    Args:
        color_name: 颜色名称
        
    Returns:
        RGB颜色值
    """
    color_map = {
        'red': (255, 0, 0),
        'green': (0, 255, 0),
        'blue': (0, 0, 255),
        'yellow': (255, 255, 0),
        'cyan': (0, 255, 255),
        'magenta': (255, 0, 255)
    }
    return color_map.get(color_name, (255, 0, 0))


def find_matching_pairs(image_dir: Path, mask_dir: Path) -> List[Tuple[Path, Path, str]]:
    """
    查找匹配的图像和mask对
    
    Args:
        image_dir: 图像目录
        mask_dir: mask目录
        
    Returns:
        [(image_path, mask_path, slide_id)] 列表
    """
    image_files = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.jpeg"))
    mask_files = list(mask_dir.glob("*.png"))
    
    # 建立mask文件的索引
    mask_dict = {}
    for mask_file in mask_files:
        # 提取slide_id
        # 格式可能是: slide_0_mask_ds64.png 或 slide_0_mask.png
        stem = mask_file.stem
        # 移除 _mask_ds{N} 或 _mask 后缀
        if '_mask_ds' in stem:
            slide_id = stem.split('_mask_ds')[0]
        elif '_mask' in stem:
            slide_id = stem.split('_mask')[0]
        else:
            slide_id = stem
        mask_dict[slide_id] = mask_file
    
    # 查找匹配对
    pairs = []
    for image_file in image_files:
        # 提取slide_id
        # 格式可能是: slide_0_thumb_ds64.jpg 或 slide_0_thumb_max{N}.jpg
        stem = image_file.stem
        if '_thumb_ds' in stem:
            slide_id = stem.split('_thumb_ds')[0]
        elif '_thumb_max' in stem:
            slide_id = stem.split('_thumb_max')[0]
        else:
            slide_id = stem
        
        if slide_id in mask_dict:
            pairs.append((image_file, mask_dict[slide_id], slide_id))
        else:
            LOGGER.warning(f"未找到对应的mask: {image_file.name}")
    
    return pairs


def create_overlay(
    image_path: Path,
    mask_path: Path,
    alpha: float = 0.5,
    mask_color: str = 'red'
) -> np.ndarray:
    """
    创建mask叠加图像
    
    Args:
        image_path: 原始图像路径
        mask_path: mask图像路径
        alpha: 透明度
        mask_color: mask颜色
        
    Returns:
        叠加后的图像
    """
    # 读取图像
    image = Image.open(image_path).convert('RGB')
    mask = Image.open(mask_path).convert('L')
    
    # 确保尺寸一致
    if image.size != mask.size:
        LOGGER.warning(f"尺寸不匹配: 图像 {image.size}, mask {mask.size}")
        # 调整mask尺寸以匹配图像
        mask = mask.resize(image.size, Image.NEAREST)
    
    # 转换为numpy数组
    image_np = np.array(image)
    mask_np = np.array(mask)
    
    # 创建彩色mask
    color_rgb = get_color_mapping(mask_color)
    color_mask = np.zeros_like(image_np)
    color_mask[mask_np > 0] = color_rgb
    
    # 叠加
    overlay = image_np.copy()
    overlay[mask_np > 0] = (
        overlay[mask_np > 0] * (1 - alpha) + color_mask[mask_np > 0] * alpha
    ).astype(np.uint8)
    
    return overlay


def create_comparison_image(
    image_path: Path,
    mask_path: Path,
    alpha: float = 0.5,
    mask_color: str = 'red'
) -> np.ndarray:
    """
    创建对比图（原图 | mask | 叠加图）
    
    Args:
        image_path: 原始图像路径
        mask_path: mask图像路径
        alpha: 透明度
        mask_color: mask颜色
        
    Returns:
        对比图像
    """
    # 读取图像
    image = Image.open(image_path).convert('RGB')
    mask = Image.open(mask_path).convert('L')
    
    # 确保尺寸一致
    if image.size != mask.size:
        mask = mask.resize(image.size, Image.NEAREST)
    
    # 创建叠加图
    overlay = create_overlay(image_path, mask_path, alpha, mask_color)
    
    # 将mask转换为彩色用于显示
    mask_np = np.array(mask)
    color_rgb = get_color_mapping(mask_color)
    color_mask = np.zeros((mask_np.shape[0], mask_np.shape[1], 3), dtype=np.uint8)
    color_mask[mask_np > 0] = color_rgb
    
    # 水平拼接三张图
    comparison = np.hstack([
        np.array(image),
        color_mask,
        overlay
    ])
    
    return comparison


def process_pair(
    image_path: Path,
    mask_path: Path,
    slide_id: str,
    output_dir: Path,
    alpha: float = 0.5,
    mask_color: str = 'red',
    create_comparison: bool = False,
    skip_existing: bool = False,
    show: bool = False
) -> bool:
    """
    处理单个图像对
    
    Args:
        image_path: 图像路径
        mask_path: mask路径
        slide_id: 幻灯片ID
        output_dir: 输出目录
        alpha: 透明度
        mask_color: mask颜色
        create_comparison: 是否创建对比图
        skip_existing: 是否跳过已存在
        show: 是否显示
        
    Returns:
        是否成功
    """
    # 确定输出文件名
    if create_comparison:
        output_filename = f"{slide_id}_comparison.png"
    else:
        output_filename = f"{slide_id}_overlay.png"
    
    output_path = output_dir / output_filename
    
    # 检查是否已存在
    if skip_existing and output_path.exists():
        LOGGER.info(f"跳过已存在的文件: {output_filename}")
        return True
    
    LOGGER.info(f"处理: {slide_id}")
    
    try:
        # 创建图像
        if create_comparison:
            result = create_comparison_image(image_path, mask_path, alpha, mask_color)
        else:
            result = create_overlay(image_path, mask_path, alpha, mask_color)
        
        if show:
            # 显示结果
            cv2.imshow(f"{slide_id}", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            # 保存结果
            result_image = Image.fromarray(result)
            result_image.save(output_path)
            LOGGER.info(f"  保存: {output_filename}")
        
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
    image_dir = Path(args.image_dir)
    mask_dir = Path(args.mask_dir)
    output_dir = Path(args.output_dir)
    
    LOGGER.info("=" * 60)
    LOGGER.info("开始可视化mask叠加")
    LOGGER.info("=" * 60)
    LOGGER.info(f"图像目录: {image_dir}")
    LOGGER.info(f"Mask目录: {mask_dir}")
    LOGGER.info(f"输出目录: {output_dir}")
    LOGGER.info(f"透明度: {args.alpha}")
    LOGGER.info(f"Mask颜色: {args.mask_color}")
    LOGGER.info(f"创建对比图: {args.create_comparison}")
    LOGGER.info(f"跳过已存在: {args.skip_existing}")
    LOGGER.info(f"显示结果: {args.show}")
    LOGGER.info("=" * 60)
    
    # 检查输入目录
    if not image_dir.exists():
        LOGGER.error(f"图像目录不存在: {image_dir}")
        sys.exit(1)
    
    if not mask_dir.exists():
        LOGGER.error(f"Mask目录不存在: {mask_dir}")
        sys.exit(1)
    
    # 创建输出目录
    if not args.show:
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # 查找匹配对
    pairs = find_matching_pairs(image_dir, mask_dir)
    
    if not pairs:
        LOGGER.error(f"未找到匹配的图像和mask对")
        sys.exit(1)
    
    LOGGER.info(f"找到 {len(pairs)} 对匹配的图像和mask")
    
    # 处理每对图像
    success_count = 0
    fail_count = 0
    
    for image_path, mask_path, slide_id in tqdm(pairs, desc="处理叠加"):
        success = process_pair(
            image_path=image_path,
            mask_path=mask_path,
            slide_id=slide_id,
            output_dir=output_dir,
            alpha=args.alpha,
            mask_color=args.mask_color,
            create_comparison=args.create_comparison,
            skip_existing=args.skip_existing,
            show=args.show
        )
        
        if success:
            success_count += 1
        else:
            fail_count += 1
    
    # 输出统计信息
    if not args.show:
        LOGGER.info("=" * 60)
        LOGGER.info("处理完成!")
        LOGGER.info(f"成功处理: {success_count} 对")
        LOGGER.info(f"失败处理: {fail_count} 对")
        LOGGER.info(f"输出目录: {output_dir}")
        LOGGER.info("=" * 60)


if __name__ == "__main__":
    main()