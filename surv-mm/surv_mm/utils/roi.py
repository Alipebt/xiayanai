"""
多边形ROI处理工具模块
支持复杂多边形ROI的加载、处理和图像提取
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

LOGGER = logging.getLogger(__name__)


class PolygonROI:
    """多边形ROI类"""
    
    def __init__(
        self,
        points: List[Tuple[float, float]],
        roi_id: str,
        label: str = "unknown",
        properties: Optional[Dict] = None
    ):
        """
        Args:
            points: 多边形顶点坐标列表 [(x1, y1), (x2, y2), ...]
            roi_id: ROI标识符
            label: ROI标签
            properties: 其他属性
        """
        self.points = points
        self.roi_id = roi_id
        self.label = label
        self.properties = properties or {}
        
        # 计算边界框
        if points:
            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]
            self.bbox = (
                min(x_coords), min(y_coords),
                max(x_coords), max(y_coords)
            )
        else:
            self.bbox = (0, 0, 0, 0)
    
    def contains_point(self, point: Tuple[float, float]) -> bool:
        """检查点是否在多边形内"""
        if not self.points or len(self.points) < 3:
            return False
        
        try:
            # 确保坐标是numpy数组且格式正确
            points_array = np.array(self.points, dtype=np.float32)
            point_array = np.array(point, dtype=np.float32)
            return cv2.pointPolygonTest(points_array, point_array, False) >= 0
        except Exception as e:
            # 如果OpenCV失败，使用射线法手动判断
            return self._point_in_polygon_manual(point)
    
    def get_area(self) -> float:
        """计算多边形面积"""
        if len(self.points) < 3:
            return 0.0
        
        try:
            # 确保坐标是numpy数组且格式正确
            points_array = np.array(self.points, dtype=np.float32)
            return cv2.contourArea(points_array)
        except Exception as e:
            # 如果OpenCV失败，使用鞋带公式手动计算
            try:
                area = 0.0
                n = len(self.points)
                for i in range(n):
                    j = (i + 1) % n
                    area += self.points[i][0] * self.points[j][1]
                    area -= self.points[j][0] * self.points[i][1]
                return abs(area) / 2.0
            except Exception:
                return 0.0
    
    def get_center(self) -> Tuple[float, float]:
        """获取多边形中心点"""
        if not self.points:
            return (0.0, 0.0)
        x_coords = [p[0] for p in self.points]
        y_coords = [p[1] for p in self.points]
        return (sum(x_coords) / len(x_coords), sum(y_coords) / len(y_coords))
    
    def _point_in_polygon_manual(self, point: Tuple[float, float]) -> bool:
        """手动实现射线法判断点是否在多边形内"""
        x, y = point
        n = len(self.points)
        inside = False
        
        p1x, p1y = self.points[0]
        for i in range(1, n + 1):
            p2x, p2y = self.points[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        
        return inside


def load_polygon_rois(
    roi_file: Path,
    roi_format: str = "json"
) -> List[PolygonROI]:
    """
    从文件加载多边形ROI标注
    
    Args:
        roi_file: ROI标注文件路径
        roi_format: 文件格式 (json, csv, geojson)
        
    Returns:
        多边形ROI列表
    """
    if not roi_file.exists():
        return []
    
    rois = []
    
    if roi_format == "json":
        rois = _load_from_json(roi_file)
    elif roi_format == "csv":
        rois = _load_from_csv(roi_file)
    elif roi_format == "geojson":
        rois = _load_from_geojson(roi_file)
    else:
        LOGGER.warning(f"不支持的ROI格式: {roi_format}")
    
    return rois


def _load_from_json(roi_file: Path) -> List[PolygonROI]:
    """从JSON文件加载ROI"""
    with open(roi_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    rois = []
    
    # 支持多种JSON格式
    if isinstance(data, list):
        # 格式1: [{points: [[x1,y1], [x2,y2], ...], label: "...", id: "..."}, ...]
        for i, item in enumerate(data):
            points = item.get("points", item.get("coordinates", []))
            if points:
                roi = PolygonROI(
                    points=points,
                    roi_id=item.get("id", f"roi_{i}"),
                    label=item.get("label", "unknown"),
                    properties=item.get("properties", {})
                )
                rois.append(roi)
    
    elif isinstance(data, dict):
        # 格式2: {"annotations": [{...}, ...], "image": {...}}
        annotations = data.get("annotations", data.get("rois", []))
        for i, item in enumerate(annotations):
            points = item.get("points", item.get("coordinates", []))
            if points:
                roi = PolygonROI(
                    points=points,
                    roi_id=item.get("id", f"roi_{i}"),
                    label=item.get("label", "unknown"),
                    properties=item.get("properties", {})
                )
                rois.append(roi)
    
    return rois


def _load_from_csv(roi_file: Path) -> List[PolygonROI]:
    """从CSV文件加载ROI"""
    df = pd.read_csv(roi_file)
    rois = []
    
    for i, row in df.iterrows():
        # 支持多种CSV格式
        points_str = row.get("points", row.get("coordinates", ""))
        if points_str:
            try:
                # 解析坐标字符串: "x1,y1;x2,y2;x3,y3"
                points = []
                for point_str in points_str.split(";"):
                    x, y = map(float, point_str.split(","))
                    points.append((x, y))
                
                roi = PolygonROI(
                    points=points,
                    roi_id=row.get("roi_id", f"roi_{i}"),
                    label=row.get("label", "unknown"),
                    properties=row.to_dict()
                )
                rois.append(roi)
            except Exception as e:
                LOGGER.warning(f"解析CSV ROI失败: {e}")
    
    return rois


def _load_from_geojson(roi_file: Path) -> List[PolygonROI]:
    """从GeoJSON文件加载ROI"""
    with open(roi_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    rois = []
    
    features = data.get("features", [])
    for i, feature in enumerate(features):
        geometry = feature.get("geometry", {})
        properties = feature.get("properties", {})
        
        if geometry.get("type") == "Polygon":
            coordinates = geometry.get("coordinates", [])
            if coordinates and len(coordinates) > 0:
                # GeoJSON坐标格式: [[[x1, y1], [x2, y2], ...]]
                points = [(coord[0], coord[1]) for coord in coordinates[0]]
                
                roi = PolygonROI(
                    points=points,
                    roi_id=properties.get("id", f"roi_{i}"),
                    label=properties.get("label", "unknown"),
                    properties=properties
                )
                rois.append(roi)
    
    return rois


def extract_roi_from_image(
    image: Union[np.ndarray, Image.Image],
    roi: PolygonROI,
    padding: int = 10,
    target_size: Optional[Tuple[int, int]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    从图像中提取多边形ROI区域
    
    Args:
        image: 输入图像 (numpy数组或PIL图像)
        roi: 多边形ROI对象
        padding: 边界填充像素数
        target_size: 目标尺寸 (width, height)，None表示不调整
        
    Returns:
        (roi_image, mask): ROI图像和对应的掩码
    """
    # 转换为numpy数组
    if isinstance(image, Image.Image):
        image_array = np.array(image)
    else:
        image_array = image.copy()
    
    if len(image_array.shape) == 3:
        height, width = image_array.shape[:2]
    else:
        height, width = image_array.shape
    
    # 获取ROI边界框（考虑填充）
    x1, y1, x2, y2 = roi.bbox
    x1 = max(0, int(x1) - padding)
    y1 = max(0, int(y1) - padding)
    x2 = min(width, int(x2) + padding)
    y2 = min(height, int(y2) + padding)
    
    # 提取边界框区域
    bbox_region = image_array[y1:y2, x1:x2]
    
    # 创建掩码
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    
    # 调整多边形坐标到边界框坐标系
    adjusted_points = [(p[0] - x1, p[1] - y1) for p in roi.points]
    
    # 填充多边形掩码
    if len(adjusted_points) >= 3:
        cv2.fillPoly(mask, [np.array(adjusted_points)], 255)
    
    # 应用掩码
    if len(bbox_region.shape) == 3:
        roi_image = bbox_region * mask[:, :, np.newaxis]
    else:
        roi_image = bbox_region * mask
    
    # 调整尺寸
    if target_size is not None:
        roi_image = cv2.resize(roi_image, target_size)
        mask = cv2.resize(mask, target_size)
    
    return roi_image, mask


def create_roi_mask(
    image_size: Tuple[int, int],
    rois: List[PolygonROI]
) -> np.ndarray:
    """
    创建多个ROI的组合掩码
    
    Args:
        image_size: 图像尺寸 (width, height)
        rois: ROI列表
        
    Returns:
        组合掩码 (每个ROI使用不同的值)
    """
    width, height = image_size
    combined_mask = np.zeros((height, width), dtype=np.uint8)
    
    for i, roi in enumerate(rois):
        if len(roi.points) >= 3:
            # 每个ROI使用不同的值 (1, 2, 3, ...)
            mask_value = i + 1
            cv2.fillPoly(combined_mask, [np.array(roi.points)], mask_value)
    
    return combined_mask


def visualize_rois(
    image: Union[np.ndarray, Image.Image],
    rois: List[PolygonROI],
    output_path: Optional[Path] = None
) -> Image.Image:
    """
    可视化ROI标注
    
    Args:
        image: 输入图像
        rois: ROI列表
        output_path: 输出图像路径，None表示不保存
        
    Returns:
        带ROI标注的图像
    """
    if isinstance(image, np.ndarray):
        pil_image = Image.fromarray(image)
    else:
        pil_image = image.copy()
    
    draw = ImageDraw.Draw(pil_image)
    
    # 绘制每个ROI
    for i, roi in enumerate(rois):
        if len(roi.points) >= 3:
            # 使用不同颜色绘制不同ROI
            color = f"#{i%8:02x}{(i*2)%8:02x}{(i*3)%8:02x}"
            draw.polygon(roi.points, outline=color, width=2)
            
            # 绘制ROI ID
            center = roi.get_center()
            draw.text(center, roi.roi_id, fill=color)
    
    if output_path:
        pil_image.save(output_path)
    
    return pil_image


def filter_tiles_by_roi(
    tile_paths: List[Path],
    roi_file: Optional[Path] = None,
    tile_coord_lookup: Optional[Dict[str, Tuple[float, float]]] = None,
    roi_labels: Optional[List[str]] = None,
    tile_size: Optional[int] = None,
    visualization_config: Optional[Dict] = None
) -> List[Path]:
    """
    根据ROI区域过滤瓦片路径
    
    Args:
        tile_paths: 瓦片路径列表
        roi_file: ROI标注文件路径
        tile_coord_lookup: 瓦片坐标查找表 {filename: (x, y)}，其中x,y是瓦片左上角坐标
        roi_labels: 要包含的ROI标签列表，None表示包含所有ROI
        tile_size: 瓦片大小（像素），用于计算瓦片边界框
        visualization_config: 可视化配置字典，包含enabled, output_dir, slide_id等
        
    Returns:
        与ROI区域有重合的瓦片路径列表
    """
    if roi_file is None or not roi_file.exists():
        LOGGER.warning(f"无对应的JSON文件或JSON文件中没有ROI区域: {roi_file}")
        return tile_paths
    
    if tile_coord_lookup is None:
        LOGGER.warning("缺少瓦片坐标信息，无法进行ROI过滤")
        return tile_paths
    
    # 加载ROI标注
    rois = load_polygon_rois(roi_file, roi_format="json")
    
    # 按标签过滤ROI
    if roi_labels is not None:
        rois = [roi for roi in rois if roi.label in roi_labels]
    
    if not rois:
        LOGGER.warning(f"无对应的JSON文件或JSON文件中没有ROI区域: {roi_file}")
        return tile_paths
    
    # 过滤瓦片
    filtered_tiles = []
    for tile_path in tile_paths:
        coord = None
        current_tile_size = tile_size if tile_size is not None else 224  # 默认值
        
        # 从tile_coord_lookup获取坐标和瓦片大小
        if tile_coord_lookup is not None:
            try:
                import pandas as pd
                if isinstance(tile_coord_lookup, pd.DataFrame):
                    # 从DataFrame中获取坐标和瓦片大小
                    tile_info = tile_coord_lookup[tile_coord_lookup['filename'] == tile_path.name]
                    if not tile_info.empty:
                        coord = (float(tile_info.iloc[0]['x_level0']), float(tile_info.iloc[0]['y_level0']))
                        # 获取实际瓦片大小
                        if 'patch_size' in tile_info.columns:
                            current_tile_size = int(tile_info.iloc[0]['patch_size'])
                elif isinstance(tile_coord_lookup, dict):
                    # 从字典中获取坐标
                    coord = tile_coord_lookup.get(tile_path.name)
            except Exception as e:
                LOGGER.debug(f"从coord_lookup获取坐标失败: {e}")
        
        # 如果没有找到坐标，尝试从文件名解析
        if coord is None:
            parsed_coord = _parse_coords_from_name(tile_path.name)
            if parsed_coord is not None:
                coord = parsed_coord
            else:
                continue
        
        # 计算瓦片的边界框（coord是瓦片左上角坐标）
        # 瓦片覆盖区域: 从(x,y)到(x+tile_size, y+tile_size)
        tile_bbox = (
            coord[0],              # 左边界 = 左上角x坐标
            coord[1],              # 上边界 = 左上角y坐标  
            coord[0] + current_tile_size,  # 右边界 = 左上角x + 瓦片宽度
            coord[1] + current_tile_size   # 下边界 = 左上角y + 瓦片高度
        )
        
        # 检查瓦片边界框是否与任何ROI有重合（使用改进的算法）
        if any(_bbox_intersects_polygon_improved(tile_bbox, roi.points) for roi in rois):
            filtered_tiles.append(tile_path)
    
    # 如果有ROI区域但没有瓦片，输出详细诊断信息并生成可视化
    if len(rois) > 0 and len(filtered_tiles) == 0 and len(tile_paths) > 0:
        LOGGER.warning("诊断信息：有ROI区域但没有瓦片被选中")
        
        # 输出ROI坐标范围
        all_roi_points = []
        roi_labels = []
        for roi in rois:
            all_roi_points.extend(roi.points)
            roi_labels.append(roi.label)
        
        if all_roi_points:
            x_coords = [p[0] for p in all_roi_points]
            y_coords = [p[1] for p in all_roi_points]
            roi_x_min, roi_x_max = min(x_coords), max(x_coords)
            roi_y_min, roi_y_max = min(y_coords), max(y_coords)
            LOGGER.warning(f"ROI区域统计: {len(rois)}个ROI，标签: {roi_labels}")
            LOGGER.warning(f"ROI坐标范围: X({roi_x_min:.1f} ~ {roi_x_max:.1f}), Y({roi_y_min:.1f} ~ {roi_y_max:.1f})")
        
        # 输出瓦片坐标范围
        all_coords = []
        for tile_path in tile_paths:
            coord = None
            if tile_coord_lookup is not None:
                try:
                    import pandas as pd
                    if isinstance(tile_coord_lookup, pd.DataFrame):
                        tile_info = tile_coord_lookup[tile_coord_lookup['filename'] == tile_path.name]
                        if not tile_info.empty:
                            coord = (float(tile_info.iloc[0]['x_level0']), float(tile_info.iloc[0]['y_level0']))
                    elif isinstance(tile_coord_lookup, dict):
                        coord = tile_coord_lookup.get(tile_path.name)
                except:
                    pass
            
            if coord is None:
                parsed_coord = _parse_coords_from_name(tile_path.name)
                if parsed_coord is not None:
                    coord = parsed_coord
            if coord is not None:
                all_coords.append(coord)
        
        if all_coords:
            x_coords = [c[0] for c in all_coords]
            y_coords = [c[1] for c in all_coords]
            tile_x_min, tile_x_max = min(x_coords), max(x_coords)
            tile_y_min, tile_y_max = min(y_coords), max(y_coords)
            LOGGER.warning(f"瓦片坐标范围: X({tile_x_min:.1f} ~ {tile_x_max:.1f}), Y({tile_y_min:.1f} ~ {tile_y_max:.1f})")
            
            # 检查坐标范围是否重叠
            x_overlap = not (roi_x_max < tile_x_min or tile_x_max < roi_x_min)
            y_overlap = not (roi_y_max < tile_y_min or tile_y_max < roi_y_min)
            
            if not x_overlap:
                LOGGER.warning("X坐标范围不重叠：ROI区域与瓦片区域在X轴上完全分离")
            if not y_overlap:
                LOGGER.warning("Y坐标范围不重叠：ROI区域与瓦片区域在Y轴上完全分离")

        else:
            LOGGER.warning("没有有效的瓦片坐标数据")
        
        # 输出前几个瓦片的具体坐标用于调试
        LOGGER.warning("前5个瓦片坐标示例：")
        for i, tile_path in enumerate(tile_paths[:5]):
            coord = None
            if tile_coord_lookup is not None:
                try:
                    import pandas as pd
                    if isinstance(tile_coord_lookup, pd.DataFrame):
                        tile_info = tile_coord_lookup[tile_coord_lookup['filename'] == tile_path.name]
                        if not tile_info.empty:
                            coord = (float(tile_info.iloc[0]['x_level0']), float(tile_info.iloc[0]['y_level0']))
                    elif isinstance(tile_coord_lookup, dict):
                        coord = tile_coord_lookup.get(tile_path.name)
                except:
                    pass
            
            if coord is None:
                parsed_coord = _parse_coords_from_name(tile_path.name)
                if parsed_coord is not None:
                    coord = parsed_coord
            if coord is not None:
                LOGGER.warning(f"  {tile_path.name}: ({coord[0]:.1f}, {coord[1]:.1f})")
        
        # 生成可视化图片
        if visualization_config and visualization_config.get("enabled", False):
            output_dir = visualization_config.get("output_dir")
            slide_id = visualization_config.get("slide_id", "unknown")
            
            viz_path = visualize_roi_tile_positions(
                roi_file=roi_file,
                tile_paths=tile_paths,
                tile_coord_lookup=tile_coord_lookup,
                tile_size=tile_size,
                output_dir=output_dir,
                slide_id=slide_id
            )
            
            if viz_path:
                LOGGER.info(f"ROI与瓦片位置关系图已生成: {viz_path}")
            else:
                LOGGER.warning("生成ROI与瓦片位置关系图失败")
    
    return filtered_tiles


def _bbox_intersects_polygon(bbox: Tuple[float, float, float, float], polygon_points: List[Tuple[float, float]]) -> bool:
    """
    检查边界框是否与多边形有重合
    
    Args:
        bbox: 边界框 (x1, y1, x2, y2)
        polygon_points: 多边形顶点列表
        
    Returns:
        是否有重合
    """
    if len(polygon_points) < 3:
        return False
    
    x1, y1, x2, y2 = bbox
    
    # 方法1：检查多边形任何顶点是否在边界框内
    for point in polygon_points:
        if x1 <= point[0] <= x2 and y1 <= point[1] <= y2:
            return True
    
    # 方法2：检查边界框任何角点是否在多边形内
    bbox_corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    try:
        polygon_array = np.array(polygon_points, dtype=np.float32)
        for corner in bbox_corners:
            if cv2.pointPolygonTest(polygon_array, corner, False) >= 0:
                return True
    except Exception:
        # 如果OpenCV失败，使用手动方法
        pass
    
    # 方法3：检查边界框边是否与多边形边相交
    bbox_edges = [
        ((x1, y1), (x2, y1)),  # 上边
        ((x2, y1), (x2, y2)),  # 右边
        ((x2, y2), (x1, y2)),  # 下边
        ((x1, y2), (x1, y1))   # 左边
    ]
    
    polygon_edges = []
    n = len(polygon_points)
    for i in range(n):
        polygon_edges.append((polygon_points[i], polygon_points[(i + 1) % n]))
    
    # 检查边界框边与多边形边是否相交
    for bbox_edge in bbox_edges:
        for poly_edge in polygon_edges:
            if _line_segments_intersect(bbox_edge[0], bbox_edge[1], poly_edge[0], poly_edge[1]):
                return True
    
    return False


def _bbox_intersects_polygon_improved(bbox: Tuple[float, float, float, float], polygon_points: List[Tuple[float, float]]) -> bool:
    """
    改进的边界框与多边形重合检查，支持更宽松的重合判断
    
    Args:
        bbox: 边界框 (x1, y1, x2, y2)
        polygon_points: 多边形顶点列表
        
    Returns:
        是否有重合
    """
    if len(polygon_points) < 3:
        return False
    
    x1, y1, x2, y2 = bbox
    
    # 计算边界框中心点
    bbox_center_x = (x1 + x2) / 2
    bbox_center_y = (y1 + y2) / 2
    
    # 计算边界框的半宽高
    bbox_width = x2 - x1
    bbox_height = y2 - y1
    
    # 计算多边形的边界框
    poly_x_coords = [p[0] for p in polygon_points]
    poly_y_coords = [p[1] for p in polygon_points]
    poly_x_min, poly_x_max = min(poly_x_coords), max(poly_x_coords)
    poly_y_min, poly_y_max = min(poly_y_coords), max(poly_y_coords)
    
    # 方法1：检查多边形任何顶点是否在边界框内
    for point in polygon_points:
        if x1 <= point[0] <= x2 and y1 <= point[1] <= y2:
            return True
    
    # 方法2：检查边界框中心是否在多边形内（用于处理边界框完全包含多边形的情况）
    try:
        polygon_array = np.array(polygon_points, dtype=np.float32)
        if cv2.pointPolygonTest(polygon_array, (bbox_center_x, bbox_center_y), False) >= 0:
            return True
    except Exception:
        pass
    
    # 方法3：检查边界框是否与多边形边界框重叠
    # 这是最宽松的判断：只要边界框有重叠就认为有重合
    if (x2 >= poly_x_min and x1 <= poly_x_max and y2 >= poly_y_min and y1 <= poly_y_max):
        return True
    
    # 方法4：检查边界框边是否与多边形边相交
    bbox_edges = [
        ((x1, y1), (x2, y1)), # 上边
        ((x2, y1), (x2, y2)), # 右边
        ((x2, y2), (x1, y2)), # 下边
        ((x1, y2), (x1, y1))   # 左边
    ]
    
    polygon_edges = []
    n = len(polygon_points)
    for i in range(n):
        polygon_edges.append((polygon_points[i], polygon_points[(i + 1) % n]))
    
    for bbox_edge in bbox_edges:
        for poly_edge in polygon_edges:
            if _line_segments_intersect(bbox_edge[0], bbox_edge[1], poly_edge[0], poly_edge[1]):
                return True
    
    return False


def _line_segments_intersect(p1: Tuple[float, float], p2: Tuple[float, float], 
                           p3: Tuple[float, float], p4: Tuple[float, float]) -> bool:
    """
    检查两条线段是否相交
    """
    def ccw(A, B, C):
        return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])
    
    return ccw(p1, p3, p4) != ccw(p2, p3, p4) and ccw(p1, p2, p3) != ccw(p1, p2, p4)


def visualize_roi_tile_positions(
    roi_file: Path,
    tile_paths: List[Path],
    tile_coord_lookup: Optional[Dict[str, Tuple[float, float]]] = None,
    tile_size: Optional[int] = None,
    output_dir: Optional[Path] = None,
    slide_id: Optional[str] = None
) -> Optional[Path]:
    """
    可视化ROI区域和瓦片位置的相对关系
    
    当ROI区域内无瓦片时，生成可视化图片帮助调试
    
    Args:
        roi_file: ROI标注文件路径
        tile_paths: 瓦片路径列表
        tile_coord_lookup: 瓦片坐标查找表
        tile_size: 瓦片大小
        output_dir: 输出目录
        slide_id: 切片ID，用于生成文件名
        
    Returns:
        生成的可视化图片路径，失败时返回None
    """
    try:
        # 加载ROI
        rois = load_polygon_rois(roi_file, roi_format="json")
        if not rois:
            LOGGER.warning(f"无法加载ROI文件: {roi_file}")
            return None
        
        # 收集所有瓦片坐标
        tile_coords = []
        for tile_path in tile_paths:
            coord = None
            current_tile_size = tile_size if tile_size is not None else 224
            
            # 从tile_coord_lookup获取坐标
            if tile_coord_lookup is not None:
                try:
                    import pandas as pd
                    if isinstance(tile_coord_lookup, pd.DataFrame):
                        tile_info = tile_coord_lookup[tile_coord_lookup['filename'] == tile_path.name]
                        if not tile_info.empty:
                            coord = (float(tile_info.iloc[0]['x_level0']), float(tile_info.iloc[0]['y_level0']))
                            if 'patch_size' in tile_info.columns:
                                current_tile_size = int(tile_info.iloc[0]['patch_size'])
                    elif isinstance(tile_coord_lookup, dict):
                        coord = tile_coord_lookup.get(tile_path.name)
                except Exception as e:
                    LOGGER.debug(f"从coord_lookup获取坐标失败: {e}")
            
            # 如果没有找到坐标，尝试从文件名解析
            if coord is None:
                parsed_coord = _parse_coords_from_name(tile_path.name)
                if parsed_coord is not None:
                    coord = parsed_coord
            
            if coord is not None:
                tile_coords.append((coord, current_tile_size))
        
        if not tile_coords:
            LOGGER.warning("没有有效的瓦片坐标数据，无法生成可视化")
            return None
        
        # 计算坐标范围
        all_x = []
        all_y = []
        
        # 添加ROI顶点坐标
        for roi in rois:
            for point in roi.points:
                all_x.append(point[0])
                all_y.append(point[1])
        
        # 添加瓦片坐标
        for coord, _ in tile_coords:
            all_x.append(coord[0])
            all_y.append(coord[1])
            all_x.append(coord[0] + _)  # 瓦片右边界
            all_y.append(coord[1] + _)  # 瓦片下边界
        
        if not all_x or not all_y:
            LOGGER.warning("没有坐标数据，无法生成可视化")
            return None
        
        # 计算边界和缩放比例
        x_min, x_max = min(all_x), max(all_x)
        y_min, y_max = min(all_y), max(all_y)
        
        # 添加边距
        margin = max((x_max - x_min), (y_max - y_min)) * 0.1
        x_min -= margin
        x_max += margin
        y_min -= margin
        y_max += margin
        
        # 设置图像尺寸
        img_width, img_height = 1200, 800
        scale_x = img_width / (x_max - x_min)
        scale_y = img_height / (y_max - y_min)
        scale = min(scale_x, scale_y) * 0.9  # 留一些边距
        
        # 创建图像
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect('equal')
        ax.invert_yaxis()  # 图像坐标系，Y轴向下
        ax.set_title(f'ROI与瓦片位置关系图 - {slide_id or "未知切片"}')
        ax.set_xlabel('X坐标')
        ax.set_ylabel('Y坐标')
        
        # 绘制瓦片
        for coord, size in tile_coords:
            x, y = coord
            rect = patches.Rectangle(
                (x, y), size, size,
                linewidth=0.5, edgecolor='blue', facecolor='lightblue', alpha=0.6
            )
            ax.add_patch(rect)
        
        # 绘制ROI
        colors = ['red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive']
        for i, roi in enumerate(rois):
            color = colors[i % len(colors)]
            if len(roi.points) >= 3:
                polygon = patches.Polygon(
                    roi.points,
                    linewidth=2, edgecolor=color, facecolor=color, alpha=0.3
                )
                ax.add_patch(polygon)
                
                # 添加ROI标签
                center = roi.get_center()
                ax.text(center[0], center[1], f'{roi.label}({roi.roi_id})',
                       fontsize=8, ha='center', va='center',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
        
        # 添加图例
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='lightblue', edgecolor='blue', alpha=0.6, label='瓦片'),
            Patch(facecolor='red', edgecolor='red', alpha=0.3, label='ROI区域')
        ]
        ax.legend(handles=legend_elements, loc='upper right')
        
        # 添加统计信息
        stats_text = f"ROI数量: {len(rois)}\n瓦片数量: {len(tile_coords)}"
        ax.text(0.02, 0.98, stats_text,
               transform=ax.transAxes, fontsize=10,
               verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # 保存图像
        if output_dir is None:
            output_dir = Path(".")
        
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = f"roi_tile_visualization_{slide_id or 'unknown'}.png"
        output_path = output_dir / filename
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        LOGGER.info(f"ROI与瓦片位置关系图已保存: {output_path}")
        return output_path
        
    except Exception as e:
        LOGGER.error(f"生成ROI与瓦片位置关系图失败: {e}")
        return None


def _parse_coords_from_name(filename: str) -> Optional[Tuple[float, float]]:
    """从文件名解析坐标"""
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) < 3:
        return None
    try:
        return float(parts[1]), float(parts[2])
    except ValueError:
        return None