#!/usr/bin/env python3
"""
批量处理多个目录下的slice.db数据库，转换为ROI JSON文件
支持山东毓璜顶病理标注数据结构
"""

import json
import sqlite3
import logging
import argparse
import os
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)


class BatchDatabaseToROIConverter:
    """批量数据库到ROI转换器"""
    
    def __init__(self, base_dir: Path, output_dir: Path):
        self.base_dir = base_dir
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.conversion_log = []
    
    def find_all_databases(self, pattern: str = "**/slice.db") -> List[Path]:
        """查找所有slice.db文件"""
        db_files = list(self.base_dir.glob(pattern))
        LOGGER.info(f"找到 {len(db_files)} 个数据库文件")
        return sorted(db_files)
    
    def extract_slide_key_from_path(self, db_path: Path) -> str:
        """从路径中提取切片标识符"""
        # 在同目录下查找.mrxs文件，使用其文件名作为slide_key
        
        db_dir = db_path.parent
        mrxs_files = list(db_dir.glob("*.mrxs"))
        
        if not mrxs_files:
            raise FileNotFoundError(f"在目录 {db_dir} 中未找到.mrxs文件，无法确定slide_key")
        
        if len(mrxs_files) > 1:
            raise ValueError(f"在目录 {db_dir} 中找到多个.mrxs文件: {[f.name for f in mrxs_files]}，无法确定唯一的slide_key")
        
        # 返回.mrxs文件的主文件名（去掉扩展名）
        return mrxs_files[0].stem
    
    def load_roi_groups(self, db_path: Path) -> Dict[int, str]:
        """加载ROI组信息"""
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute("SELECT id, groupName FROM MarkGroup WHERE isShow = 1")
            groups = {row[0]: row[1] for row in cursor.fetchall()}
            return groups
        except sqlite3.Error as e:
            LOGGER.warning(f"加载ROI组失败 {db_path}: {e}")
            return {}
        finally:
            conn.close()
    
    def load_roi_marks(self, db_path: Path) -> List[Dict[str, Any]]:
        """加载ROI标注数据"""
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute("""
                SELECT id, position, groupId, remark, createTime 
                FROM Mark_label_None 
                WHERE position IS NOT NULL AND position != ''
                ORDER BY createTime
            """)
            marks = []
            for row in cursor.fetchall():
                try:
                    position_data = json.loads(row[1])
                    group_ids = json.loads(row[2]) if row[2] else []
                    
                    marks.append({
                        'id': row[0],
                        'position': position_data,
                        'group_ids': group_ids,
                        'remark': row[3] or '',
                        'create_time': row[4]
                    })
                except json.JSONDecodeError as e:
                    LOGGER.warning(f"解析position数据失败 {db_path}, 标记ID {row[0]}: {e}")
                    continue
            
            return marks
        except sqlite3.Error as e:
            LOGGER.warning(f"加载ROI标注失败 {db_path}: {e}")
            return []
        finally:
            conn.close()
    
    def extract_polygon_points(self, position_data: Dict[str, Any]) -> List[List[float]]:
        """从position数据中提取多边形顶点"""
        if 'x' in position_data and 'y' in position_data:
            x_coords = position_data['x']
            y_coords = position_data['y']
            
            if len(x_coords) != len(y_coords):
                return []
            
            if len(x_coords) < 3:
                return []
            
            points = []
            for i in range(len(x_coords)):
                try:
                    points.append([float(x_coords[i]), float(y_coords[i])])
                except (ValueError, TypeError):
                    return []
            
            return points
        else:
            return []
    
    def convert_to_roi_json(
        self, 
        slide_key: str, 
        marks: List[Dict[str, Any]], 
        groups: Dict[int, str],
        db_path: Path,
        filter_groups: Optional[List[str]] = None
    ) -> Optional[Dict[str, Any]]:
        """将标注数据转换为ROI JSON格式"""
        if not marks:
            return None
        
        annotations = []
        
        for i, mark in enumerate(marks):
            points = self.extract_polygon_points(mark['position'])
            
            if not points:
                continue
            
            # 获取ROI标签
            roi_label = "未知区域"
            if mark['group_ids']:
                for group_id in mark['group_ids']:
                    if group_id in groups:
                        roi_label = groups[group_id]
                        break
            
            # 应用组过滤
            if filter_groups and roi_label not in filter_groups:
                continue
            
            annotation = {
                "id": f"roi_{i}",
                "label": roi_label,
                "type": "polygon",
                "points": points,
                "properties": {
                    "remark": mark['remark'],
                    "create_time": mark['create_time'],
                    "mark_id": mark['id'],
                    "group_ids": mark['group_ids'],
                    "source_db": str(db_path)
                }
            }
            annotations.append(annotation)
        
        if not annotations:
            return None
        
        roi_json = {
            "slide_id": slide_key,
            "image_info": {
                "slide_id": slide_key,
                "source": "slice_db_batch_conversion",
                "source_db": str(db_path),
                "total_annotations": len(annotations),
                "conversion_time": datetime.now().isoformat()
            },
            "annotations": annotations
        }
        
        return roi_json
    
    def convert_single_db(
        self, 
        db_path: Path, 
        filter_groups: Optional[List[str]] = None
    ) -> Optional[str]:
        """转换单个数据库文件"""
        try:
            # 提取切片标识符
            slide_key = self.extract_slide_key_from_path(db_path)
            LOGGER.info(f"处理数据库: {db_path.name} -> {slide_key}")
            
            # 加载数据
            groups = self.load_roi_groups(db_path)
            marks = self.load_roi_marks(db_path)
            
            if not groups:
                LOGGER.warning(f"数据库 {db_path} 没有ROI组数据")
                return None
            
            if not marks:
                LOGGER.warning(f"数据库 {db_path} 没有ROI标注数据")
                return None
            
            # 转换
            roi_json = self.convert_to_roi_json(
                slide_key, marks, groups, db_path, filter_groups
            )
            
            if not roi_json:
                LOGGER.warning(f"数据库 {db_path} 转换后没有有效的ROI")
                return None
            
            # 保存文件
            output_file = self.output_dir / f"{slide_key}.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(roi_json, f, ensure_ascii=False, indent=2)
            
            # 记录转换日志
            log_entry = {
                "slide_key": slide_key,
                "db_path": str(db_path),
                "output_file": str(output_file),
                "roi_count": len(roi_json['annotations']),
                "groups": list(set(anno['label'] for anno in roi_json['annotations'])),
                "conversion_time": datetime.now().isoformat()
            }
            self.conversion_log.append(log_entry)
            
            LOGGER.info(f"✅ 转换成功: {slide_key} -> {output_file}")
            LOGGER.info(f"   包含 {len(roi_json['annotations'])} 个ROI标注")
            
            return str(output_file)
            
        except Exception as e:
            LOGGER.error(f"❌ 转换失败 {db_path}: {e}")
            return None

    def batch_convert(
        self, 
        filter_groups: Optional[List[str]] = None,
        max_workers: int = 1
    ) -> Dict[str, Any]:
        """批量转换所有数据库"""
        # 查找所有数据库文件
        db_files = self.find_all_databases()
        
        if not db_files:
            LOGGER.warning("没有找到任何slice.db文件")
            return {"success": 0, "failed": 0, "output_files": []}
        
        LOGGER.info(f"开始批量转换 {len(db_files)} 个数据库文件")
        
        # 转换统计
        success_count = 0
        failed_count = 0
        output_files = []
        
        # 逐个转换（避免并发问题）
        for db_path in db_files:
            output_file = self.convert_single_db(db_path, filter_groups)
            if output_file:
                success_count += 1
                output_files.append(output_file)
            else:
                failed_count += 1
        
        # 保存转换日志
        log_file = self.output_dir / "conversion_log.json"
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump({
                "summary": {
                    "total_dbs": len(db_files),
                    "success": success_count,
                    "failed": failed_count,
                    "conversion_time": datetime.now().isoformat()
                },
                "details": self.conversion_log
            }, f, ensure_ascii=False, indent=2)
        
        LOGGER.info(f"批量转换完成！")
        LOGGER.info(f"成功: {success_count}, 失败: {failed_count}")
        LOGGER.info(f"转换日志: {log_file}")
        
        return {
            "success": success_count,
            "failed": failed_count,
            "output_files": output_files,
            "log_file": str(log_file)
        }
    
    def generate_summary_report(self) -> None:
        """生成转换摘要报告"""
        if not self.conversion_log:
            return
        
        # 统计信息
        total_slides = len(self.conversion_log)
        total_rois = sum(log['roi_count'] for log in self.conversion_log)
        all_groups = set()
        for log in self.conversion_log:
            all_groups.update(log['groups'])
        
        report = f"""
# ROI转换摘要报告

## 转换统计
- 总切片数: {total_slides}
- 总ROI数: {total_rois}
- 平均每切片ROI数: {total_rois/total_slides:.1f}
- ROI类型: {len(all_groups)} 种

## ROI类型分布
"""
        
        # 统计每种类型的数量
        group_counts = {}
        for log in self.conversion_log:
            for group in log['groups']:
                group_counts[group] = group_counts.get(group, 0) + 1
        
        for group, count in sorted(group_counts.items(), key=lambda x: x[1], reverse=True):
            report += f"- {group}: {count} 个切片\n"
        
        report += f"""
## 详细信息
"""
        
        for log in self.conversion_log:
            report += f"- {log['slide_key']}: {log['roi_count']} 个ROI ({', '.join(log['groups'])})\n"
        
        # 保存报告
        report_file = self.output_dir / "conversion_summary.md"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        LOGGER.info(f"摘要报告: {report_file}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="批量转换slice.db为ROI JSON文件")
    parser.add_argument("--base-dir", type=str, 
                       default="/home/ipmi2025/hyt/xiayanai/data/山东毓璜顶/病理标注/data",
                       help="标注数据根目录")
    parser.add_argument("--output-dir", type=str,
                       default="../data/roi_annotations",
                       help="输出目录")
    parser.add_argument("--filter-groups", nargs="+", 
                       help="过滤的ROI组名称")
    parser.add_argument("--pattern", type=str, default="**/slice.db",
                       help="数据库文件搜索模式")
    
    args = parser.parse_args()
    
    # 设置路径
    base_dir = Path(args.base_dir)
    output_dir = Path(args.output_dir)
    
    if not base_dir.exists():
        LOGGER.error(f"标注数据目录不存在: {base_dir}")
        return
    
    LOGGER.info(f"标注数据目录: {base_dir}")
    LOGGER.info(f"输出目录: {output_dir}")
    
    if args.filter_groups:
        LOGGER.info(f"过滤ROI组: {args.filter_groups}")
    
    # 执行批量转换
    converter = BatchDatabaseToROIConverter(base_dir, output_dir)
    result = converter.batch_convert(filter_groups=args.filter_groups)
    
    # 生成摘要报告
    converter.generate_summary_report()
    
    # 打印最终结果
    print(f"\n🎉 批量转换完成！")
    print(f"✅ 成功: {result['success']} 个数据库")
    print(f"❌ 失败: {result['failed']} 个数据库")
    print(f"📁 输出目录: {output_dir}")
    print(f"📋 转换日志: {result['log_file']}")


if __name__ == "__main__":
    main()
