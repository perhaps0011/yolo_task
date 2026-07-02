#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :analyzers.py
# @Time      :2025/12/21 20:35:50
# @Author    :雨霓同学
# @Project   :yolo_server
# @Function  :
#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :analyzers.py
# @Time      :2025/12/21 21:15:32
# @Author    :雨霓同学
# @Project   :yolo_server
# @Function  : YOLO 数据集统计分析模块 —— 负责收集、计算和聚合各类数据分布指标

"""
本模块专注于数据集的“统计分析”（Analysis）部分，回答的问题是：
“这个数据集长什么样？类别平衡吗？目标大小和形状分布如何？”

核心功能包括：
- 统计每个类别的实例数（instance_count）、出现图像数（image_count）
- 计算边界框的归一化面积（area）和长宽比（aspect ratio）的平均值与标准差
- 支持 detection 和 segmentation 两种任务（分割任务使用外接矩形计算面积/长宽比）
- 使用 dataclass 结构化存储统计结果，便于后续报告生成或可视化

所有统计均基于归一化坐标，不读取图像像素内容，效率高、隐私安全。
"""

import math
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional

# 从常量模块导入任务类型和检测格式字段数
from utils.data_validation.core.constants import TaskType, DETECTION_FIELDS

logger = logging.getLogger(__name__)


# ============================================================
# 1. 数据结构定义（使用 dataclass 装饰器）
# ============================================================

@dataclass
class ClassStatistics:
    """
    单个类别的完整统计数据容器。

    使用 @dataclass 装饰器的原因和好处（重点解释）：
    - Python 的 dataclass 是 Python 3.7+ 提供的“数据类”装饰器
    - 它会自动为类生成 __init__、__repr__、__eq__ 等常用方法
    - 你只需要声明字段类型和默认值，就能得到一个干净、标准的类
    - 相比手动写 __init__(self, class_id, class_name, ...)，代码更简洁、更不易出错
    - 特别适合“纯数据容器”（DTO - Data Transfer Object）场景，正好是我们这里的需求

    示例：不写 @dataclass 时，你需要手动写：
        def __init__(self, class_id, class_name, instance_count=0, ...):
            self.class_id = class_id
            ...
    用了 @dataclass 后，这些都自动生成，省事且规范。
    """
    class_id: int                  # 类别 ID（从 0 开始）
    class_name: str                # 类别名称（如 "person", "car"）

    instance_count: int = 0        # 该类别总实例数（所有标注框数量）
    image_count: int = 0           # 该类别出现的图像数量（图像覆盖数）

    # bbox_areas 和 bbox_aspect_ratios 使用 field(default_factory=list)
    # 原因：如果写 = []，所有实例会共享同一个 list（Python 陷阱！）
    # default_factory=list 确保每个对象都有独立的空列表
    bbox_areas: List[float] = field(default_factory=list)          # 所有该类 bbox 的归一化面积
    bbox_aspect_ratios: List[float] = field(default_factory=list)  # 所有该类 bbox 的宽高比

    # ============================================================
    # 使用 @property 装饰器定义“计算属性”（重点解释）
    # ============================================================

    @property
    def avg_area(self) -> float:
        """
        计算该类别所有 bbox 的平均归一化面积。

        @property 装饰器的作用：
        - 让方法可以像“属性”一样被访问：obj.avg_area 而不是 obj.avg_area()
        - 实现“延迟计算”：只有在访问时才计算，不占用额外存储空间
        - 保持接口简洁：调用者不需要知道这是计算得来的还是存储的
        - 这是 Python 中实现“getter”的标准做法
        """
        return sum(self.bbox_areas) / len(self.bbox_areas) if self.bbox_areas else 0.0

    @property
    def std_area(self) -> float:
        """该类别 bbox 面积的标准差（调用外部统一函数计算）"""
        return calculate_std(self.bbox_areas)

    @property
    def avg_aspect_ratio(self) -> float:
        """该类别所有 bbox 的平均长宽比（width / height）"""
        return sum(self.bbox_aspect_ratios) / len(self.bbox_aspect_ratios) if self.bbox_aspect_ratios else 0.0

    @property
    def std_aspect_ratio(self) -> float:
        """该类别长宽比的标准差"""
        return calculate_std(self.bbox_aspect_ratios)


@dataclass
class SplitStatistics:
    """
    单个数据集划分（train/val/test）的统计汇总容器。

    同样使用 @dataclass，自动生成初始化和打印方法。
    """
    split_name: str                          # 划分名称，如 "train"
    total_images: int = 0                    # 该划分总图像数
    total_instances: int = 0                  # 该划分总实例数（所有类别之和）
    class_stats: Dict[int, ClassStatistics] = field(default_factory=dict)
                                             # key: class_id → ClassStatistics 对象

    def get_class_stat(self, class_id: int, class_name: str) -> ClassStatistics:
        """
        获取指定类别的统计对象（懒加载模式）。

        如果尚未存在，则自动创建并加入字典。
        这样调用方无需手动判断是否存在，代码更简洁。
        """
        if class_id not in self.class_stats:
            self.class_stats[class_id] = ClassStatistics(class_id=class_id, class_name=class_name)
        return self.class_stats[class_id]


# ============================================================
# 2. 通用工具函数
# ============================================================

def calculate_std(data: List[float]) -> float:
    """
    计算样本标准差（Sample Standard Deviation）。

    为什么用 n-1 而不是 n：
    - 统计学上，当从样本估计总体标准差时，使用 n-1（贝塞尔校正）能得到无偏估计
    - 更适合我们这种“小样本推断总体”的场景
    - 如果数据少于2个，直接返回 0.0 避免除零错误
    """
    if len(data) < 2:
        return 0.0
    mean = sum(data) / len(data)
    variance = sum((x - mean) ** 2 for x in data) / (len(data) - 1)
    return math.sqrt(variance)


# ============================================================
# 3. 标签解析函数（支持 detection 和 segmentation）
# ============================================================

def parse_detection_label(parts: List[str]) -> Optional[Dict]:
    """
    解析一行检测任务（bounding box）的标签，提取所需统计指标。

    YOLO 检测格式：class_id x_center y_center width height（均为归一化）
    我们只需要 width 和 height 来计算面积和长宽比。
    """
    if len(parts) != DETECTION_FIELDS:  # 必须正好5个字段
        return None

    try:
        class_id = int(parts[0])
        w, h = float(parts[3]), float(parts[4])

        if w > 0 and h > 0:  # 防止宽高为0导致除零或负面积
            return {
                "class_id": class_id,
                "width": w,
                "height": h,
                "area": w * h,
                "aspect_ratio": w / h
            }
    except (ValueError, IndexError):
        pass  # 转换失败视为无效行

    return None


def parse_segmentation_label(parts: List[str]) -> Optional[Dict]:
    """
    解析一行分割任务（polygon）的标签。

    YOLO 分割格式：class_id x1 y1 x2 y2 ... xn yn（归一化坐标）
    我们计算其外接矩形（bounding box）的宽高、面积、长宽比，用于近似统计。
    """
    if len(parts) < 7 or (len(parts) - 1) % 2 != 0:  # 至少 class + 3对坐标，且坐标必须成对
        return None

    try:
        class_id = int(parts[0])
        points = [float(p) for p in parts[1:]]

        xs = points[0::2]  # 取所有 x 坐标（索引 0,2,4...）
        ys = points[1::2]  # 取所有 y 坐标（索引 1,3,5...）

        w = max(xs) - min(xs)
        h = max(ys) - min(ys)

        if w > 0 and h > 0:
            return {
                "class_id": class_id,
                "width": w,
                "height": h,
                "area": w * h,
                "aspect_ratio": w / h
            }
    except (ValueError, IndexError):
        pass

    return None


def analyze_label_lines(
    lines: List[str],
    task_type: str = TaskType.DETECTION
) -> List[Dict]:
    """
    分析整个标签文件的所有行，提取每行有效的统计信息。

    Args:
        lines: 标签文件按行分割的内容
        task_type: 任务类型，决定使用哪个解析器

    Returns:
        成功解析的标签项列表（每个元素是一个 dict，包含 class_id, area 等）
    """
    results = []
    # 根据任务类型动态选择解析函数（策略模式的一种简单实现）
    parser = parse_detection_label if task_type == TaskType.DETECTION else parse_segmentation_label

    for line in lines:
        parts = line.strip().split()
        if not parts:  # 跳过空行
            continue
        parsed = parser(parts)
        if parsed:
            results.append(parsed)

    return results


# ============================================================
# 4. 核心统计收集函数
# ============================================================

def collect_split_statistics(
    image_paths: List[Path],
    split_name: str,
    class_names: List[str],
    task_type: str = TaskType.DETECTION
) -> SplitStatistics:
    """
    对单个数据集划分（train/val/test）进行完整统计分析。

    遍历所有图像 → 找到对应标签 → 解析每行 → 更新统计指标。

    Args:
        image_paths: 该划分所有图像路径列表（通常来自 validators.get_image_paths）
        split_name: 划分名称，用于标识
        class_names: 完整的类别名称列表（从 data.yaml 读取）
        task_type: 任务类型

    Returns:
        填充完整的 SplitStatistics 对象
    """
    stats = SplitStatistics(split_name=split_name, total_images=len(image_paths))

    for img_path in image_paths:
        # 推导标签路径：标准 YOLO 布局 images/... → labels/...
        label_path = img_path.parent.parent / "labels" / (img_path.stem + ".txt")

        if not label_path.exists():
            logger.debug(f"标签文件不存在（空标注图像）：{label_path}")
            continue

        try:
            with open(label_path, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
        except Exception as e:
            logger.error(f"读取标签文件失败: {label_path}，错误: {e}")
            continue

        if not lines:
            continue  # 空标签文件表示无目标，跳过统计

        # 用于记录本图像中出现过的类别（去重后计入 image_count）
        classes_in_image = set()

        parsed_items = analyze_label_lines(lines, task_type)

        for item in parsed_items:
            class_id = item["class_id"]
            # 安全获取类别名称，防止 class_id 越界
            class_name = class_names[class_id] if class_id < len(class_names) else f"unknown_{class_id}"

            class_stat = stats.get_class_stat(class_id, class_name)

            # 更新各项指标
            class_stat.instance_count += 1
            class_stat.bbox_areas.append(item["area"])
            class_stat.bbox_aspect_ratios.append(item["aspect_ratio"])

            classes_in_image.add(class_id)
            stats.total_instances += 1

        # 每张图像只计数一次该类别出现
        for class_id in classes_in_image:
            stats.class_stats[class_id].image_count += 1

    logger.info(f"{split_name.upper()} 划分统计完成：{stats.total_images} 张图像，{stats.total_instances} 个实例")
    return stats


# ============================================================
# 5. 统计聚合函数（可选，用于多划分汇总）
# ============================================================

def aggregate_statistics(
    split_stats_list: List[SplitStatistics]
) -> Dict[str, SplitStatistics]:
    """
    将多个划分的统计结果聚合为字典，便于后续统一报告或可视化。

    Args:
        split_stats_list: 多个 SplitStatistics 对象列表

    Returns:
        dict: key 为 split_name（如 "train"），value 为对应统计对象
    """
    aggregated = {stats.split_name: stats for stats in split_stats_list}
    logger.info(f"统计聚合完成，共 {len(aggregated)} 个划分")
    return aggregated


if __name__ == "__main__":
    import sys
    from pathlib import Path

    # 获取路径参数
    data_path = Path(r"C:\Users\Matri\Desktop\yolo_server\data\train")

    # 类别名称，可根据实际修改
    class_names = ['head', 'ordinary_clothes', 'person', 'reflective_vest', 'safety_helmet']

    print(f"=== 分析数据集: {data_path} ===\n")

    # 1. 获取图像列表
    images_dir = data_path / "images"
    from validators import get_image_paths

    images = get_image_paths(images_dir)

    if not images:
        print("未找到图像，请检查路径")
        sys.exit(1)

    # 2. 收集统计数据
    split_name = data_path.name  # 用目录名作为划分名
    stats = collect_split_statistics(images, split_name, class_names, TaskType.DETECTION)
    # 3. 输出结果
    print(f"图像总数: {stats.total_images}")
    print(f"实例总数: {stats.total_instances}")
    print()

    if stats.class_stats:
        print(f"{'类别ID':<8} {'类别名称':<12} {'实例数':<10} {'图像数':<10} {'均面积':<12} {'均宽高比':<10}")
        print("-" * 70)

        for class_id in sorted(stats.class_stats.keys()):
            cs = stats.class_stats[class_id]
            print(f"{class_id:<8} {cs.class_name:<12} {cs.instance_count:<10} "
                f"{cs.image_count:<10} {cs.avg_area:<12.4f} {cs.avg_aspect_ratio:<10.2f}")
    else:
        print("未找到标注实例")
    print(stats.class_stats.keys())