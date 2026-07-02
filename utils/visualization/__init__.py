# utils/visualization/__init__.py
"""
visualization - 美化可视化模块

提供 YOLO 检测结果的美化绘制功能：
- 圆角检测框
- 中文标签支持
- 标签映射
- 文本尺寸预计算缓存

使用示例：
    from utils.visualization import BeautifyVisualizer, Detection, DrawStyle

    visualizer = BeautifyVisualizer(
        labels=["person", "car"],
        label_mapping={"person": "人员", "car": "汽车"},
        color_mapping={"person": (0, 255, 0), "car": (255, 0, 0)}
    )

    # 从 YOLO 结果创建检测列表
    detections = BeautifyVisualizer.from_yolo_results(
        boxes=boxes.xyxy.cpu().numpy(),
        confidences=boxes.conf.cpu().numpy(),
        labels=labels
    )

    # 绘制
    annotated = visualizer.draw(frame, detections, use_label_mapping=True)
"""

from .core.data_types import Detection, DrawStyle, LabelPosition, LabelLayout
from .core.text_cache import TextSizeCache
from .core.draw_utils import RoundedRect, LayoutCalculator
from .core.renderers import PillowTextRenderer
from .visualizer import BeautifyVisualizer

__all__ = [
    # 数据类型
    'Detection',
    'DrawStyle',
    'LabelPosition',
    'LabelLayout',

    # 工具类
    'TextSizeCache',
    'RoundedRect',
    'LayoutCalculator',
    'PillowTextRenderer',

    # 主类
    'BeautifyVisualizer',
]