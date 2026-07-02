# utils/visualization/visualizer.py
"""
美化可视化器模块

职责：美化绘制（支持中英文）
如果不需要美化，直接用 YOLO 原生: results[0].plot()

特点：
- cv2 绘制圆角框（智能圆角）
- Pillow 绘制文本（无颜色转换）
- 文本尺寸预计算缓存
"""

from typing import List, Dict, Tuple, Optional

import numpy as np

from .core.data_types import Detection, DrawStyle
from .core.text_cache import TextSizeCache
from .core.draw_utils import RoundedRect, LayoutCalculator
from .core.renderers import PillowTextRenderer


class BeautifyVisualizer:
    """
    YOLO 检测结果美化可视化器

    使用场景：
    - 需要美化效果（圆角框、自定义字体）
    - 需要中文标签显示
    - 需要标签映射（如 person -> 人员）

    如果不需要美化效果，请直接使用 YOLO 原生绘制：
        results = model(image)
        annotated = results[0].plot()
    """

    def __init__(
            self,
            labels: List[str],
            label_mapping: Optional[Dict[str, str]] = None,
            color_mapping: Optional[Dict[str, Tuple[int, int, int]]] = None,
            default_color: Tuple[int, int, int] = (0, 255, 0),
            font_path: str = "LXGWWenKai-Bold.ttf",
            font_sizes: Optional[Tuple[int, ...]] = None
    ):
        """
        初始化美化可视化器

        Args:
            labels: 标签列表（英文原始标签，如 YOLO 模型的 names）
            label_mapping: 标签映射字典（例如：{"person": "人员", "car": "汽车"}）
            color_mapping: 颜色映射字典，键为原始标签，值为 BGR 颜色
            default_color: 默认颜色 (BGR)
            font_path: 字体路径（需支持中文）
            font_sizes: 预计算的字号范围
        """
        self.label_mapping = label_mapping or {}
        self.color_mapping = color_mapping or {}
        self.default_color = default_color

        # 文本尺寸缓存
        self._size_cache = TextSizeCache(
            labels=labels,
            label_mapping=label_mapping,
            font_path=font_path,
            font_sizes=font_sizes
        )

        # Pillow 文本渲染器
        self._renderer = PillowTextRenderer(size_cache=self._size_cache)

    def draw(
            self,
            image: np.ndarray,
            detections: List[Detection],
            style: Optional[DrawStyle] = None,
            use_label_mapping: bool = False
    ) -> np.ndarray:
        """
        美化绘制检测结果

        Args:
            image: 输入图像 (BGR)
            detections: 检测结果列表
            style: 绘制样式（None 则根据图像尺寸自动生成）
            use_label_mapping: 是否使用标签映射

        Returns:
            绘制后的图像 (BGR)
        """
        if not detections:
            return image.copy()

        h, w = image.shape[:2]
        style = style or DrawStyle.from_image_size(h, w)

        result = image.copy()

        # 收集文本（用于批量渲染）
        texts: List[Tuple[str, Tuple[int, int], Tuple[int, int, int]]] = []

        for det in detections:
            x1, y1, x2, y2 = det.box
            color = self.color_mapping.get(det.label, det.color or self.default_color)

            # 获取显示标签
            display_label = (
                self.label_mapping.get(det.label, det.label)
                if use_label_mapping
                else det.label
            )
            label_text = f"{display_label} {det.confidence * 100:.1f}%"

            # 获取文本尺寸
            text_size = self._size_cache.get_size(display_label, style.font_size)

            # 计算标签布局
            layout = LayoutCalculator.compute(det.box, text_size, (h, w), style)

            # 计算圆角配置
            det_corners = LayoutCalculator.get_corners(layout, for_detection=True)
            label_corners = LayoutCalculator.get_corners(layout, for_detection=False)

            # 1. cv2 绘制检测框（圆角边框）
            RoundedRect.bordered(
                result, (x1, y1), (x2, y2),
                color, style.line_width, style.radius, det_corners
            )

            # 2. cv2 绘制标签背景（圆角填充）
            lx1, ly1, lx2, ly2 = layout.box
            RoundedRect.filled(
                result, (lx1, ly1), (lx2, ly2),
                color, style.radius, label_corners
            )

            # 3. 收集文本
            texts.append((label_text, layout.text_pos, style.text_color))

        # 4. Pillow 批量渲染文本（无颜色转换）
        if texts:
            result = self._renderer.render_batch(result, texts, style)

        return result

    @staticmethod
    def from_yolo_results(
            boxes: np.ndarray,
            confidences: np.ndarray,
            labels: List[str],
            color_mapping: Optional[Dict[str, Tuple[int, int, int]]] = None
    ) -> List[Detection]:
        """从 YOLO 推理结果创建 Detection 列表"""
        color_mapping = color_mapping or {}
        return [
            Detection(
                box=(int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                confidence=float(conf),
                label=label,
                color=color_mapping.get(label, (0, 255, 0))
            )
            for box, conf, label in zip(boxes, confidences, labels)
        ]