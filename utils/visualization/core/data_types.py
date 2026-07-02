#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据结构定义

开发顺序: 底层 1/7
依赖: 无
"""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Tuple


@dataclass
class Detection:
    """单个检测结果"""
    box: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    label: str
    color: Tuple[int, int, int] = (0, 255, 0)  # BGR


@dataclass
class DrawStyle:
    """绘制样式配置"""
    font_path: str = "LXGWWenKai-Bold.ttf"
    font_size: int = 26
    line_width: int = 1
    padding_x: int = 6
    padding_y: int = 10
    radius: int = 3
    text_color: Tuple[int, int, int] = (0, 0, 0)  # BGR

    @classmethod
    def from_image_size(
            cls,
            height: int,
            width: int,
            ref_dim: int = 720,
            base_font_size: int = 26,
            base_line_width: int = 2,
            base_padding_x: int = 10,
            base_padding_y: int = 10,
            base_radius: int = 8,
            **kwargs
    ) -> "DrawStyle":
        """根据图像尺寸自适应计算样式参数"""
        scale = min(height, width) / max(ref_dim, 1)
        return cls(
            font_size=max(10, int(base_font_size * scale)),
            line_width=max(1, int(base_line_width * scale)),
            padding_x=max(5, int(base_padding_x * scale)),
            padding_y=max(5, int(base_padding_y * scale)),
            radius=max(3, int(base_radius * scale)),
            **kwargs
        )


class LabelPosition(Enum):
    """标签位置"""
    ABOVE = auto()
    INSIDE_TOP = auto()
    BELOW = auto()


@dataclass
class LabelLayout:
    """标签布局信息"""
    box: Tuple[int, int, int, int]
    text_pos: Tuple[int, int]
    position: LabelPosition
    align_right: bool = False
    label_wider: bool = False
