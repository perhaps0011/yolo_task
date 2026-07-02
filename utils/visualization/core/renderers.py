#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文本渲染器模块

特点：
- 不做 BGR<->RGB 颜色转换
- Pillow 绘制文本（支持中英文）
- 框由 cv2 绘制（保留智能圆角）
"""

from typing import Tuple, List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data_types import DrawStyle
from .text_cache import TextSizeCache


class PillowTextRenderer:
    """
    Pillow 文本渲染器

    特点：
    - 不做颜色空间转换（BGR 进 BGR 出）
    - 支持中英文
    - 批量渲染
    """

    def __init__(self, size_cache: Optional[TextSizeCache] = None):
        self._size_cache = size_cache

    def set_cache(self, cache: TextSizeCache) -> None:
        self._size_cache = cache

    def render_batch(
            self,
            img: np.ndarray,
            texts: List[Tuple[str, Tuple[int, int], Tuple[int, int, int]]],
            style: DrawStyle
    ) -> np.ndarray:
        """
        批量渲染文本（不做颜色转换）

        Args:
            img: BGR 图像
            texts: [(text, position, color), ...]
            style: 绘制样式

        Returns:
            绘制后的 BGR 图像
        """
        if not texts:
            return img

        pil_img = Image.fromarray(img)
        draw = ImageDraw.Draw(pil_img)
        font = self._get_font(style)

        for text, pos, color in texts:
            draw.text(pos, text, font=font, fill=color)

        return np.array(pil_img)

    def get_text_size(self, text: str, style: DrawStyle) -> Tuple[int, int]:
        """获取文本尺寸"""
        if self._size_cache is not None:
            parts = text.rsplit(' ', 1)
            if len(parts) == 2:
                label = parts[0]
                return self._size_cache.get_size(label, style.font_size)

        font = self._get_font(style)
        bbox = font.getbbox(text)
        return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])

    def _get_font(self, style: DrawStyle) -> ImageFont.FreeTypeFont:
        """获取字体"""
        if self._size_cache is not None:
            return self._size_cache.get_font(style.font_size)

        try:
            return ImageFont.truetype(style.font_path, style.font_size)
        except OSError:
            return ImageFont.load_default()