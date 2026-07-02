#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文本尺寸预计算缓存

开发顺序: 底层 2/7
依赖: PIL
"""

from typing import Dict, Tuple, List, Optional
from PIL import Image, ImageDraw, ImageFont


class TextSizeCache:
    """
    文本尺寸预计算缓存
    
    初始化时一次性计算所有 (标签, 字号) 组合，运行时 O(1) 查表
    """
    
    def __init__(
        self,
        labels: List[str],
        label_mapping: Optional[Dict[str, str]] = None,
        font_path: str = "LXGWWenKai-Bold.ttf",
        font_sizes: Optional[Tuple[int, ...]] = None,
        confidence_template: str = "99.0%"
    ):
        self.font_path = font_path
        self.label_mapping = label_mapping or {}
        self.font_sizes = font_sizes or tuple(range(10, 42, 2))
        self.confidence_template = confidence_template
        
        self._size_cache: Dict[Tuple[str, int], Tuple[int, int]] = {}
        self._font_cache: Dict[int, ImageFont.FreeTypeFont] = {}
        
        self._precompute(labels)
    
    def _load_fonts(self) -> None:
        for size in self.font_sizes:
            try:
                self._font_cache[size] = ImageFont.truetype(self.font_path, size)
            except OSError:
                self._font_cache[size] = ImageFont.load_default()
    
    def _precompute(self, labels: List[str]) -> None:
        self._load_fonts()
        
        measure_img = Image.new('RGB', (1, 1))
        measure_draw = ImageDraw.Draw(measure_img)
        
        display_labels = set(labels)
        for label in labels:
            if label in self.label_mapping:
                display_labels.add(self.label_mapping[label])
        
        for display_label in display_labels:
            full_text = f"{display_label} {self.confidence_template}"
            
            for size in self.font_sizes:
                font = self._font_cache[size]
                bbox = measure_draw.textbbox((0, 0), full_text, font=font)
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]
                self._size_cache[(display_label, size)] = (width, height)
    
    def get_size(self, display_label: str, font_size: int) -> Tuple[int, int]:
        """O(1) 获取文本尺寸"""
        key = (display_label, font_size)
        if key in self._size_cache:
            return self._size_cache[key]
        
        nearest_size = min(self.font_sizes, key=lambda s: abs(s - font_size))
        fallback_key = (display_label, nearest_size)
        
        if fallback_key in self._size_cache:
            w, h = self._size_cache[fallback_key]
            scale = font_size / nearest_size
            return int(w * scale), int(h * scale)
        
        return (100, 30)
    
    def get_font(self, font_size: int) -> ImageFont.FreeTypeFont:
        """获取缓存的字体对象"""
        if font_size in self._font_cache:
            return self._font_cache[font_size]
        
        try:
            font = ImageFont.truetype(self.font_path, font_size)
        except OSError:
            font = ImageFont.load_default()
        
        self._font_cache[font_size] = font
        return font
