#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
核心数据类型
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple, Set

import numpy as np


class SourceType(Enum):
    """输入源类型"""
    CAMERA = "camera"
    VIDEO = "video"
    IMAGE = "image"
    IMAGE_FOLDER = "image_folder"


# 统一的扩展名常量
VIDEO_EXTENSIONS: Set[str] = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}
IMAGE_EXTENSIONS: Set[str] = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


@dataclass
class FrameInfo:
    """
    帧元数据
    
    所有输入源都返回 width/height，供下游计算字体大小等
    """
    # 图像尺寸（所有源都有）
    width: int
    height: int
    
    # 源信息
    source_type: SourceType
    source_path: str
    
    # 序列信息
    frame_index: int = 0
    total_frames: Optional[int] = None
    
    # 时间信息（摄像头/视频）
    timestamp: float = 0.0
    fps: Optional[float] = None
    
    # 文件名（所有源都填充）
    filename: Optional[str] = None
    
    @property
    def resolution(self) -> Tuple[int, int]:
        """分辨率 (width, height)"""
        return (self.width, self.height)


@dataclass
class Frame:
    """
    帧数据
    
    统一的返回类型
    """
    image: np.ndarray   # BGR 图像
    info: FrameInfo     # 元数据
    
    @property
    def resolution(self) -> Tuple[int, int]:
        return self.info.resolution
    
    @property 
    def width(self) -> int:
        return self.info.width
    
    @property
    def height(self) -> int:
        return self.info.height
