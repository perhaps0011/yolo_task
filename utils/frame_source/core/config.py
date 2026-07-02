#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
摄像头配置
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class CameraConfig:
    """
    摄像头配置
    
    示例：
        # 普通使用
        config = CameraConfig(camera_id=0, width=1920, height=1080, fps=30)
        
        # 高帧率（Windows 需要 MSMF 后端）
        config = CameraConfig(camera_id=0, width=1280, height=720, fps=90, backend="msmf")
    """
    camera_id: int = 0
    
    # 分辨率和帧率
    width: int = 1280
    height: int = 720
    fps: int = 30
    
    # 后端选择
    # - "auto": 自动选择（默认，跨平台兼容）
    # - "msmf": Windows Media Foundation，支持高帧率
    # - "dshow": DirectShow，兼容性好
    # - "v4l2": Linux Video4Linux2
    backend: str = "auto"
    
    # 编码格式（高帧率必须用 MJPG）
    codec: str = "MJPG"
    
    def get_resolution(self) -> Tuple[int, int, int]:
        """返回 (width, height, fps)"""
        return (self.width, self.height, self.fps)
