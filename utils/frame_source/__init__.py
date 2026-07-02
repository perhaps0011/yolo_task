# utils/frame_source/__init__.py
"""
frame_source - 统一帧输入源抽象层

为 YOLO 等目标检测系统提供统一的输入源接口，支持：
- 摄像头（可配置分辨率、帧率、后端）
- 视频文件（支持 seek 跳帧）
- 单张图片
- 图片文件夹

示例：
    from utils.frame_source import create_frame_source, CameraConfig

    # 最简用法
    with create_frame_source("0") as source:
        for frame in source:
            process(frame.image)

    # 高帧率摄像头
    config = CameraConfig(width=1280, height=720, fps=90, backend="msmf")
    with create_frame_source("0", camera_config=config) as source:
        for frame in source:
            print(f"{frame.width}x{frame.height}")
"""

from .core.types import SourceType, FrameInfo, Frame
from .core.types import VIDEO_EXTENSIONS, IMAGE_EXTENSIONS
from .core.config import CameraConfig
from .core.base import FrameSource

from .sources.camera import CameraSource
from .sources.video import VideoSource
from .sources.image import ImageSource, ImageFolderSource

from .factory import create_frame_source


__version__ = "1.0.1"
__author__ = "雨霓同学"

__all__ = [
    # 版本信息
    '__version__',
    '__author__',

    # 核心类型
    'SourceType',
    'FrameInfo',
    'Frame',
    'CameraConfig',
    'FrameSource',

    # 扩展名常量
    'VIDEO_EXTENSIONS',
    'IMAGE_EXTENSIONS',

    # 具体实现
    'CameraSource',
    'VideoSource',
    'ImageSource',
    'ImageFolderSource',

    # 工厂函数（推荐使用）
    'create_frame_source',
]
