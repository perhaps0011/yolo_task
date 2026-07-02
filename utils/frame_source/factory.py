# utils/frame_source/factory.py
"""
工厂函数

自动识别输入源类型，一行代码创建对应的 FrameSource 实例。
"""

from dataclasses import replace
from pathlib import Path
from typing import Optional

from .core.config import CameraConfig
from .core.base import FrameSource
from .core.types import VIDEO_EXTENSIONS, IMAGE_EXTENSIONS
from .sources.camera import CameraSource
from .sources.video import VideoSource
from .sources.image import ImageSource, ImageFolderSource


def create_frame_source(
    source: str,
    camera_config: Optional[CameraConfig] = None,
) -> FrameSource:
    """
    自动创建 FrameSource

    根据输入源字符串自动识别类型，返回对应的 FrameSource 子类实例。
    返回的对象未打开，请配合 with 语句或手动调用 open() 使用。

    Args:
        source: 输入源标识
            - "0", "1", "2" ...  → 摄像头（设备 ID）
            - "video.mp4"        → 视频文件
            - "image.jpg"        → 单张图片
            - "./images/"        → 图片文件夹
        camera_config: 摄像头配置（仅摄像头输入有效）
            - None：使用默认 CameraConfig
            - 提供时：自动以 source 中的 ID 覆盖 camera_id 字段

    Returns:
        FrameSource 子类实例（未 open）

    Raises:
        ValueError: 路径不存在、格式不支持，或无法识别输入源类型

    Examples:
        # 摄像头（默认配置）
        source = create_frame_source("0")

        # 摄像头（自定义高帧率配置）
        config = CameraConfig(width=1280, height=720, fps=90, backend="msmf")
        source = create_frame_source("0", camera_config=config)

        # 视频文件
        source = create_frame_source("test.mp4")

        # 单张图片
        source = create_frame_source("test.jpg")

        # 图片文件夹
        source = create_frame_source("./images")
    """
    # ── 摄像头：纯数字字符串 ──────────────────────────────────
    if source.isdigit():
        camera_id = int(source)
        if camera_config is None:
            config = CameraConfig(camera_id=camera_id)
        else:
            # dataclasses.replace 创建副本，不修改调用方传入的原对象
            config = replace(camera_config, camera_id=camera_id)
        return CameraSource(config)

    # ── 文件/文件夹路径 ───────────────────────────────────────
    path = Path(source)

    # 修复：原代码先判断 is_dir/is_file（不存在时均返回 False），
    # 再判断 not exists，逻辑绕。改为先检查存在性，路径不存在时立刻报错。
    if not path.exists():
        raise ValueError(f"路径不存在: {source}")

    if path.is_dir():
        return ImageFolderSource(source)

    # 到这里一定是文件
    ext = path.suffix.lower()

    if ext in VIDEO_EXTENSIONS:
        return VideoSource(source)

    if ext in IMAGE_EXTENSIONS:
        return ImageSource(source)

    raise ValueError(
        f"不支持的文件格式: '{ext}'\n"
        f"  支持的视频格式: {sorted(VIDEO_EXTENSIONS)}\n"
        f"  支持的图片格式: {sorted(IMAGE_EXTENSIONS)}"
    )
