# utils/frame_source/sources/camera.py
"""
摄像头输入源
"""

import os
import time
from typing import Optional

import cv2

from ..core.types import SourceType, FrameInfo, Frame
from ..core.config import CameraConfig
from ..core.base import FrameSource, logger


class CameraSource(FrameSource):
    """
    摄像头输入源

    支持指定分辨率、帧率、后端。

    示例：
        # 普通使用（默认配置）
        config = CameraConfig(camera_id=0, width=1920, height=1080, fps=30)
        with CameraSource(config) as cam:
            for frame in cam:
                process(frame.image)

        # 高帧率（Windows MSMF 后端）
        config = CameraConfig(camera_id=0, width=1280, height=720, fps=90, backend="msmf")
        with CameraSource(config) as cam:
            for frame in cam:
                process(frame.image)
    """

    def __init__(self, config: CameraConfig):
        super().__init__(str(config.camera_id))
        self.config = config
        self._cap: Optional[cv2.VideoCapture] = None
        self._width = 0
        self._height = 0
        self._fps = 0.0

    def open(self) -> bool:
        """打开摄像头"""

        # MSMF 后端必须在创建 VideoCapture 之前设置此环境变量
        # 绕过 MSMF 自动插入的硬件色彩转换滤镜（HW Transforms）
        # 该滤镜会导致帧率下降约 20~30%，且必须在初始化前设置才生效
        if self.config.backend == "msmf":
            os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

        backend = self._get_backend()
        self._cap = cv2.VideoCapture(self.config.camera_id, backend)

        if not self._cap.isOpened():
            logger.error(f"无法打开摄像头 {self.config.camera_id}")
            return False

        # ── 参数设置顺序：宽高 → FOURCC → FPS ────────────────
        # 修复：原代码顺序为 FOURCC → 宽高 → FPS，在 MSMF 下会导致
        # 驱动重新协商格式时覆盖 FOURCC 设置，高帧率完全失效。
        # 正确顺序：
        #   1. 先设分辨率：驱动据此筛选可用的媒体类型列表
        #   2. 再设 FOURCC：从上一步的列表中选择编码格式（MJPG）
        #   3. 最后设 FPS：格式锁定后才约束帧率
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.config.codec))
        self._cap.set(cv2.CAP_PROP_FPS, self.config.fps)

        # ── 触发格式协商（必须）────────────────────────────────
        # 修复：原代码缺少此步骤。
        # MSMF/DSHOW 后端是懒初始化的：set() 只是登记意图，
        # 驱动在第一次 read() 时才真正与摄像头硬件协商并锁定格式。
        # 没有这一次 read()，下面的 get() 读回的是"请求值"而非"实际值"。
        ret, _ = self._cap.read()
        if not ret:
            logger.warning("格式协商触发帧读取失败，实际参数可能不准确")

        # ── 读回实际生效的参数 ────────────────────────────────
        self._width  = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._fps    = self._cap.get(cv2.CAP_PROP_FPS)

        # ── 验证参数是否符合预期 ──────────────────────────────
        if self._width != self.config.width or self._height != self.config.height:
            logger.warning(
                f"分辨率未完全生效："
                f"期望 {self.config.width}x{self.config.height}，"
                f"实际 {self._width}x{self._height}"
            )
        if self._fps < self.config.fps * 0.9:  # 允许 10% 误差
            logger.warning(
                f"帧率未完全生效："
                f"期望 {self.config.fps}fps，"
                f"实际标称 {self._fps:.1f}fps"
            )

        logger.info(f"摄像头已打开 (backend={self.config.backend}, codec={self.config.codec})")
        logger.info(f"  目标: {self.config.width}x{self.config.height} @ {self.config.fps}fps")
        logger.info(f"  实际: {self._width}x{self._height} @ {self._fps:.1f}fps")

        return True

    def _get_backend(self) -> int:
        """将配置字符串映射为 OpenCV 后端常量"""
        backends = {
            "msmf":  cv2.CAP_MSMF,
            "dshow": cv2.CAP_DSHOW,
            "v4l2":  cv2.CAP_V4L2,
            "auto":  cv2.CAP_ANY,
        }
        backend = backends.get(self.config.backend, cv2.CAP_ANY)
        if backend == cv2.CAP_ANY and self.config.backend != "auto":
            logger.warning(f"未知后端 '{self.config.backend}'，已回退到 auto")
        return backend

    def read(self) -> Optional[Frame]:
        """读取一帧"""
        if self._cap is None:
            return None

        ret, image = self._cap.read()
        if not ret:
            return None

        info = FrameInfo(
            width=self._width,
            height=self._height,
            source_type=SourceType.CAMERA,
            source_path=self.source_path,
            frame_index=self._frame_index,
            timestamp=time.time() - self._start_time,
            fps=self._fps,
            # 摄像头无真实文件名，统一使用设备标识符格式
            filename=f"camera:{self.config.camera_id}",
        )

        self._frame_index += 1
        return Frame(image=image, info=info)

    def close(self):
        """释放摄像头资源"""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("摄像头已关闭")

    def get_source_type(self) -> SourceType:
        return SourceType.CAMERA
