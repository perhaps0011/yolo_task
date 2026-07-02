# utils/inference/pipeline_v0.py
"""
YOLO 推理流水线 (简化版)

同步顺序执行架构：
    读帧 → 推理 → 绘制 → 显示 → 循环

特点：
1. 无多线程，无队列，纯顺序执行
2. 保留美化绘制功能
3. 代码简单易懂，适合初学者
4. 支持空格暂停、Q/ESC退出
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from utils.frame_source import CameraConfig, create_frame_source


# ============================================================================
# FPS 计算器
# ============================================================================

class FPSCounter:
    """滑动窗口 FPS 计算器"""

    def __init__(self, window_size: int = 30):
        self.window: deque = deque(maxlen=window_size)

    def update(self, ms: float):
        """更新耗时（毫秒）"""
        self.window.append(ms)

    @property
    def fps(self) -> float:
        """获取当前 FPS"""
        if not self.window:
            return 0.0
        avg_ms = sum(self.window) / len(self.window)
        return 1000.0 / avg_ms if avg_ms > 0 else 0.0


# ============================================================================
# 统计数据
# ============================================================================

@dataclass
class PipelineStats:
    """流水线统计信息"""
    inference_fps: float
    loop_fps: float
    total_frames: int
    valid_frames: int


# ============================================================================
# 简化版流水线
# ============================================================================

class YOLOPipelineV0:
    """
    YOLO 推理流水线（简化同步版）

    流程：读帧 → 推理 → 绘制 → 显示 → 循环

    Example:
        >>> from ultralytics import YOLO
        >>> model = YOLO("best.pt")
        >>> pipeline = YOLOPipelineV0(model, source="0", show=True)
        >>> stats = pipeline.run(predict_kwargs={"conf": 0.5})
    """

    def __init__(
            self,
            model: Any,
            source: str = "0",
            warmup_frames: int = 30,
            show: bool = True,
            window_name: str = "YOLO Pipeline V0",
            beautify: bool = True,
            use_chinese: bool = True,
            show_fps: bool = True,
            camera_config: Optional[CameraConfig] = None,
            label_names: Optional[List[str]] = None,
            label_mapping: Optional[Dict[str, str]] = None,
            color_mapping: Optional[Dict[str, Tuple[int, int, int]]] = None,
    ):
        """
        Args:
            model: YOLO 模型实例
            source: 输入源（摄像头ID 或 视频路径）
            warmup_frames: 预热帧数（不计入统计）
            show: 是否显示画面
            window_name: 窗口名称
            beautify: 是否使用美化可视化
            use_chinese: 是否使用中文标签
            show_fps: 是否显示 FPS
            camera_config: 摄像头配置
            label_names: 类别名列表
            label_mapping: 标签映射（英文→中文）
            color_mapping: 颜色映射
        """
        self.model = model
        self.source = source
        self.warmup_frames = warmup_frames
        self.show = show
        self.window_name = window_name
        self.beautify = beautify
        self.use_chinese = use_chinese
        self.show_fps = show_fps
        self.camera_config = camera_config
        self.label_names = label_names
        self.label_mapping = label_mapping
        self.color_mapping = color_mapping

        # 可视化器（延迟初始化）
        self._visualizer = None

    def run(self, predict_kwargs: Optional[Dict[str, Any]] = None) -> PipelineStats:
        """
        运行流水线

        Args:
            predict_kwargs: 传递给 model.predict() 的参数

        Returns:
            流水线统计信息

        Controls:
            Space: 暂停/恢复
            Q/ESC: 退出
        """
        predict_kwargs = predict_kwargs or {}
        predict_kwargs.setdefault("verbose", False)

        # 初始化可视化器
        visualizer = self._create_visualizer() if self.beautify else None

        # FPS 计数器
        inf_fps = FPSCounter()
        loop_fps = FPSCounter()

        # 统计
        total_frames = 0
        valid_frames = 0
        paused = False

        # 创建窗口
        if self.show:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        print(f"[Pipeline] 启动")
        print(f"[Pipeline] 输入源: {self.source}")
        print(f"[Pipeline] 控制键: Space=暂停/恢复, Q/ESC=退出")

        # 打开视频源
        with create_frame_source(self.source, camera_config=self.camera_config) as source:
            last_frame = None  # 暂停时显示的帧

            while True:
                loop_start = time.perf_counter()

                # ============================================================
                # 1. 检查按键
                # ============================================================
                if self.show:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord(' '):
                        paused = not paused
                        print(f"[Pipeline] {'暂停' if paused else '恢复'}")
                    elif key in (ord('q'), ord('Q'), 27):
                        print("[Pipeline] 退出")
                        break

                # ============================================================
                # 2. 暂停处理
                # ============================================================
                if paused:
                    # 暂停时：显示最后一帧，继续检查按键
                    if last_frame is not None and self.show:
                        cv2.imshow(self.window_name, last_frame)
                    time.sleep(0.03)  # 避免 CPU 空转
                    continue

                # ============================================================
                # 3. 读帧
                # ============================================================
                frame_data = source.read()
                if frame_data is None:
                    print("[Pipeline] 视频结束")
                    break
                frame = frame_data.image

                # ============================================================
                # 4. 推理
                # ============================================================
                results = self.model.predict(frame, **predict_kwargs)
                result = results[0]

                # ============================================================
                # 5. 统计
                # ============================================================
                total_frames += 1
                if total_frames > self.warmup_frames:
                    valid_frames += 1
                    inf_fps.update(result.speed['inference'])

                # ============================================================
                # 6. 绘制
                # ============================================================
                if self.show:
                    display_frame = self._render_frame(
                        frame, result, visualizer,
                        inf_fps.fps, loop_fps.fps
                    )
                    last_frame = display_frame

                    # ========================================================
                    # 7. 显示
                    # ========================================================
                    cv2.imshow(self.window_name, display_frame)

                # ============================================================
                # 8. 更新循环 FPS
                # ============================================================
                loop_time = (time.perf_counter() - loop_start) * 1000
                if total_frames > self.warmup_frames:
                    loop_fps.update(loop_time)

        # 清理
        if self.show:
            cv2.destroyWindow(self.window_name)

        # 返回统计
        return PipelineStats(
            inference_fps=inf_fps.fps,
            loop_fps=loop_fps.fps,
            total_frames=total_frames,
            valid_frames=valid_frames
        )

    def _create_visualizer(self):
        """创建美化可视化器"""
        try:
            from visualization import BeautifyVisualizer
            return BeautifyVisualizer(
                labels=self.label_names or [],
                label_mapping=self.label_mapping,
                color_mapping=self.color_mapping
            )
        except ImportError:
            print("[Pipeline] 警告: 无法导入 BeautifyVisualizer，使用默认绘制")
            return None

    def _render_frame(
            self,
            frame: np.ndarray,
            result: Any,
            visualizer: Any,
            inf_fps: float,
            loop_fps: float
    ) -> np.ndarray:
        """
        绘制单帧

        Args:
            frame: 原始帧
            result: YOLO 推理结果
            visualizer: 可视化器
            inf_fps: 推理 FPS
            loop_fps: 循环 FPS

        Returns:
            绘制后的帧
        """
        # 使用美化可视化器
        if visualizer is not None:
            # 从 YOLO 结果提取数据
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)

            # 获取标签名
            names = result.names  # {0: 'person', 1: 'car', ...}
            labels = [names[cid] for cid in class_ids]

            # 转换为 Detection 列表
            detections = visualizer.from_yolo_results(
                boxes=boxes,
                confidences=confidences,
                labels=labels,
                color_mapping=self.color_mapping
            )

            # 绘制
            display_frame = visualizer.draw(
                frame.copy(),
                detections,
                use_label_mapping=self.use_chinese
            )
        else:
            # 使用 YOLO 自带的绘制
            display_frame = result.plot()

        # 绘制 FPS 信息
        if self.show_fps:
            fps_text = f"Infer: {inf_fps:.1f} | Loop: {loop_fps:.1f}"
            cv2.putText(
                display_frame, fps_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )

        return display_frame


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("YOLOPipelineV0 - 简化同步版流水线")
    print("=" * 60)
    print("""
用法示例：

    from ultralytics import YOLO
    from pipeline_v0 import YOLOPipelineV0

    # 加载模型
    model = YOLO("best.pt")

    # 创建流水线
    pipeline = YOLOPipelineV0(
        model=model,
        source="0",           # 摄像头
        show=True,            # 显示画面
        beautify=True,        # 美化绘制
        use_chinese=True      # 中文标签
    )

    # 运行
    stats = pipeline.run(predict_kwargs={
        "conf": 0.5,
        "iou": 0.45
    })

    # 输出结果
    print(f"推理 FPS: {stats.inference_fps:.1f}")
    print(f"循环 FPS: {stats.loop_fps:.1f}")
    print(f"总帧数: {stats.total_frames}")
    """)