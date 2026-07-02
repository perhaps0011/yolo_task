# utils/inference/pipeline.py
"""
YOLO 推理流水线

全异步流水线架构：
    ┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
    │ 读帧线程  │─Q1─►│ 推理主线程│─Q2─►│ 绘制线程  │─Q3─►│ 显示线程  │
    └──────────┘     └──────────┘     └──────────┘     └──────────┘

功能：
1. 推理线程完全不等待绘制
2. 美化绘制的开销被完全隔离
3. 最大化推理吞吐量
4. 支持空格键暂停/恢复

v1.1 修复：
- 添加 ready_event 机制，解决 Windows 摄像头初始化慢导致的超时退出问题
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from typing import Any, Callable, Dict, List, Optional, Tuple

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

    @property
    def avg_ms(self) -> float:
        """获取平均耗时（毫秒）"""
        if not self.window:
            return 0.0
        return sum(self.window) / len(self.window)


# ============================================================================
# 流水线控制器
# ============================================================================

class PipelineController:
    """
    流水线控制器 - 管理暂停/恢复

    暂停策略：
    - 读帧线程：继续读取但丢弃（保持摄像头缓冲区清空）
    - 推理线程：处理完当前批次后等待
    - 渲染线程：处理完队列后等待
    - 显示线程：保持最后一帧，继续响应按键
    """

    def __init__(self):
        self._paused = Event()
        self._paused.clear()
        self._lock = Lock()
        self._queues_to_clear: List[Queue] = []

    def register_queue(self, q: Queue):
        """注册需要在恢复时清空的队列"""
        with self._lock:
            self._queues_to_clear.append(q)

    def pause(self):
        """暂停流水线"""
        self._paused.set()

    def resume(self):
        """恢复流水线，并清空所有队列"""
        with self._lock:
            for q in self._queues_to_clear:
                self._clear_queue(q)
        self._paused.clear()

    def toggle(self):
        """切换暂停/恢复状态"""
        if self._paused.is_set():
            self.resume()
        else:
            self.pause()

    def is_paused(self) -> bool:
        """是否暂停"""
        return self._paused.is_set()

    def wait_if_paused(self, check_interval: float = 0.05) -> bool:
        """如果暂停，阻塞等待直到恢复"""
        was_paused = False
        while self._paused.is_set():
            was_paused = True
            time.sleep(check_interval)
        return was_paused

    @staticmethod
    def _clear_queue(q: Queue):
        """清空队列"""
        while True:
            try:
                q.get_nowait()
            except Empty:
                break


# ============================================================================
# 数据类
# ============================================================================

@dataclass
class BatchData:
    """批次数据包"""
    frames: List[np.ndarray]
    batch_id: int
    read_time: float


@dataclass
class RenderData:
    """待绘制数据包"""
    frame: np.ndarray
    result: Any
    fps_info: Tuple[float, float, float]


@dataclass
class PipelineStats:
    """流水线统计信息"""
    inference_fps: float
    loop_fps: float
    read_fps: float
    render_fps: float
    total_frames: int
    valid_frames: int


# ============================================================================
# 异步帧读取器（修复版）
# ============================================================================

class AsyncFrameReader:
    """
    异步帧读取器

    暂停时：继续读取但丢弃帧（保持摄像头缓冲区清空，避免恢复时延迟）

    v1.1 修复：
    - 添加 ready_event：摄像头打开成功后触发
    - 添加 error_message：记录打开失败的错误信息
    - 添加 wait_ready()：等待摄像头就绪
    """

    def __init__(
            self,
            source_path: str,
            batch_size: int,
            queue_size: int = 2,
            camera_config: Optional[CameraConfig] = None,
            controller: Optional[PipelineController] = None,
            open_timeout: float = 30.0  # 新增：摄像头打开超时时间
    ):
        self.source_path = source_path
        self.batch_size = batch_size
        self.camera_config = camera_config
        self.controller = controller
        self.open_timeout = open_timeout

        self.queue: Queue = Queue(maxsize=queue_size)
        self.stop_event = Event()
        self.ready_event = Event()  # 新增：就绪信号
        self.error_message: Optional[str] = None  # 新增：错误信息

        self.thread: Optional[Thread] = None
        self.batch_count = 0
        self.read_fps = FPSCounter()

        if controller:
            controller.register_queue(self.queue)

    def start(self):
        """启动读帧线程"""
        self.stop_event.clear()
        self.ready_event.clear()  # 重置就绪信号
        self.error_message = None
        self.thread = Thread(target=self._read_loop, daemon=True)
        self.thread.start()

    def stop(self):
        """停止读帧线程"""
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2.0)

    def wait_ready(self, timeout: Optional[float] = None) -> bool:
        """
        等待摄像头/视频源就绪

        Args:
            timeout: 超时时间（秒），None 表示使用默认的 open_timeout

        Returns:
            True: 源已就绪
            False: 超时或打开失败
        """
        timeout = timeout if timeout is not None else self.open_timeout
        return self.ready_event.wait(timeout=timeout)

    def is_ready(self) -> bool:
        """检查是否已就绪（非阻塞）"""
        return self.ready_event.is_set()

    def get(self, timeout: float = 1.0) -> Optional[BatchData]:
        """获取一个批次"""
        try:
            return self.queue.get(timeout=timeout)
        except Empty:
            return None

    def _read_loop(self):
        """读帧循环"""
        try:
            with create_frame_source(self.source_path, camera_config=self.camera_config) as source:
                # ★ 关键修复：源打开成功后，设置就绪信号
                print(f"[AsyncFrameReader] 输入源已打开: {self.source_path}")
                self.ready_event.set()

                while not self.stop_event.is_set():
                    t0 = time.perf_counter()

                    frames = []
                    for _ in range(self.batch_size):
                        frame = source.read()
                        if frame is None:
                            break
                        frames.append(frame.image)

                    read_time = (time.perf_counter() - t0) * 1000

                    if not frames:
                        try:
                            self.queue.put(None, timeout=1.0)
                        except Full:
                            pass
                        break

                    # 暂停时：丢弃帧，继续读取（保持摄像头缓冲区清空）
                    if self.controller and self.controller.is_paused():
                        continue

                    per_frame_time = read_time / len(frames)
                    self.read_fps.update(per_frame_time)

                    batch_data = BatchData(
                        frames=frames,
                        batch_id=self.batch_count,
                        read_time=read_time
                    )
                    self.batch_count += 1

                    try:
                        self.queue.put(batch_data, timeout=1.0)
                    except Full:
                        if self.stop_event.is_set():
                            break

        except Exception as e:
            # 打开失败，记录错误信息
            self.error_message = str(e)
            print(f"[AsyncFrameReader] 打开失败: {e}")
            # 即使失败也要设置信号，避免主线程永久等待
            self.ready_event.set()
            # 通知主循环结束
            try:
                self.queue.put(None, timeout=1.0)
            except Full:
                pass


# ============================================================================
# 异步渲染器
# ============================================================================

class AsyncRenderer:
    """
    异步绘制器

    暂停时：处理完队列后等待
    """

    def __init__(
            self,
            visualizer: Optional[Any],
            beautify: bool,
            use_chinese: bool,
            show_fps: bool = True,
            label_names: Optional[List[str]] = None,
            color_mapping: Optional[Dict[str, Tuple[int, int, int]]] = None,
            input_queue_size: int = 8,
            output_queue_size: int = 2,
            controller: Optional[PipelineController] = None
    ):
        self.visualizer = visualizer
        self.beautify = beautify
        self.use_chinese = use_chinese
        self.show_fps = show_fps
        self.label_names = label_names
        self.color_mapping = color_mapping
        self.controller = controller

        self.input_queue: Queue = Queue(maxsize=input_queue_size)
        self.output_queue: Queue = Queue(maxsize=output_queue_size)
        self.running = False
        self.thread: Optional[Thread] = None
        self.render_fps = FPSCounter()

        if controller:
            controller.register_queue(self.input_queue)
            controller.register_queue(self.output_queue)

    def start(self):
        """启动渲染线程"""
        self.running = True
        self.thread = Thread(target=self._render_loop, daemon=True)
        self.thread.start()

    def stop(self):
        """停止渲染线程"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)

    def put(self, data: RenderData) -> bool:
        """提交渲染任务"""
        try:
            self.input_queue.put_nowait(data)
            return True
        except Full:
            return False

    def get_frame(self) -> Optional[np.ndarray]:
        """获取渲染后的帧"""
        try:
            return self.output_queue.get_nowait()
        except Empty:
            return None

    def _render_loop(self):
        """渲染循环"""
        while self.running:
            # 暂停时等待
            if self.controller:
                self.controller.wait_if_paused()

            try:
                data: RenderData = self.input_queue.get(timeout=0.1)
            except Empty:
                continue

            t0 = time.perf_counter()

            # 获取标签名（优先使用配置，否则从结果获取）
            label_names = self.label_names

            if self.beautify and self.visualizer:
                boxes = data.result.boxes
                if len(boxes) > 0:
                    # 获取标签
                    if label_names is None:
                        # 从模型获取
                        names = data.result.names if hasattr(data.result, 'names') else {}
                        labels = [names.get(int(c), f"class_{int(c)}") for c in boxes.cls.cpu().numpy()]
                    else:
                        labels = [label_names[int(c)] if int(c) < len(label_names) else f"class_{int(c)}"
                                  for c in boxes.cls.cpu().numpy()]

                    # 构建检测结果
                    from visualization import BeautifyVisualizer
                    detections = BeautifyVisualizer.from_yolo_results(
                        boxes=boxes.xyxy.cpu().numpy(),
                        confidences=boxes.conf.cpu().numpy(),
                        labels=labels,
                        color_mapping=self.color_mapping
                    )
                    annotated = self.visualizer.draw(
                        data.frame,
                        detections,
                        use_label_mapping=self.use_chinese
                    )
                else:
                    annotated = data.frame.copy()
            else:
                annotated = data.result.plot()

            # 绘制 FPS 信息
            if self.show_fps:
                inf_fps, loop_fps, read_fps = data.fps_info
                self._draw_fps(annotated, inf_fps, loop_fps, read_fps)

            render_time = (time.perf_counter() - t0) * 1000
            self.render_fps.update(render_time)

            try:
                self.output_queue.put_nowait(annotated)
            except Full:
                pass

    def _draw_fps(self, frame: np.ndarray, inf_fps: float, loop_fps: float, read_fps: float):
        """绘制 FPS 信息"""
        y = 30
        cv2.putText(frame, f"Inference: {inf_fps:.1f} FPS",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y += 30
        cv2.putText(frame, f"Loop: {loop_fps:.1f} FPS",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if read_fps > 0:
            y += 30
            cv2.putText(frame, f"Read: {read_fps:.1f} FPS",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
        y += 30
        cv2.putText(frame, f"Render: {self.render_fps.fps:.1f} FPS",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

        # 显示暂停状态
        if self.controller and self.controller.is_paused():
            cv2.putText(frame, "PAUSED (Space to resume)",
                        (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 255), 2)


# ============================================================================
# 异步显示器
# ============================================================================

class AsyncDisplay:
    """
    异步显示器

    暂停时：保持显示最后一帧，继续响应按键
    """

    def __init__(
            self,
            window_name: str = "YOLO",
            queue_size: int = 2,
            controller: Optional[PipelineController] = None
    ):
        self.window_name = window_name
        self.controller = controller
        self.queue: Queue = Queue(maxsize=queue_size)
        self.running = False
        self.thread: Optional[Thread] = None
        self.display_fps = FPSCounter()
        self.last_frame: Optional[np.ndarray] = None
        self.key_pressed = -1
        self._key_lock = Lock()

    def start(self):
        """启动显示线程"""
        self.running = True
        self.thread = Thread(target=self._display_loop, daemon=True)
        self.thread.start()

    def stop(self):
        """停止显示线程"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        cv2.destroyWindow(self.window_name)

    def put(self, frame: np.ndarray) -> bool:
        """提交显示帧"""
        try:
            self.queue.put_nowait(frame)
            return True
        except Full:
            return False

    def get_key(self) -> int:
        """获取最近按下的键"""
        with self._key_lock:
            key = self.key_pressed
            self.key_pressed = -1
            return key

    def _display_loop(self):
        """显示循环"""
        while self.running:
            frame_to_show = None

            try:
                frame_to_show = self.queue.get(timeout=0.05)
                self.last_frame = frame_to_show
            except Empty:
                # 队列空时，暂停状态下显示最后一帧
                if self.controller and self.controller.is_paused() and self.last_frame is not None:
                    frame_to_show = self._add_pause_overlay(self.last_frame.copy())

            if frame_to_show is not None:
                t0 = time.perf_counter()
                cv2.imshow(self.window_name, frame_to_show)
                self.display_fps.update((time.perf_counter() - t0) * 1000)

            # 始终处理按键
            key = cv2.pollKey() & 0xFF
            if key != 255:
                with self._key_lock:
                    self.key_pressed = key

    def _add_pause_overlay(self, frame: np.ndarray) -> np.ndarray:
        """添加暂停覆盖层"""
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

        # 居中显示暂停文字
        text = "PAUSED"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 2
        thickness = 3
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        x = (frame.shape[1] - text_size[0]) // 2
        y = (frame.shape[0] + text_size[1]) // 2
        cv2.putText(frame, text, (x, y), font, font_scale, (255, 255, 255), thickness)

        # 提示文字
        hint = "Press SPACE to resume"
        hint_size = cv2.getTextSize(hint, font, 0.7, 2)[0]
        cv2.putText(frame, hint, ((frame.shape[1] - hint_size[0]) // 2, y + 50),
                    font, 0.7, (200, 200, 200), 2)

        return frame


# ============================================================================
# 显示桥接器
# ============================================================================

class DisplayBridge:
    """连接 Renderer 输出到 Display 输入"""

    def __init__(
            self,
            renderer: AsyncRenderer,
            display: AsyncDisplay,
            controller: Optional[PipelineController] = None
    ):
        self.renderer = renderer
        self.display = display
        self.controller = controller
        self.running = False
        self.thread: Optional[Thread] = None

    def start(self):
        """启动桥接线程"""
        self.running = True
        self.thread = Thread(target=self._bridge_loop, daemon=True)
        self.thread.start()

    def stop(self):
        """停止桥接线程"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)

    def _bridge_loop(self):
        """桥接循环"""
        while self.running:
            # 暂停时不传输
            if self.controller and self.controller.is_paused():
                time.sleep(0.01)
                continue

            frame = self.renderer.get_frame()
            if frame is not None:
                self.display.put(frame)
            else:
                time.sleep(0.001)


# ============================================================================
# YOLO 流水线（修复版）
# ============================================================================

class YOLOPipeline:
    """
    YOLO 推理流水线

    全异步架构，最大化推理吞吐量。

    v1.1 修复：
    - 启动时等待摄像头就绪，避免初始化慢导致的超时退出

    Args:
        model: YOLO 模型实例
        source: 输入源（摄像头ID或视频路径）
        batch_size: 批次大小
        warmup_frames: 预热帧数
        show: 是否显示画面
        window_name: 窗口名称
        beautify: 是否美化可视化
        use_chinese: 是否使用中文标签
        show_fps: 是否显示 FPS
        camera_config: 摄像头配置
        label_names: 标签名列表（None 则从模型获取）
        label_mapping: 标签中文映射
        color_mapping: 标签颜色映射
        reader_queue_size: 读帧队列大小
        renderer_input_queue_size: 渲染输入队列大小
        renderer_output_queue_size: 渲染输出队列大小
        display_queue_size: 显示队列大小
        on_frame: 每帧回调函数
        on_stats: 统计回调函数
        source_open_timeout: 输入源打开超时时间（秒）

    Example:
        >>> from ultralytics import YOLO
        >>> model = YOLO("best.pt")
        >>> pipeline = YOLOPipeline(
        ...     model=model,
        ...     source="0",
        ...     batch_size=4,
        ...     show=True,
        ...     beautify=True
        ... )
        >>> pipeline.run(predict_kwargs={"conf": 0.5, "iou": 0.45})
    """

    def __init__(
            self,
            model: Any,
            source: str = "0",
            batch_size: int = 1,
            warmup_frames: int = 30,
            show: bool = True,
            window_name: str = "YOLO Pipeline",
            beautify: bool = True,
            use_chinese: bool = True,
            show_fps: bool = True,
            camera_config: Optional[CameraConfig] = None,
            label_names: Optional[List[str]] = None,
            label_mapping: Optional[Dict[str, str]] = None,
            color_mapping: Optional[Dict[str, Tuple[int, int, int]]] = None,
            reader_queue_size: int = 2,
            renderer_input_queue_size: int = 8,
            renderer_output_queue_size: int = 2,
            display_queue_size: int = 2,
            on_frame: Optional[Callable] = None,
            on_stats: Optional[Callable] = None,
            source_open_timeout: float = 30.0,  # 新增：源打开超时时间
    ):
        self.model = model
        self.source = source
        self.batch_size = batch_size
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
        self.source_open_timeout = source_open_timeout

        # 队列配置
        self.reader_queue_size = reader_queue_size
        self.renderer_input_queue_size = renderer_input_queue_size
        self.renderer_output_queue_size = renderer_output_queue_size
        self.display_queue_size = display_queue_size

        # 回调
        self.on_frame = on_frame
        self.on_stats = on_stats

        # 状态
        self._controller: Optional[PipelineController] = None
        self._running = False

    def run(self, predict_kwargs: Optional[Dict[str, Any]] = None) -> PipelineStats:
        """
        运行流水线（阻塞）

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

        # 创建可视化器
        visualizer = None
        if self.show and self.beautify:
            try:
                from visualization import BeautifyVisualizer

                # 获取标签名（应该由外部传入，避免访问 model.names 触发重载）
                labels = self.label_names if self.label_names else []

                visualizer = BeautifyVisualizer(
                    labels=labels,
                    label_mapping=self.label_mapping,
                    color_mapping=self.color_mapping
                )
            except ImportError:
                visualizer = None

        # 创建控制器
        self._controller = PipelineController() if self.show else None

        # FPS 计数器
        inf_fps = FPSCounter()
        loop_fps = FPSCounter()

        # 统计
        total_frames = 0
        valid_frames = 0
        loop_start = time.perf_counter()

        # 创建流水线组件
        reader = AsyncFrameReader(
            self.source,
            batch_size=self.batch_size,
            queue_size=self.reader_queue_size,
            camera_config=self.camera_config,
            controller=self._controller,
            open_timeout=self.source_open_timeout  # 传递超时配置
        )

        display = AsyncDisplay(
            window_name=self.window_name,
            queue_size=self.display_queue_size,
            controller=self._controller
        ) if self.show else None

        renderer = AsyncRenderer(
            visualizer=visualizer,
            beautify=self.beautify,
            use_chinese=self.use_chinese,
            show_fps=self.show_fps,
            label_names=self.label_names,
            color_mapping=self.color_mapping,
            input_queue_size=self.renderer_input_queue_size,
            output_queue_size=self.renderer_output_queue_size,
            controller=self._controller
        ) if self.show else None

        bridge = DisplayBridge(renderer, display, self._controller) if (renderer and display) else None

        # 启动读帧器
        self._running = True
        reader.start()

        # ★ 关键修复：等待输入源就绪
        print(f"[Pipeline] 正在打开输入源: {self.source} ...")
        if not reader.wait_ready(timeout=self.source_open_timeout):
            print(f"[Pipeline] 错误：输入源打开超时（{self.source_open_timeout}秒）")
            reader.stop()
            return PipelineStats(0, 0, 0, 0, 0, 0)

        # 检查是否打开失败
        if reader.error_message:
            print(f"[Pipeline] 错误：输入源打开失败 - {reader.error_message}")
            reader.stop()
            return PipelineStats(0, 0, 0, 0, 0, 0)

        print(f"[Pipeline] 输入源就绪")

        # 启动其他组件
        if renderer:
            renderer.start()
        if display:
            display.start()
        if bridge:
            bridge.start()

        try:
            while self._running:
                # 检查按键
                if display:
                    key = display.get_key()
                    if key == ord(' '):
                        self._controller.toggle()
                        status = "Paused" if self._controller.is_paused() else "Resumed"
                        print(f"[Pipeline] {status}")
                    elif key in (ord('q'), ord('Q'), 27):  # Q or ESC
                        print("[Pipeline] Exit requested")
                        break

                # 暂停时等待
                if self._controller and self._controller.is_paused():
                    time.sleep(0.05)
                    continue

                # 获取批次（源已就绪后，使用短超时即可）
                batch_data = reader.get(timeout=2.0)
                if batch_data is None:
                    break

                # 推理
                t_predict = time.perf_counter()
                results = self.model.predict(batch_data.frames, **predict_kwargs)
                predict_time = (time.perf_counter() - t_predict) * 1000

                # 处理每帧结果
                for i, (frame, result) in enumerate(zip(batch_data.frames, results)):
                    total_frames += 1

                    # 预热期不计入统计
                    if total_frames > self.warmup_frames:
                        valid_frames += 1
                        inf_fps.update(result.speed['inference'])

                    # 回调
                    if self.on_frame:
                        self.on_frame(frame, result)

                    # 提交渲染
                    if self.show and renderer:
                        render_data = RenderData(
                            frame=frame,
                            result=result,
                            fps_info=(inf_fps.fps, loop_fps.fps, reader.read_fps.fps)
                        )
                        renderer.put(render_data)

                    # 更新循环 FPS
                    loop_time = (time.perf_counter() - loop_start) * 1000
                    if total_frames > self.warmup_frames:
                        loop_fps.update(loop_time)
                    loop_start = time.perf_counter()

        finally:
            self._running = False
            reader.stop()
            if bridge:
                bridge.stop()
            if renderer:
                renderer.stop()
            if display:
                display.stop()

        # 生成统计
        stats = PipelineStats(
            inference_fps=inf_fps.fps,
            loop_fps=loop_fps.fps,
            read_fps=reader.read_fps.fps,
            render_fps=renderer.render_fps.fps if renderer else 0,
            total_frames=total_frames,
            valid_frames=valid_frames
        )

        # 统计回调
        if self.on_stats:
            self.on_stats(stats)

        return stats

    def pause(self):
        """暂停流水线"""
        if self._controller:
            self._controller.pause()

    def resume(self):
        """恢复流水线"""
        if self._controller:
            self._controller.resume()

    def stop(self):
        """停止流水线"""
        self._running = False

    @property
    def is_paused(self) -> bool:
        """是否暂停"""
        return self._controller.is_paused() if self._controller else False

    @property
    def is_running(self) -> bool:
        """是否运行中"""
        return self._running


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("YOLOPipeline 演示 (v1.1 - 修复摄像头初始化超时)")
    print("=" * 80)
    print("\n注意：实际运行需要安装 ultralytics 和准备模型文件")
    print("\n用法示例：")
    print("""
    from ultralytics import YOLO
    from utils.inference.pipeline import YOLOPipeline

    # 加载模型
    model = YOLO("best.pt")

    # 创建流水线
    pipeline = YOLOPipeline(
        model=model,
        source="0",
        batch_size=4,
        show=True,
        beautify=True,
        use_chinese=True,
        source_open_timeout=30.0  # 摄像头打开超时时间
    )

    # 运行
    stats = pipeline.run(predict_kwargs={
        "conf": 0.5,
        "iou": 0.45,
        "half": True
    })

    print(f"推理 FPS: {stats.inference_fps:.1f}")
    print(f"总帧数: {stats.total_frames}")
    """)