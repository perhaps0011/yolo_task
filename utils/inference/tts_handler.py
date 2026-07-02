#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :tts_handler.py
# @Time      :2025/01/22
# @Author    :雨霓同学
# @Project   :yolo_server
# @Function  :异步 TTS 处理器 - 集成到 YOLO 流水线
"""
异步 TTS 处理器

特点：
1. 独立线程处理 TTS，不阻塞推理流水线
2. 支持违规持续时间检测和冷却间隔
3. 可配置的检测类别和提示文本
4. 线程安全的状态管理

使用方式：
    # 方式 1：作为 on_frame 回调
    handler = TTSHandler(enable=True, duration=2.0, interval=5.0)
    handler.start()
    pipeline = YOLOPipeline(..., on_frame=handler.process_frame)

    # 方式 2：直接集成到 InferService
    参见下方的集成示例
"""

from __future__ import annotations

import time
import logging
from dataclasses import dataclass, field
from queue import Queue, Empty, Full
from threading import Thread, Event, Lock
from typing import Any, Dict, List, Optional, Set

import numpy as np

# TTS 引擎（延迟导入，避免未安装时报错）
try:
    import pyttsx3

    TTS_AVAILABLE = True
except ImportError:
    pyttsx3 = None
    TTS_AVAILABLE = False


# ============================================================================
# 配置数据类
# ============================================================================

@dataclass
class TTSConfig:
    """TTS 配置"""
    enable: bool = False  # 是否启用 TTS
    duration: float = 2.0  # 违规持续多少秒后触发提醒
    interval: float = 5.0  # 两次提醒之间的最小冷却时间
    text: str = "警告：检测到人员未佩戴安全帽，请立即佩戴！"  # 提示文本
    rate: int = 150  # 语速（单词/分钟）
    volume: float = 1.0  # 音量 (0.0 - 1.0)

    # 检测类别配置（根据你的模型调整）
    person_class_id: int = 2  # "人" 的类别 ID
    head_class_id: int = 0  # "裸头/未戴帽" 的类别 ID
    helmet_class_id: int = 4  # "已戴安全帽" 的类别 ID（可选）

    # 高级配置
    queue_size: int = 10  # TTS 请求队列大小
    use_chinese_voice: bool = True  # 优先使用中文语音


@dataclass
class TTSState:
    """TTS 状态（线程安全）"""
    last_tts_time: Optional[float] = None  # 上次播报时间
    violation_start_time: Optional[float] = None  # 违规开始时间
    _lock: Lock = field(default_factory=Lock)

    def set_violation_start(self, now: float):
        """设置违规开始时间（仅当未设置时）"""
        with self._lock:
            if self.violation_start_time is None:
                self.violation_start_time = now

    def get_violation_start(self) -> Optional[float]:
        """获取违规开始时间"""
        with self._lock:
            return self.violation_start_time

    def get_violation_duration(self, now: float) -> float:
        """获取违规持续时间"""
        with self._lock:
            if self.violation_start_time is None:
                return 0.0
            return now - self.violation_start_time

    def clear_violation(self):
        """清除违规状态"""
        with self._lock:
            self.violation_start_time = None

    def is_in_cooldown(self, now: float, interval: float) -> bool:
        """检查是否在冷却期内"""
        with self._lock:
            if self.last_tts_time is None:
                return False
            return (now - self.last_tts_time) < interval

    def record_trigger(self, now: float):
        """记录触发时间，并清除违规开始时间"""
        with self._lock:
            self.last_tts_time = now
            self.violation_start_time = None


# ============================================================================
# 异步 TTS 处理器
# ============================================================================

class TTSHandler:
    """
    异步 TTS 处理器

    设计原则：
    1. TTS 播报在独立线程中执行，不阻塞主推理循环
    2. 使用队列解耦检测逻辑和播报逻辑
    3. 支持违规持续检测和冷却间隔

    Example:
        >>> config = TTSConfig(enable=True, duration=2.0, interval=5.0)
        >>> handler = TTSHandler(config)
        >>> handler.start()
        >>>
        >>> # 作为 on_frame 回调
        >>> pipeline = YOLOPipeline(
        ...     model=model,
        ...     on_frame=handler.process_frame
        ... )
        >>> pipeline.run()
        >>>
        >>> handler.stop()
    """

    def __init__(
            self,
            config: Optional[TTSConfig] = None,
            # 或者直接传参数
            enable: bool = False,
            duration: float = 2.0,
            interval: float = 5.0,
            text: str = "警告：检测到人员未佩戴安全帽，请立即佩戴！",
            logger: Optional[logging.Logger] = None
    ):
        """
        Args:
            config: TTS 配置对象（优先使用）
            enable: 是否启用
            duration: 违规持续时间阈值
            interval: 冷却间隔
            text: 提示文本
            logger: 日志记录器
        """
        # 配置
        if config is not None:
            self.config = config
        else:
            self.config = TTSConfig(
                enable=enable,
                duration=duration,
                interval=interval,
                text=text
            )

        self.logger = logger or logging.getLogger(__name__)

        # 状态
        self.state = TTSState()
        self._engine: Optional[Any] = None
        self._queue: Queue = Queue(maxsize=self.config.queue_size)
        self._stop_event = Event()
        self._thread: Optional[Thread] = None
        self._initialized = False

    # ========================================================================
    # 生命周期管理
    # ========================================================================

    def start(self) -> bool:
        """
        启动 TTS 处理器

        Returns:
            True: 启动成功
            False: 启动失败（未启用或初始化失败）
        """
        if not self.config.enable:
            self.logger.info("[TTS] TTS 已禁用")
            return False

        if not TTS_AVAILABLE:
            self.logger.warning("[TTS] pyttsx3 未安装，TTS 功能不可用")
            return False

        # 注意：不在这里初始化引擎，而是在 TTS 线程内部初始化
        # 因为 pyttsx3 在某些平台上要求在同一线程中初始化和使用

        # 启动播报线程
        self._stop_event.clear()
        self._thread = Thread(target=self._tts_loop, daemon=True, name="TTS-Worker")
        self._thread.start()

        # 等待线程初始化完成
        time.sleep(0.5)

        if self._engine is None:
            self.logger.error("[TTS] 引擎初始化失败")
            return False

        self._initialized = True
        self.logger.info("[TTS] 启动成功")
        return True

    def stop(self):
        """停止 TTS 处理器"""
        self._stop_event.set()

        # 发送退出信号
        try:
            self._queue.put_nowait(None)
        except Full:
            pass

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

        if self._engine:
            try:
                self._engine.stop()
            except Exception:
                pass
            self._engine = None

        self._initialized = False
        self.logger.info("[TTS] 已停止")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False

    # ========================================================================
    # 核心处理逻辑（修复版）
    # ========================================================================

    def process_frame(self, frame: np.ndarray, result: Any):
        """
        处理单帧检测结果（作为 on_frame 回调）

        Args:
            frame: 原始图像帧（未使用，保持接口兼容）
            result: YOLO 检测结果
        """
        if not self._initialized or not self.config.enable:
            return

        self.process_result(result)

    def process_result(self, result: Any):
        """
        处理 YOLO 检测结果

        Args:
            result: YOLO 单帧检测结果
        """
        if not self._initialized or not self.config.enable:
            return

        now = time.time()

        # 提取类别
        classes = self._extract_classes(result)
        has_person = self.config.person_class_id in classes
        has_bare_head = self.config.head_class_id in classes

        # 状态判断逻辑
        with self.state._lock:
            last_tts = self.state.last_tts_time

            # 冷却检查
            if last_tts and (now - last_tts < self.config.interval):
                # 冷却中，重置计时防止误累积
                self.state.violation_start_time = None
            elif has_person and has_bare_head:
                # 有违规
                if self.state.violation_start_time is None:
                    self.state.violation_start_time = now
                elif now - self.state.violation_start_time >= self.config.duration:
                    # 满足持续时间，触发提醒
                    self._do_trigger(now)
            else:
                # 无违规，重置计时
                self.state.violation_start_time = None

    def _do_trigger(self, now: float):
        """执行触发（在锁内调用）"""
        self.state.last_tts_time = now
        self.state.violation_start_time = None

        try:
            self._queue.put_nowait(self.config.text)
        except Full:
            pass

    def _trigger_alert(self, now: float):
        """触发语音提醒（旧版本，保留兼容）"""
        # 记录触发时间（开始冷却期）
        self.state.record_trigger(now)

        # 提交到播报队列（非阻塞）
        try:
            self._queue.put_nowait(self.config.text)
            self.logger.info(f"[TTS] 触发语音提醒")
        except Full:
            self.logger.warning("[TTS] 队列已满，跳过本次播报")

    # ========================================================================
    # TTS 线程
    # ========================================================================

    def _tts_loop(self):
        """TTS 播报循环（独立线程）"""
        # 在 TTS 线程内部初始化引擎（pyttsx3 要求同一线程中初始化和使用）
        self._engine = self._init_engine()
        if self._engine is None:
            return

        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.5)

                if text is None:  # 退出信号
                    break

                self._speak(text)

            except Empty:
                continue
            except Exception:
                pass

    def _speak(self, text: str):
        """执行语音播报"""
        if self._engine is None:
            return

        try:
            self._engine.say(text)
            self._engine.runAndWait()
        except Exception:
            pass

    # ========================================================================
    # 辅助方法
    # ========================================================================

    def _init_engine(self) -> Optional[Any]:
        """初始化 TTS 引擎"""
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self.config.rate)
            engine.setProperty("volume", self.config.volume)

            # 尝试设置中文语音
            if self.config.use_chinese_voice:
                voices = engine.getProperty("voices")
                for voice in voices:
                    voice_id = voice.id.lower()
                    if "zh" in voice_id or "chinese" in voice_id:
                        engine.setProperty("voice", voice.id)
                        self.logger.info(f"[TTS] 使用中文语音: {voice.id}")
                        break

            return engine
        except Exception as e:
            self.logger.error(f"[TTS] 初始化引擎失败: {e}")
            return None

    @staticmethod
    def _extract_classes(result: Any) -> Set[int]:
        """从 YOLO 结果中提取类别 ID 集合"""
        if result.boxes is None:
            return set()

        if not hasattr(result.boxes, 'cls'):
            return set()

        try:
            cls_tensor = result.boxes.cls
            if cls_tensor is None or len(cls_tensor) == 0:
                return set()
            return set(cls_tensor.cpu().numpy().astype(int))
        except Exception:
            return set()

    # ========================================================================
    # 属性
    # ========================================================================

    @property
    def is_running(self) -> bool:
        """是否运行中"""
        return self._initialized and self._thread is not None and self._thread.is_alive()

    @property
    def enabled(self) -> bool:
        """是否启用"""
        return self.config.enable


# ============================================================================
# 便捷函数
# ============================================================================

def create_tts_handler(
        enable: bool = False,
        duration: float = 2.0,
        interval: float = 5.0,
        text: str = "警告：检测到人员未佩戴安全帽，请立即佩戴！",
        person_class: int = 2,
        head_class: int = 0,
        **kwargs
) -> TTSHandler:
    """
    创建 TTS 处理器的便捷函数

    Args:
        enable: 是否启用
        duration: 违规持续时间阈值（秒）
        interval: 冷却间隔（秒）
        text: 提示文本
        person_class: "人" 的类别 ID
        head_class: "裸头" 的类别 ID
        **kwargs: 其他 TTSConfig 参数

    Returns:
        配置好的 TTSHandler 实例
    """
    config = TTSConfig(
        enable=enable,
        duration=duration,
        interval=interval,
        text=text,
        person_class_id=person_class,
        head_class_id=head_class,
        **kwargs
    )
    return TTSHandler(config)


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TTSHandler 测试")
    print("=" * 60)

    config = TTSConfig(
        enable=True,
        duration=1.0,
        interval=3.0,
        text="测试语音播报"
    )

    handler = TTSHandler(config)

    if handler.start():
        print(f"配置: duration=1s, interval=3s")
        print("测试: 持续违规 10 秒，预期触发 3 次")


        class MockBoxes:
            def __init__(self, classes):
                import torch
                self.cls = torch.tensor(classes) if classes else None


        class MockResult:
            def __init__(self, classes):
                self.boxes = MockBoxes(classes)


        start = time.time()
        while time.time() - start < 10:
            result = MockResult([2, 0])
            handler.process_result(result)
            time.sleep(0.033)

        time.sleep(2)
        handler.stop()
        print("测试完成")
    else:
        print("启动失败")