# utils/common/tts_utils.py
"""
TTS 语音报警工具模块

功能：
- init_tts(): 初始化 pyttsx3 语音引擎
- process_tts_detection(): 根据检测结果判定是否触发语音报警
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False


def init_tts() -> Optional[Any]:
    """
    初始化 pyttsx3 语音引擎，并尝试设置为中文语音。

    Returns:
        engine: 成功初始化的 pyttsx3 引擎对象
        None: 初始化失败（例如未安装驱动、系统不支持等）
    """
    if not PYTTSX3_AVAILABLE:
        print("警告：pyttsx3 未安装，TTS 功能不可用")
        print("安装命令：pip install pyttsx3")
        return None

    try:
        engine = pyttsx3.init()

        # 设置语速（单词/分钟），150 是一个比较自然的语速
        engine.setProperty("rate", 150)

        # 设置音量，1.0 是最大音量
        engine.setProperty("volume", 1.0)

        # 获取系统支持的所有语音列表
        voices = engine.getProperty("voices")

        # 优先选择包含 "zh" 或 "chinese" 的语音（中文语音）
        for voice in voices:
            voice_id_lower = voice.id.lower()
            if "zh" in voice_id_lower or "chinese" in voice_id_lower:
                engine.setProperty("voice", voice.id)
                break

        return engine

    except Exception as e:
        print(f"初始化语音引擎失败：{e}")
        return None


def process_tts_detection(
    result: Any,
    tts_enable: bool,
    tts_duration: float,
    tts_interval: float,
    tts_engine: Any,
    tts_state: Dict[str, Any],
    tts_text: str
) -> None:
    """
    根据 YOLO 的检测结果，判定是否需要触发语音提醒

    安全帽检测场景：
    - 有人 (person) 且有裸头 (head) → 未佩戴安全帽 → 可能触发报警
    - 违规持续 tts_duration 秒后才真正报警
    - 两次报警间隔至少 tts_interval 秒

    Args:
        result: YOLO 的返回结果
        tts_enable: 是否启用语音引擎
        tts_duration: 违规状态持续多少秒之后才触发提醒
        tts_interval: 两次提醒之间的最小冷却时长
        tts_engine: 初始化好的语音引擎
        tts_state: 状态字典，包含：
            - last_tts_time: 上次提醒的时间
            - no_helmet_start_time: 违规开始的时间
        tts_text: 语音播报的内容
    """
    # 未启用 TTS 或引擎初始化失败，直接返回
    if not tts_enable or not tts_engine:
        return

    # 获取当前帧所有检测目标的类别ID
    classes = []
    if result.boxes is not None and hasattr(result.boxes, 'cls'):
        classes = result.boxes.cls.cpu().numpy()

    # 判断各类别是否存在
    # 注意：这里的类别 ID 需要根据你的数据集调整
    has_person = 2 in classes    # 有人
    has_head = 0 in classes      # 有裸头（未戴安全帽的头）
    # has_safe_helmet = 4 in classes  # 有已戴安全帽的头

    # 获取当前时间
    now = time.time()

    # 检查是否处于提醒冷却期
    last_tts = tts_state.get("last_tts_time")
    if last_tts is not None and (now - last_tts < tts_interval):
        return

    # 核心判断：有人且检测到裸头 → 未佩戴安全帽
    if has_person and has_head:
        # 如果之前没有开始计时，则记录违规开始时间
        if tts_state.get("no_helmet_start_time") is None:
            tts_state["no_helmet_start_time"] = now
            return

        # 违规持续时间达到阈值，才真正触发提醒
        if now - tts_state["no_helmet_start_time"] >= tts_duration:
            try:
                tts_engine.say(tts_text)
                tts_engine.runAndWait()
            except Exception:
                pass

            # 更新冷却时间并清除当前违规计时
            tts_state["last_tts_time"] = now
            tts_state["no_helmet_start_time"] = None
    else:
        # 以下情况均视为"无违规"或"已佩戴"：
        # - 没人
        # - 有人但没检测到裸头
        # - 明确检测到 safe_helmet
        # 出现任何一情况都应重置违规计时，防止误报
        tts_state["no_helmet_start_time"] = None


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TTS 工具模块测试")
    print("=" * 60)

    print("\n正在初始化 TTS 引擎...")
    engine = init_tts()

    if engine is None:
        print("TTS 引擎初始化失败，请检查：")
        print("  1. pyttsx3 是否正确安装：pip install pyttsx3")
        print("  2. 系统语音驱动是否正常")
    else:
        print("✓ TTS 引擎初始化成功！")

        test_text = "警告：检测到人员未佩戴安全帽，请立即佩戴！"
        print(f"\n即将播报测试语音：{test_text}")

        try:
            engine.say(test_text)
            engine.runAndWait()
            print("✓ 测试播报完成！")
        except Exception as e:
            print(f"✗ 播报异常：{e}")

    print("\n" + "=" * 60)
    print("提示：实际使用时，请在主程序中调用 process_tts_detection 进行逻辑判断")
    print("=" * 60)
