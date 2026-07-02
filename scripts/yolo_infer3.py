#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :yolo_infer3.py
# @Time      :2025/01/22
# @Author    :雨霓同学
# @Project   :yolo_server
# @Function  :YOLO 推理流水线入口脚本 v3（支持 TTS 语音提醒）
"""
YOLO 推理流水线 v3

相比 v2 的新功能：
- 支持 TTS 语音提醒（未佩戴安全帽检测）
- 异步语音播报，不影响推理帧率

使用方法：
    # 基础使用（与 v2 兼容）
    python scripts/yolo_infer3.py --model best.pt

    # 启用语音提醒
    python scripts/yolo_infer3.py --model best.pt --tts-enable true

    # 调整语音参数
    python scripts/yolo_infer3.py --model best.pt \\
        --tts-enable true \\
        --tts-duration 3.0 \\
        --tts-interval 10.0

    # 完整参数
    python scripts/yolo_infer3.py --model best.pt \\
        --source 0 \\
        --batch-size 4 \\
        --conf 0.5 \\
        --tts-enable true

控制键：
    Space: 暂停/恢复
    Q/ESC: 退出
"""

import sys
from pathlib import Path

# 添加项目路径
project_path = Path(__file__).parent.parent
utils_path = project_path / "utils"
sys.path.insert(0, str(project_path))
sys.path.insert(1, str(utils_path))

import argparse

from utils.config.base import ProjectConfig
from utils.inference.service_v3 import InferService  # v3: 使用新版服务

# TTS 支持（可选导入）
try:
    from utils.inference.tts_handler import TTSHandler, TTSConfig
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False
    TTSHandler = None
    TTSConfig = None


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="YOLO 推理流水线 v3（支持 TTS 语音提醒）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    # 基础使用
    python scripts/yolo_infer3.py --model best.pt

    # 启用语音提醒
    python scripts/yolo_infer3.py --model best.pt --tts-enable true

    # 调整语音参数
    python scripts/yolo_infer3.py --model best.pt --tts-enable true --tts-duration 3.0

    # 完整参数
    python scripts/yolo_infer3.py --model best.pt --source 0 --batch-size 4 --tts-enable true

控制键:
    Space: 暂停/恢复
    Q/ESC: 退出
        """
    )

    # ========================================================================
    # 配置文件
    # ========================================================================
    config_group = parser.add_argument_group("配置文件")
    config_group.add_argument(
        "--infer-config",
        default="infer.yaml",
        type=str,
        help="YOLO 推理配置文件路径 (default: infer.yaml)"
    )
    config_group.add_argument(
        "--pipeline-config",
        default="pipeline.yaml",
        type=str,
        help="流水线配置文件路径 (default: pipeline.yaml)"
    )

    # ========================================================================
    # YOLO 推理参数
    # ========================================================================
    infer_group = parser.add_argument_group("YOLO 推理参数")
    infer_group.add_argument(
        "--model",
        type=str,
        default="train7-20260415-001736-yolo11n-seg-best.pt",
        help="模型路径 (覆盖配置文件)"
    )
    infer_group.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="置信度阈值 (default: 0.25)"
    )
    infer_group.add_argument(
        "--iou",
        type=float,
        default=0.25,
        help="NMS IoU 阈值 (default: 0.45)"
    )
    infer_group.add_argument(
        "--max-det",
        type=int,
        default=None,
        help="每张图最大检测数 (default: 300)"
    )
    infer_group.add_argument(
        "--classes",
        type=int,
        nargs="+",
        default=None,
        help="过滤指定类别，如 --classes 0 1 2"
    )
    infer_group.add_argument(
        "--device",
        type=str,
        default=None,
        help="推理设备 (0/cpu/mps)"
    )
    infer_group.add_argument(
        "--half",
        action="store_true",
        default=None,
        help="使用半精度推理"
    )
    infer_group.add_argument(
        "--no-half",
        action="store_true",
        help="禁用半精度推理"
    )

    # ========================================================================
    # 流水线参数
    # ========================================================================
    pipeline_group = parser.add_argument_group("流水线参数")
    pipeline_group.add_argument(
        "--source",
        type=str,
        default=r"C:\Users\Matri\Desktop\ODPlatform\output.mp4",
        help="输入源: 摄像头ID(0,1...) 或 视频路径"
    )
    pipeline_group.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="批次大小 (default: 16)"
    )
    pipeline_group.add_argument(
        "--warmup",
        type=int,
        default=30,
        dest="warmup_frames",
        help="预热帧数 (default: 30)"
    )

    # ========================================================================
    # 显示参数
    # ========================================================================
    display_group = parser.add_argument_group("显示参数")
    display_group.add_argument(
        "--show",
        type=lambda x: x.lower() in ('true', '1', 'yes'),
        default=True,
        help="显示画面 (default: True)"
    )
    display_group.add_argument(
        "--window-name",
        type=str,
        default="YOLO Inference v3",
        help="窗口名称"
    )
    display_group.add_argument(
        "--beautify",
        type=lambda x: x.lower() in ('true', '1', 'yes'),
        default=False,
        help="使用美化可视化器 (default: True)"
    )
    display_group.add_argument(
        "--use-chinese",
        type=lambda x: x.lower() in ('true', '1', 'yes'),
        default=True,
        help="使用中文标签 (default: True)"
    )

    # ========================================================================
    # 摄像头参数
    # ========================================================================
    camera_group = parser.add_argument_group("摄像头参数")
    camera_group.add_argument(
        "--camera-width",
        type=int,
        default=1280,
        help="摄像头宽度 (default: 1280)"
    )
    camera_group.add_argument(
        "--camera-height",
        type=int,
        default=720,
        help="摄像头高度 (default: 720)"
    )
    camera_group.add_argument(
        "--camera-fps",
        type=int,
        default=90,
        help="摄像头帧率 (default: 90)"
    )
    camera_group.add_argument(
        "--camera-backend",
        type=str,
        default="msmf",
        help="摄像头后端 (msmf/dshow/v4l2)"
    )

    # ========================================================================
    # TTS 语音提醒参数（v3 新增）
    # ========================================================================
    tts_group = parser.add_argument_group("TTS 语音提醒 (v3 新增)")
    tts_group.add_argument(
        "--tts-enable",
        type=lambda x: x.lower() in ('true', '1', 'yes'),
        default=False,
        help="启用语音提醒 (default: False)"
    )
    tts_group.add_argument(
        "--tts-duration",
        type=float,
        default=5.0,
        help="违规持续多少秒后触发提醒 (default: 2.0)"
    )
    tts_group.add_argument(
        "--tts-interval",
        type=float,
        default=10.0,
        help="两次提醒之间的冷却时间 (default: 5.0)"
    )
    tts_group.add_argument(
        "--tts-text",
        type=str,
        default="警告：检测到人员未佩戴安全帽，请立即佩戴！",
        help="语音提示文本"
    )
    tts_group.add_argument(
        "--tts-person-class",
        type=int,
        default=2,
        help="'人'的类别ID (default: 2)"
    )
    tts_group.add_argument(
        "--tts-head-class",
        type=int,
        default=0,
        help="'裸头/未戴帽'的类别ID (default: 0)"
    )
    tts_group.add_argument(
        "--tts-rate",
        type=int,
        default=150,
        help="语音播报速度 (default: 150)"
    )

    # ========================================================================
    # 其他参数
    # ========================================================================
    other_group = parser.add_argument_group("其他参数")
    other_group.add_argument(
        "--verbose",
        action="store_true",
        help="详细输出"
    )

    return parser.parse_args()


def process_args(args) -> dict:
    """
    处理命令行参数，转换为字典

    处理互斥参数（如 --half/--no-half）
    """
    args_dict = {}

    # 直接转换的参数
    direct_args = [
        "model", "conf", "iou", "max_det", "classes", "device",
        "source", "batch_size", "warmup_frames", "window_name",
        "camera_width", "camera_height", "camera_fps", "camera_backend",
        "verbose", "show", "beautify", "use_chinese"
    ]

    for key in direct_args:
        value = getattr(args, key, None)
        if value is not None:
            args_dict[key] = value

    # 处理互斥参数
    # half / no-half
    if args.no_half:
        args_dict["half"] = False
    elif args.half:
        args_dict["half"] = True

    return args_dict


def create_tts_handler(args, logger=None):
    """
    根据命令行参数创建 TTS 处理器

    Args:
        args: 解析后的命令行参数
        logger: 日志记录器（可选）

    Returns:
        TTSHandler 实例，如果未启用或不可用则返回 None
    """
    if not args.tts_enable:
        return None

    if not TTS_AVAILABLE:
        print("[警告] TTS 功能不可用")
        print("[警告] 请确保：")
        print("       1. 已安装 pyttsx3: pip install pyttsx3")
        print("       2. tts_handler.py 在 utils/inference/ 目录下")
        return None

    config = TTSConfig(
        enable=True,
        duration=args.tts_duration,
        interval=args.tts_interval,
        text=args.tts_text,
        rate=args.tts_rate,
        person_class_id=args.tts_person_class,
        head_class_id=args.tts_head_class,
    )

    handler = TTSHandler(config, logger=logger)
    return handler


def main():
    """主函数"""
    tts_handler = None

    try:
        # 解析参数
        args = parse_args()

        # 处理参数
        cli_args = process_args(args)

        # 创建项目配置
        project_config = ProjectConfig(root_dir=project_path)

        # 创建推理服务 (v3)
        service = InferService(project_config)

        # ========== TTS 处理器 (v3 新增) ==========
        tts_handler = create_tts_handler(args)
        if tts_handler:
            if tts_handler.start():
                print("\n" + "=" * 50)
                print("[TTS] 语音提醒已启用")
                print(f"[TTS] 违规持续 {args.tts_duration}s 后触发")
                print(f"[TTS] 冷却间隔 {args.tts_interval}s")
                print(f"[TTS] 提示文本: {args.tts_text[:30]}...")
                print("=" * 50 + "\n")
            else:
                print("[TTS] 语音引擎启动失败，继续运行（无语音提醒）")
                tts_handler = None
        # ==========================================

        # 执行推理（传入 TTS 回调）
        result = service.run(
            infer_yaml=args.infer_config,
            pipeline_yaml=args.pipeline_config,
            cli_args=cli_args,
            on_frame=tts_handler.process_frame if tts_handler else None
        )

        # 输出结果
        if result.success:
            print("\n" + "=" * 60)
            print(result.summary())
            print("=" * 60)
            return 0
        else:
            print(f"\n推理失败: {result.error}")
            return 1

    except KeyboardInterrupt:
        print("\n用户中断")
        return 130

    except Exception as e:
        import traceback
        traceback.print_exc()
        return 1

    finally:
        # ========== 清理 TTS ==========
        if tts_handler:
            tts_handler.stop()
            print("[TTS] 语音提醒已关闭")
        # ==============================


if __name__ == "__main__":
    sys.exit(main())