# utils/system_utils.py
"""
轻量级系统信息工具模块
用于在训练开始时打印环境概览，便于调试和复现
仅依赖标准库 + torch + ultralytics（项目核心依赖）
"""

from __future__ import annotations

import platform
import sys
import time
import logging
from pathlib import Path
from typing import Optional

import torch
from ultralytics import __version__ as ultralytics_version

from utils.common.string_utils import pad_to_width, format_table_row, format_table_separator


def _format_size(bytes_size: int | float | None) -> str:
    """简洁内存/磁盘大小格式化"""
    if not bytes_size or not isinstance(bytes_size, (int, float)):
        return "N/A"
    if bytes_size >= 1024 ** 3:
        return f"{bytes_size / (1024 ** 3):.2f} GB"
    if bytes_size >= 1024 ** 2:
        return f"{bytes_size / (1024 ** 2):.2f} MB"
    return f"{bytes_size / 1024:.2f} KB"


def get_basic_device_info() -> dict:
    """
    获取基础设备信息（无额外依赖）

    Returns:
        dict: 结构化信息字典
    """
    # CPU 和内存（使用 torch 和标准库，避免 psutil）
    cpu_name = platform.processor() or platform.machine() or "Unknown CPU"
    cpu_cores = platform.os.cpu_count() or "Unknown"

    try:
        import psutil
        memory = psutil.virtual_memory()
        total_ram = _format_size(memory.total)
        available_ram = _format_size(memory.available)
        ram_usage_percent = f"{memory.percent:.1f}%"
    except ImportError:
        total_ram = "Unknown (psutil not installed)"
        available_ram = "Unknown"
        ram_usage_percent = "Unknown"
        memory = None

    # GPU 信息（仅 PyTorch）
    cuda_available = torch.cuda.is_available()
    gpu_info = {
        "CUDA可用": cuda_available,
        "GPU数量": torch.cuda.device_count() if cuda_available else 0,
    }

    if cuda_available:
        for i in range(torch.cuda.device_count()):
            gpu_info[f"GPU_{i}"] = torch.cuda.get_device_name(i)
            gpu_info[f"GPU_{i}_显存"] = _format_size(torch.cuda.get_device_properties(i).total_memory)

    return {
        "系统信息": {
            "操作系统": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "主机名": platform.node(),
            "Python版本": platform.python_version(),
            "PyTorch版本": torch.__version__,
            "Ultralytics版本": ultralytics_version,
            "当前时间": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "CPU信息": {
            "CPU型号": cpu_name,
            "核心数": cpu_cores,
        },
        "内存信息": {
            "总内存": total_ram,
            "可用内存": available_ram,
            "使用率": ram_usage_percent,
        },
        "GPU信息": gpu_info,
    }


def log_device_info(logger: Optional[logging.Logger] = None) -> dict:
    """
    记录设备信息到日志

    Args:
        logger: 日志记录器（如果为 None，使用模块级 logger）

    Returns:
        dict: 设备信息字典
    """
    # 如果没有传入 logger，使用模块级 logger
    if logger is None:
        logger = logging.getLogger(__name__)

    info = get_basic_device_info()

    logger.info("🚀 训练环境概览")
    logger.info("=" * 60)

    key_width = 20  # 根据最长中文键调整

    for category, details in info.items():
        logger.info(f"{category}".center(60))
        logger.info("-" * 60)

        if isinstance(details, dict):
            for key, value in details.items():
                padded_key = pad_to_width(key, key_width)
                logger.info(f"  {padded_key}: {value}")
        else:
            logger.info(f"  {details}")

    return info


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    # 直接运行时测试
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    print("\n测试 1: 使用默认 logger")
    print("-" * 60)
    log_device_info()

    print("\n\n测试 2: 使用自定义 logger")
    print("-" * 60)
    custom_logger = logging.getLogger("custom_test")
    custom_logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    custom_logger.addHandler(handler)

    log_device_info(logger=custom_logger)

    print("\n✅ 测试完成！")