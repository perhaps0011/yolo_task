#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :performance_utils.py
# @Time      :2025/12/11 22:45:56
# @Author    :雨霓同学
# @Project   :TDP
# @Function  :
import logging
import time
from functools import wraps

# 模块内默认 logger（简单配置，只输出到控制台）
_default_logger = logging.getLogger(__name__)
if not _default_logger.handlers:  # 只配置一次
    console_handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s - %(message)s", datefmt="%H:%M:%S")
    console_handler.setFormatter(formatter)
    _default_logger.addHandler(console_handler)
    _default_logger.setLevel(logging.INFO)


def time_it(iterations: int = 1, name: str = None, logger_instance: logging.Logger = None):
    """
    通用的函数执行时间测量装饰器
    支持多次执行取平均，自动单位转换，美观日志输出
    """
    logger = logger_instance if logger_instance is not None else _default_logger

    def _format_time_auto_unit(total_seconds: float) -> str:
        if total_seconds < 0.001:  # 小于1毫秒
            return f"{total_seconds * 1_000_000:.3f} 微秒"
        elif total_seconds < 1.0:  # 小于1秒
            return f"{total_seconds * 1000:.3f} 毫秒"
        elif total_seconds < 60:
            return f"{total_seconds:.2f} 秒"
        elif total_seconds < 3600:
            minutes = total_seconds // 60
            seconds = total_seconds % 60
            return f"{minutes:.0f} 分钟 {seconds:.2f} 秒"
        else:
            hours = total_seconds // 3600
            minutes = (total_seconds % 3600) // 60
            seconds = (total_seconds % 3600) % 60
            return f"{hours:.0f} 小时 {minutes:.0f} 分钟 {seconds:.2f} 秒"

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            func_display_name = name if name is not None else func.__name__
            total_elapsed_time = 0.0
            result = None
            for _ in range(iterations):
                start_time = time.perf_counter()
                result = func(*args, **kwargs)
                end_time = time.perf_counter()
                total_elapsed_time += (end_time - start_time)

            avg_elapsed_time = total_elapsed_time / iterations
            formatted_avg_time = _format_time_auto_unit(avg_elapsed_time)

            if iterations == 1:
                logger.info(f"性能报告：'{func_display_name}' 执行耗时: {formatted_avg_time}")
            else:
                formatted_total = _format_time_auto_unit(total_elapsed_time)
                logger.info(f"性能报告：'{func_display_name}' 执行 {iterations} 次 | "
                            f"总耗时: {formatted_total} | 平均耗时: {formatted_avg_time}")

            return result
        return wrapper
    return decorator