# -*- coding:utf-8 -*-
# @FileName  :logging_utils.py.py
# @Time      :2025/12/18 15:25:46
# @Author    :雨霓同学
# @Project   :yolo_server
# @Function  :提供一个高度可配置的日志记录工具，用于创建独立的日志文件，并记录运行日志，避免重复配置，防止日志向上传播
import logging
import sys
import platform
from datetime import datetime
from pathlib import Path
from colorlog import ColoredFormatter  # 第三方库，提供控制台彩色日志

def get_logger(
        base_path: Path,
        log_type: str = "general",
        model_name: str | None =  None,
        log_level: str = logging.INFO,
        temp_log: bool = False,
        encoding: str = "utf-8",
        logger_name: str = "SafeYolo",
) -> logging.Logger:
    """
    创建并返回一个配置好的Logger实例
    :param base_path: 日志保存路径
    :param log_type: 日志类型，如：general, train, val, test
    :param model_name: 模型名称，如：resnet50
    :param log_level: 日志级别，如：logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL
    :param temp_log: 是否临时保存日志，如：True, False
    :param encoding: 日志编码，如：utf-8, gbk
    :param logger_name: 日志记录器名称，如：SafeYolo
    :return: 日志记录器
    """
    # 1. 获取命名Logger使用固定名称可以确保项目所有模块共享同一个日志记录器实例
    logger = logging.getLogger(logger_name)

    # 如果该日志记录器已经配置过，则不再重复配置
    if logger.handlers:
        return logger

    # 设置logger的基础配置
    logger.setLevel(log_level)
    logger.propagate = False  # 阻止日志向上传播,防止污染父级日志

    # 2. 创建阶段专属日志记录
    log_dir: Path = base_path / log_type
    log_dir.mkdir(parents=True, exist_ok=True)

    # 3. 构建日志文件名
    timestamp: str = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:21]
    # 文件的前缀
    prefix = "temp" if temp_log else log_type.replace("_", "-")

    # 文件名组成部分
    filename_parts = [prefix, timestamp]
    if model_name:
        # 清理模型名称中的非法字符
        sanitized_model = "".join(c if c.isalnum() or c in "_-" else "_" for c in model_name)
        filename_parts.append(sanitized_model)
    log_filename: str = "_".join(filename_parts) + ".log"
    log_file: Path = log_dir / log_filename

    # 4. 创建日志处理器配置文件Handler样式
    file_formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)-8s - %(filename)s:%(lineno)d -%(funcName)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(log_file, encoding=encoding)

    file_handler.setLevel(log_level)
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # 5. 创建控制台处理器配置文件Handler样式
    console_formatter = ColoredFormatter(
        "%(log_color)s%(asctime)s%(reset)s "  # 时间
        "%(log_color)s[%(levelname)-8s]%(reset)s "  # 级别加方括号
        "%(cyan)s%(filename)-25s%(reset)s:"  # 文件名用青色
        "%(blue)s%(lineno)-4d%(reset)s "  # 行号用蓝色
        "%(log_color)s│ %(message)s%(reset)s",  # 消息
        datefmt="%Y-%m-%d %H:%M:%S",  # 日期简化（月-日 时:分:秒）
        log_colors={
            "DEBUG": "white",
            "INFO": "green",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "bold_red,bg_white",
        },
        secondary_log_colors={},
        style='%'
    )
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # 输出一些日志初始化信息
    logger.info('=' * 60)
    logger.info(f"项目已启动，当前运行环境为：{platform.system()} {platform.release()}")
    logger.info(f"日志系统初始化完成")
    logger.info(f"阶段类型：{log_type}")
    logger.info(f"日志文件：{log_file}")
    logger.info(f"日志级别：{logging.getLevelName(log_level)}")
    logger.info(f"模型名称：{model_name or '无'}")
    logger.info(f"临时日志：{temp_log}")
    logger.info('=' * 60)

    return logger


if __name__ == "__main__":
    # 运行时获取实际路径信息

    print("\n===== 环境信息 =====")
    print(f"操作系统: {platform.system()} {platform.release()}")
    print(f"项目已启动，当前运行环境为：{platform.system()} {platform.release()}")
    run_code = 0
