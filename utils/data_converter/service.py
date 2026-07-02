#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :service.py
# @Author    :雨霓同学
# @Project   :ODPServer
# @Function  :标注格式转换统一入口，通过注册表动态分发，不含任何格式分支

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from utils.common.paths import YOLO_STAGED_LABELS_DIR
from utils.data_converter.registry import ConvertOptions, get_converter, list_formats

# 导入 core 包，触发所有 @register 装饰器完成注册
import utils.data_converter.core  # noqa: F401

logger = logging.getLogger(__name__)


def convert_data_to_yolo(
        input_dir: Path,
        output_labels_dir: Optional[Path] = None,
        annotation_format: str = "pascal_voc",
        options: Optional[ConvertOptions] = None,
) -> List[str]:
    """
    标注格式转换统一入口，内部通过注册表分发，无 if/elif 格式分支。

    Args:
        input_dir:          原始标注文件目录
        output_labels_dir:  YOLO TXT 输出目录（None 时使用默认暂存目录）
        annotation_format:  格式名，需已在注册表中注册；
                            可通过 list_formats() 查询所有可用格式
        options:            ConvertOptions 参数包，None 时使用全部默认值

    Returns:
        List[str]: 转换后的类别名称列表
    """
    input_dir = Path(input_dir)
    if output_labels_dir is None:
        output_labels_dir = YOLO_STAGED_LABELS_DIR
    output_labels_dir = Path(output_labels_dir)

    if options is None:
        options = ConvertOptions()

    fmt = annotation_format.lower().strip()

    logger.info("=" * 80)
    logger.info(f"标注格式转换: {fmt.upper()} -> YOLO")
    logger.info(f"输入目录: {input_dir}")
    logger.info(f"输出目录: {output_labels_dir}")
    logger.info(f"已注册格式: {list_formats()}")
    logger.info("=" * 80)

    converter = get_converter(fmt)
    classes = converter(input_dir, output_labels_dir, options)

    logger.info("=" * 80)
    logger.info(f"转换完成，共 {len(classes)} 个类别: {classes}")
    logger.info("=" * 80)

    return classes
