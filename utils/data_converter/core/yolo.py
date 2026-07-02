#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :yolo.py
# @Author    :雨霓同学
# @Project   :ODPServer
# @Function  :原生 YOLO TXT 格式直通转换器
#             原始标注已是 YOLO 格式时，不做任何格式转换，
#             只做基本验证并返回调用方提供的类别列表。

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from utils.data_converter.registry import ConvertOptions, register

logger = logging.getLogger(__name__)


@register("yolo")
def passthrough_yolo(
        input_dir: Path,
        output_labels_dir: Path,
        options: ConvertOptions) -> List[str]:
    """
    原生 YOLO 格式直通转换器，不做文件移动，只验证标签存在并返回类别列表。

    调用方（YOLODatasetProcessor）收到返回后需自行将
    staged_labels_path 重定向至 input_dir。

    Args:
        input_dir:          原始 YOLO TXT 标注所在目录
        output_labels_dir:  直通模式下忽略此参数
        options:            options.classes 必须提供，不可为 None

    Returns:
        List[str]: options.classes

    Raises:
        ValueError:        options.classes 未提供
        FileNotFoundError: input_dir 中不存在 TXT 文件
    """
    input_dir = Path(input_dir)

    if not options.classes:
        raise ValueError(
            "yolo 直通模式必须通过 options.classes 手动提供类别列表，"
            "因为 YOLO TXT 文件中不包含类别名称信息。"
        )

    if not input_dir.exists():
        raise FileNotFoundError(f"YOLO 标签目录不存在: {input_dir}")

    txt_files = list(input_dir.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"未找到 YOLO TXT 标签文件: {input_dir}")

    logger.info(
        f"YOLO 直通模式：在 '{input_dir}' 中找到 {len(txt_files)} 个标签文件，"
        f"类别列表: {options.classes}"
    )
    return list(options.classes)
