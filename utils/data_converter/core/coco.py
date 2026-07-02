#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :coco.py
# @Author    :雨霓同学
# @Project   :ODPServer
# @Function  :COCO JSON 格式转换为 YOLO TXT 格式

from __future__ import annotations

import datetime
import json
import logging
import shutil
from pathlib import Path
from typing import List

from ultralytics.data.converter import convert_coco

from utils.common.paths import RAW_DATA_DIR
from utils.data_converter.registry import ConvertOptions, register

logger = logging.getLogger(__name__)


@register("coco")
def convert_coco_json_to_yolo(
        input_dir: Path,
        output_labels_dir: Path,
        options: ConvertOptions) -> List[str]:
    """
    将 COCO JSON 格式转换为 YOLO TXT 格式。

    Args:
        input_dir:          COCO JSON 文件所在目录
        output_labels_dir:  YOLO TXT 输出目录
        options:            coco_task / coco_cls91to80 生效；
                            options.classes 对 COCO 无效（自动从 JSON 提取）

    Returns:
        List[str]: 按 category_id 排序的类别名称列表
    """
    input_dir = Path(input_dir)
    output_labels_dir = Path(output_labels_dir)

    logger.info("=" * 80)
    logger.info("COCO JSON -> YOLO 格式转换")
    logger.info(f"输入目录: {input_dir}")
    logger.info(f"任务类型: {options.coco_task}")
    logger.info(f"91->80 类映射: {options.coco_cls91to80}")
    logger.info("=" * 80)

    if not input_dir.exists():
        raise FileNotFoundError(f"JSON 输入目录不存在: {input_dir}")

    json_files = list(input_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"输入目录中未找到 JSON 文件: {input_dir}")

    logger.info(f"找到 {len(json_files)} 个 JSON 文件")

    # ── 第一步：提取类别信息 ──────────────────────────────────────
    logger.info("提取类别信息...")
    all_used_ids: set[int] = set()
    id_to_name: dict[int, str] = {}

    for json_file in json_files:
        with open(json_file, "r", encoding="utf-8") as f:
            coco_data = json.load(f)

        if not id_to_name:
            for cat in coco_data.get("categories", []):
                id_to_name[cat["id"]] = cat["name"]

        for ann in coco_data.get("annotations", []):
            all_used_ids.add(ann["category_id"])

    classes = [id_to_name[cid] for cid in sorted(all_used_ids)]

    if not classes:
        raise ValueError(f"未从 JSON 文件中提取到任何类别: {input_dir}")

    logger.info(f"检测到 {len(classes)} 个类别: {classes}")

    # ── 第二步：调用 ultralytics 转换 ─────────────────────────────
    logger.info("-" * 80)
    logger.info("调用 ultralytics 进行转换...")

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    temp_dir = RAW_DATA_DIR / f"coco_convert_temp_{timestamp}"
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    convert_coco(
        labels_dir=str(input_dir),
        save_dir=str(temp_dir),
        use_segments=(options.coco_task == "segmentation"),
        use_keypoints=False,
        cls91to80=options.coco_cls91to80,
        lvis=False,
    )
    logger.info("ultralytics 转换完成")

    # ── 第三步：移动标注文件到目标目录 ────────────────────────────
    logger.info("-" * 80)
    source_labels_dir = temp_dir / "labels"
    output_labels_dir.mkdir(parents=True, exist_ok=True)

    all_txt_files = list(source_labels_dir.rglob("*.txt"))
    logger.info(f"找到 {len(all_txt_files)} 个 txt 文件，正在移动...")

    moved = 0
    for txt_file in all_txt_files:
        target = output_labels_dir / txt_file.name
        if target.exists():
            target.unlink()
        shutil.move(str(txt_file), str(target))
        moved += 1

    shutil.rmtree(temp_dir)
    logger.info(f"移动完成，共 {moved} 个文件，已清理临时目录")
    logger.info(f"类别列表: {classes}")
    logger.info("=" * 80)

    return classes
