#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :pascal_voc.py
# @Author    :雨霓同学
# @Project   :ODPServer
# @Function  :Pascal VOC XML 格式转换为 YOLO TXT 格式

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List

from utils.data_converter.registry import ConvertOptions, register

logger = logging.getLogger(__name__)


def _parse_xml_annotation(xml_file: Path, classes: List[str]) -> List[str]:
    """解析单个 XML 文件，返回 YOLO 格式标注行列表。"""
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()

        size_elem = root.find("size")
        width = int(size_elem.find("width").text.strip())
        height = int(size_elem.find("height").text.strip())

        if width <= 0 or height <= 0:
            logger.warning(f"图像尺寸无效，跳过: {xml_file.name}")
            return []

        yolo_labels: List[str] = []
        for obj in root.iter("object"):
            try:
                name = obj.find("name").text.strip()
                if name not in classes:
                    logger.warning(f"类别 '{name}' 不在类别列表中，跳过")
                    continue

                class_id = classes.index(name)
                box = obj.find("bndbox")
                xmin = int(box.find("xmin").text.strip())
                ymin = int(box.find("ymin").text.strip())
                xmax = int(box.find("xmax").text.strip())
                ymax = int(box.find("ymax").text.strip())

                if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
                    logger.warning(f"边界框坐标非法，跳过: {xml_file.name}")
                    continue

                x_center = (xmin + xmax) / 2 / width
                y_center = (ymin + ymax) / 2 / height
                box_w = (xmax - xmin) / width
                box_h = (ymax - ymin) / height

                yolo_labels.append(
                    f"{class_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}"
                )
            except (AttributeError, ValueError, TypeError):
                continue

        return yolo_labels

    except ET.ParseError as e:
        logger.warning(f"XML 解析错误 {xml_file.name}: {e}")
        return []
    except Exception as e:
        logger.warning(f"处理 {xml_file.name} 时出错: {e}")
        return []


@register("pascal_voc")
def convert_pascal_voc_to_yolo(
        input_dir: Path,
        output_labels_dir: Path,
        options: ConvertOptions) -> List[str]:
    """
    将 Pascal VOC XML 批量转换为 YOLO TXT。

    Args:
        input_dir:          XML 文件所在目录
        output_labels_dir:  YOLO TXT 输出目录
        options:            options.classes = None  -> 自动扫描所有类别
                            options.classes = [...] -> 手动指定类别顺序

    Returns:
        List[str]: 最终使用的类别列表
    """
    input_dir = Path(input_dir)
    output_labels_dir = Path(output_labels_dir)

    logger.info("=" * 60)
    logger.info("Pascal VOC XML -> YOLO TXT 格式转换")
    logger.info(f"输入目录: {input_dir}")
    logger.info(f"输出目录: {output_labels_dir}")

    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    xml_files = list(input_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"未找到任何 XML 文件: {input_dir}")

    logger.info(f"找到 {len(xml_files)} 个 XML 文件")

    # ── 确定类别列表 ─────────────────────────────────────────────
    if options.classes is not None:
        classes = options.classes
        logger.info(f"手动模式，类别列表: {classes}")
    else:
        logger.info("自动模式：扫描所有 XML 文件提取类别...")
        unique: set[str] = set()
        for xml_file in xml_files:
            try:
                tree = ET.parse(xml_file)
                root = tree.getroot()
                for obj in root.iter("object"):
                    name_elem = obj.find("name")
                    if name_elem is not None and name_elem.text:
                        unique.add(name_elem.text.strip())
            except ET.ParseError:
                continue
        classes = sorted(unique)
        if not classes:
            raise ValueError("自动模式未找到任何类别，请手动指定 options.classes")
        logger.info(f"自动提取到 {len(classes)} 个类别: {classes}")

    # ── 批量转换 ─────────────────────────────────────────────────
    output_labels_dir.mkdir(parents=True, exist_ok=True)
    converted = 0

    for xml_file in xml_files:
        yolo_lines = _parse_xml_annotation(xml_file, classes)
        if not yolo_lines:
            continue
        txt_path = output_labels_dir / f"{xml_file.stem}.txt"
        try:
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("\n".join(yolo_lines) + "\n")
            converted += 1
        except Exception as e:
            logger.error(f"保存失败 {txt_path}: {e}")

    logger.info(f"转换完成，共 {converted} 个文件，类别列表: {classes}")
    logger.info("=" * 60)

    return classes
