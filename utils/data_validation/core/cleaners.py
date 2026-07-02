#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :cleaners.py
# @Time      :2025/12/21 20:52:16
# @Author    :雨霓同学
# @Project   :yolo_server
# @Function  :
"""
文件清洗模块

提供无效数据文件的清理功能
"""

import logging
from pathlib import Path
from typing import List, Dict
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class InvalidSample:
    """无效样本数据结构"""
    image_path: Path
    label_path: Path
    error_message: str

    def to_dict(self) -> Dict:
        return {
            "image_path": str(self.image_path),
            "label_path": str(self.label_path),
            "error_message": self.error_message
        }


def delete_invalid_files(invalid_samples: List[InvalidSample]) -> Dict[str, int]:
    """
    删除无效的图像和标签文件

    Args:
        invalid_samples: 无效样本列表

    Returns:
        删除统计 {"images": n, "labels": m}
    """
    deleted = {"images": 0, "labels": 0}

    if not invalid_samples:
        logger.info("没有需要删除的无效文件")
        return deleted

    logger.info(f"开始删除 {len(invalid_samples)} 个无效样本...")

    for sample in invalid_samples:
        # 删除图像
        if sample.image_path.exists():
            try:
                sample.image_path.unlink()
                deleted["images"] += 1
                logger.debug(f"已删除图像: {sample.image_path}")
            except OSError as e:
                logger.error(f"删除图像失败: {sample.image_path}, 错误: {e}")

        # 删除标签
        if sample.label_path.exists():
            try:
                sample.label_path.unlink()
                deleted["labels"] += 1
                logger.debug(f"已删除标签: {sample.label_path}")
            except OSError as e:
                logger.error(f"删除标签失败: {sample.label_path}, 错误: {e}")

    logger.info(f"删除完成: {deleted['images']} 个图像, {deleted['labels']} 个标签")
    return deleted

