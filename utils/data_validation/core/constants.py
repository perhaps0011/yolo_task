#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :constants.py
# @Time      :2025/12/21 20:21:59
# @Author    :雨霓同学
# @Project   :yolo_server
# @Function  :
"""
常量定义模块

定义数据集验证过程中使用的所有常量，包括：
- 支持的图像格式
- YOLO 数据集划分名称
- 文件编码
- 日志前缀
"""

# 支持的图像文件扩展名
IMG_EXTENSIONS = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.tif", "*.webp"]

# YOLO 数据集标准划分
YOLO_SPLITS = ["train", "val", "test"]

# 默认文件编码
DEFAULT_ENCODING = "utf-8"

# 验证模式
class ValidationMode:
    SAMPLE = "SAMPLE"  # 采样验证
    FULL = "FULL"      # 完整验证

# 任务类型
class TaskType:
    DETECTION = "detection"        # 目标检测
    SEGMENTATION = "segmentation"  # 实例分割

# YOLO 标签格式要求
DETECTION_FIELDS = 5      # class_id, x_center, y_center, width, height
SEGMENTATION_MIN_FIELDS = 7  # class_id + 至少3对坐标点

# 默认采样参数
DEFAULT_SAMPLE_RATIO = 0.1
DEFAULT_MIN_SAMPLES = 20

