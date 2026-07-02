#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :registry.py
# @Author    :雨霓同学
# @Project   :ODPServer
# @Function  :转换器注册表基础设施
#             包含：ConvertOptions 参数包、ConverterFn 类型别名、
#                   @register 装饰器、get_converter / list_formats 查询接口

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

# ──────────────────────────────────────────────
# 数据结构
# ──────────────────────────────────────────────

@dataclass
class ConvertOptions:
    """
    统一的转换参数包，所有底层转换器共用同一签名。

    字段说明：
        classes        — pascal_voc / yolo 手动指定类别顺序；
                         coco 忽略此字段（自动从 JSON 提取）
        coco_task      — coco 专用：'detection' 或 'segmentation'
        coco_cls91to80 — coco 专用：是否将 91 类映射到 80 类
    """
    classes: Optional[List[str]] = field(default=None)
    coco_task: str = "detection"
    coco_cls91to80: bool = False


# 所有底层转换器必须满足此签名：
#   (input_dir, output_labels_dir, options) -> 类别名称列表
ConverterFn = Callable[[Path, Path, ConvertOptions], List[str]]


# ──────────────────────────────────────────────
# 注册表机制
# ──────────────────────────────────────────────

_REGISTRY: Dict[str, ConverterFn] = {}


def register(fmt: str):
    """
    函数装饰器：将转换函数注册到全局注册表。

    用法：
        @register("pascal_voc")
        def convert_pascal_voc(input_dir, output_labels_dir, options):
            ...

    新增格式只需新建 core/ 下一个文件并加上 @register，
    service.py 无需任何改动。
    """
    def decorator(fn: ConverterFn) -> ConverterFn:
        key = fmt.lower().strip()
        if key in _REGISTRY:
            raise ValueError(f"格式 '{key}' 已注册，不允许重复注册")
        _REGISTRY[key] = fn
        return fn
    return decorator


def get_converter(fmt: str) -> ConverterFn:
    """按格式名查找转换函数，未注册时抛出明确错误。"""
    fn = _REGISTRY.get(fmt.lower().strip())
    if fn is None:
        raise ValueError(
            f"不支持的标注格式: '{fmt}'，已注册格式: {list_formats()}"
        )
    return fn


def list_formats() -> List[str]:
    """返回所有已注册的格式名列表。"""
    return list(_REGISTRY.keys())
