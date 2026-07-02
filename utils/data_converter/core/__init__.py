#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :__init__.py
# @Author    :雨霓同学
# @Project   :ODPServer
# @Function  :导入所有底层转换器，触发 @register 装饰器完成注册
#
# 新增格式时，只需：
#   1. 在 core/ 下新建转换文件并加上 @register("xxx")
#   2. 在此处追加一行 import

from . import coco        # noqa: F401
from . import pascal_voc  # noqa: F401
from . import yolo        # noqa: F401
# from utils.data_converter.core import labelme   # noqa: F401  ← 新增格式示例
