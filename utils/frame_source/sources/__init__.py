#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""sources 子包 - 具体输入源实现"""

from ..sources.camera import CameraSource
from ..sources.video import VideoSource
from ..sources.image import ImageSource, ImageFolderSource

__all__ = [
    'CameraSource',
    'VideoSource',
    'ImageSource',
    'ImageFolderSource',
]
