# data_converter/core 转换器开发指南

`core/` 目录是所有底层格式转换器的集合。每个文件对应一种标注格式，
通过 `@register` 装饰器注册到全局注册表，`service.py` 无需任何改动即可感知新格式。

---

## 目录结构

```
data_converter/
├── registry.py        # 基础设施：ConvertOptions、@register、get_converter
├── service.py         # 统一调用入口
└── core/
    ├── README.md      # 本文档
    ├── __init__.py    # 触发所有 @register（新增格式在此追加一行 import）
    ├── coco.py        # COCO JSON 格式
    ├── pascal_voc.py  # Pascal VOC XML 格式
    └── yolo.py        # 原生 YOLO TXT 直通
```

---

## 统一函数签名

所有转换器必须严格遵守以下签名，类型别名定义在 `registry.py`：

```python
ConverterFn = Callable[[Path, Path, ConvertOptions], List[str]]
```

| 参数                 | 类型             | 说明                                      |
|----------------------|------------------|-------------------------------------------|
| `input_dir`          | `Path`           | 原始标注文件所在目录                      |
| `output_labels_dir`  | `Path`           | YOLO TXT 输出目录                         |
| `options`            | `ConvertOptions` | 统一参数包，见下方说明                    |
| **返回值**           | `List[str]`      | 按最终使用顺序排列的类别名称列表          |

### ConvertOptions 字段说明

```python
@dataclass
class ConvertOptions:
    classes: Optional[List[str]] = None   # 手动指定类别顺序（coco 忽略此字段）
    coco_task: str = "detection"          # coco 专用：detection / segmentation
    coco_cls91to80: bool = False          # coco 专用：是否映射 91->80 类
```

不同格式对字段的使用约定：

| 格式          | `classes`            | `coco_task` | `coco_cls91to80` |
|---------------|----------------------|-------------|------------------|
| `pascal_voc`  | None = 自动扫描      | 忽略        | 忽略             |
| `yolo`        | **必填**             | 忽略        | 忽略             |
| `coco`        | 忽略（自动提取）     | 生效        | 生效             |

新格式如有额外参数，**优先复用现有字段**；确实无法复用时，在 `ConvertOptions`
中追加新字段并设置合理默认值，保持向后兼容。

---

## 新增转换器步骤

以新增 **LabelMe JSON** 格式为例，完整流程如下。

### 第一步：新建转换文件

在 `core/` 下创建 `labelme.py`，函数名建议使用 `convert_{format}_to_yolo`：

```python
#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :labelme.py
# @Function  :LabelMe JSON 格式转换为 YOLO TXT 格式

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from utils.data_converter.registry import ConvertOptions, register

logger = logging.getLogger(__name__)


@register("labelme")                          # 注册名即调用时传入的 annotation_format
def convert_labelme_to_yolo(
        input_dir: Path,
        output_labels_dir: Path,
        options: ConvertOptions) -> List[str]:
    """
    将 LabelMe JSON 格式转换为 YOLO TXT 格式。

    Args:
        input_dir:          LabelMe JSON 文件所在目录
        output_labels_dir:  YOLO TXT 输出目录
        options:            options.classes = None  -> 自动扫描所有类别
                            options.classes = [...] -> 手动指定类别顺序

    Returns:
        List[str]: 最终使用的类别列表
    """
    input_dir = Path(input_dir)               # 始终强制转换，防止传入 str
    output_labels_dir = Path(output_labels_dir)

    # TODO: 实现转换逻辑
    classes: List[str] = []
    return classes
```

**注意事项：**
- 函数入口处始终执行 `Path(input_dir)` 强制转换，防止调用方传入字符串导致路径方法失效。
- 函数体内只做格式转换，不做路径初始化、数据集划分等与转换无关的操作。
- 异常应向上抛出（`FileNotFoundError` / `ValueError`），不要在转换器内部 `sys.exit()`。
- 转换器不应持有任何实例状态，保持为纯函数。

### 第二步：在 `__init__.py` 追加一行 import

```python
# core/__init__.py

from utils.data_converter.core import coco        # noqa: F401
from utils.data_converter.core import pascal_voc  # noqa: F401
from utils.data_converter.core import yolo        # noqa: F401
from utils.data_converter.core import labelme     # noqa: F401  ← 追加此行
```

`import` 触发模块加载，`@register("labelme")` 随之执行，注册表完成填充。
**service.py 无需改动。**

### 第三步：验证注册结果

在任意位置调用以下代码确认注册成功：

```python
from utils.data_converter.registry import list_formats
print(list_formats())
# 预期输出: ['coco', 'pascal_voc', 'yolo', 'labelme']
```

---

## 调用方式

通过 `service.py` 的统一入口调用，无需直接引用 `core/` 内的函数：

```python
from utils.data_converter.service import convert_data_to_yolo
from utils.data_converter.registry import ConvertOptions

# pascal_voc 自动扫描类别
classes = convert_data_to_yolo(
    input_dir=Path("data/raw/my_dataset/annotations"),
    output_labels_dir=Path("data/staged/labels"),
    annotation_format="pascal_voc",
)

# pascal_voc 手动指定类别顺序
classes = convert_data_to_yolo(
    input_dir=Path("data/raw/my_dataset/annotations"),
    output_labels_dir=Path("data/staged/labels"),
    annotation_format="pascal_voc",
    options=ConvertOptions(classes=["cat", "dog", "person"]),
)

# coco segmentation
classes = convert_data_to_yolo(
    input_dir=Path("data/raw/coco/annotations"),
    output_labels_dir=Path("data/staged/labels"),
    annotation_format="coco",
    options=ConvertOptions(coco_task="segmentation"),
)

# 原生 yolo 直通（必须提供 classes）
classes = convert_data_to_yolo(
    input_dir=Path("data/raw/my_dataset/annotations"),
    output_labels_dir=Path("data/staged/labels"),
    annotation_format="yolo",
    options=ConvertOptions(classes=["cat", "dog"]),
)
```

---

## 约定清单

新提交转换器前，请确认以下各项：

- [ ] 函数签名与 `ConverterFn` 完全一致
- [ ] 入口处对 `input_dir` 和 `output_labels_dir` 执行了 `Path()` 强制转换
- [ ] `@register("格式名")` 注册名全小写，与调用方传入的 `annotation_format` 一致
- [ ] 已在 `core/__init__.py` 追加对应的 `import`
- [ ] 异常以 `FileNotFoundError` / `ValueError` 向上抛出，不在内部静默处理
- [ ] 函数无实例状态，可重复调用
- [ ] 关键步骤有 `logger.info` 日志输出
- [ ] 返回值为按最终使用顺序排列的 `List[str]` 类别列表
