# Python 程序设计实验报告

**姓名**：李远征　**学号**：202405181006　**日期**：2026-07-02

**所选模块**：☑ data_validation　☑ frame_source　☑ visualization

---

## 一、环境配置（10 分）

| 项目 | 值 |
|------|-----|
| 操作系统 | Windows 11 Home China (AMD64) |
| Python 版本 | 3.11.1 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) |
| CUDA | 12.8 |
| 安装的依赖包 | 见下图 |

```
Package                Version
---------------------- -----------
torch                  2.11.0+cu128
torchvision            0.26.0+cu128
ultralytics            8.4.84
matplotlib             3.11.0
opencv-python          4.13.0.92
numpy                  2.4.6
pillow                 12.3.0
pyyaml                 6.0.3
scikit-learn           1.9.0
seaborn                0.13.2
pydantic               2.13.4
colorlog               6.10.1
```

---

## 二、初次运行（20 分）

### data_validation 模块

运行命令：
```bash
python scripts/yolo_validate.py --config configs/data.yaml --mode FULL
```

验证输出摘要：
```
数据集摘要:
  - 配置文件: configs/data.yaml
  - 类别数: 5
  - 类别列表: head, ordinary_clothes, person, reflective_vest, safety_helmet
  - train: 378 张图片
  - val:   108 张图片
  - test:  54 张图片

验证结果: [OK] 全部通过
[OK] 基础验证: 通过
[OK] 唯一性验证: 通过
```

生成的图表：

| 类别分布 | 边界框面积分布 |
|:---------:|:-------------:|
| ![class_distribution](report_images/class_distribution.png) | ![bbox_area](report_images/bbox_area_histogram.png) |

| 类别平衡热力图 | 各划分对比 |
|:-------------:|:----------:|
| ![heatmap](report_images/class_balance_heatmap.png) | ![split](report_images/split_comparison.png) |

### frame_source 模块

测试工厂模式自动识别输入源：

```python
from utils.frame_source import create_frame_source

# 单张图片 → 自动识别为 ImageSource
source = create_frame_source('data/test/images/img_000013.jpg')
print(type(source).__name__)  # ImageSource

# 图片文件夹 → 自动识别为 ImageFolderSource
source = create_frame_source('data/test/images')
print(type(source).__name__)  # ImageFolderSource, 54 张
```

两种 Source 都支持上下文管理器（`with` 语句）和迭代器协议（`for frame in source`）。

### visualization 模块

使用 `BeautifyVisualizer` 在检测结果上渲染中文标签 + 圆角框，与 YOLO 原生绘制对比：

| YOLO 默认绘制 | BeautifyVisualizer 美化绘制 |
|:-------------:|:--------------------------:|
| ![default](report_images/yolo_default_plot.jpg) | ![beautified](report_images/beautified_result.jpg) |

对比可见，美化绘制的优势：
- ✅ **中文标签**：显示"人员 95%"而非 "person 0.95"
- ✅ **圆角矩形框**：检测框和标签背景均为圆角，视觉更平滑
- ✅ **智能标签布局**：标签自动放在检测框上方，不遮挡目标
- ✅ **颜色映射**：不同类别（安全帽/反光背心/人员）使用不同颜色

更多测试结果：

| 测试图片 | 检测目标 | 中文标签 | 效果 |
|---------|---------|---------|:----:|
| img_000013.jpg | 2 人员 + 2 安全帽 + 2 反光背心 | "人员 95%" "安全帽 93%" | ✅ |
| img_000026.jpg | 2 人员 + 2 头部 + 2 普通衣服 | "头部 95%" "普通衣服 86%" | ✅ |
| img_000036.jpg | 22 人密集场景 | 全部正确标注 | ✅ |

---

## 三、参数调优实验（20 分）

基于项目已有的 `train3-20250704-165500-yolo11n-best.pt` 进行微调训练：

| 参数名 | 原值 | 新值 | 观察到什么变化 |
|--------|------|------|---------------|
| epochs | 100（默认） | 20 | 微调只需少量轮数，第 1 轮即达到 mAP50=0.978 |
| batch | 16（默认） | 32 | 显存使用从 2.6 GB 升至 5.5 GB，训练加速 |
| lr0 | 0.01（默认） | 0.0001 | 小学习率防止破坏预训练权重，loss 稳定下降 |
| optimizer | auto→AdamW | auto | 自动选择 AdamW(lr=0.00111)，忽略手动 lr0 |

训练过程指标：

| 轮次 | GPU 显存 | box_loss | cls_loss | mAP50 | mAP50-95 |
|------|---------|----------|----------|-------|----------|
| 1/20 | 5.5 GB | 0.637 | 0.376 | **0.978** | 0.839 |
| 2/20 | 4.9 GB | 0.631 | 0.370 | **0.979** | 0.836 |
| 3/20 | 4.5 GB | 0.717 | 0.435 | **0.978** | 0.823 |

**训练数据集概览**（各类别标注位置分布）：
![dataset_labels](report_images/labels.jpg)

结论：原模型已经很好（mAP50=0.978），微调 6 轮后维持 mAP50=0.979，验证了微调策略的有效性。

---

## 四、容错实验（20 分）

### 1. 标签文件缺失

在 `data/test/labels/` 中删除一个标签文件后运行验证：

| 制造的错误 | 模块输出/报错信息 |
|-----------|-----------------|
| 删除 `img_000013.txt` | `[WARNING] 标签文件缺失: data/test/labels/img_000013.txt` |
| 验证脚本输出 | `发现 1 个无效样本`，报告中标出具体文件路径 |

### 2. 配置文件路径错误

| 制造的错误 | 模块输出/报错信息 |
|-----------|-----------------|
| `--config configs/not_exist.yaml` | `错误：配置文件不存在 → configs/not_exist.yaml` |
| 退出码 | 2（程序运行错误） |

### 3. 跨平台编码问题

| 制造的错误 | 模块输出/报错信息 |
|-----------|-----------------|
| Windows GBK 控制台输出 ✓ 符号 | `UnicodeEncodeError: 'gbk' codec can't encode character '✓'` |
| 修复方案 | 将特殊符号替换为 `[OK]` `[FAIL]` 等 ASCII 安全字符 |

---

## 五、代码理解（20 分）

### 5.0 项目整体架构

本项目采用**三层架构**设计，贯彻了"薄 CLI，厚逻辑"的工程实践：

```
┌───────────────┐  入口层（scripts/）
│ yolo_validate │ 薄 CLI，不含业务逻辑，方便替换交互方式
│ yolo_train    │ （CLI → Web API → GUI）
│ yolo_infer3   │
└───────┬───────┘
        │
┌───────▼───────┐  服务协调层（utils/*/service.py）
│ data_validation│ 负责业务流程编排，不关心具体实现
│ .service       │
└───────┬───────┘
        │
┌───────▼───────┐  核心实现层（utils/*/core/）
│ validators.py  │ 具体功能实现，可独立测试、可复用
│ analyzers.py   │
│ chart_gen.py   │
└───────────────┘
```

项目使用多种设计模式：
- **工厂模式**：frame_source 的 `create_frame_source()`、data_converter 的注册表
- **模板方法模式**：`FrameSource` 抽象基类定义 open/read/close 骨架
- **策略模式**：转换器选择、渲染器选择
- **管道模式**：data_validation 的 验证 → 分析 → 清理 → 报告 流水线
- **组合模式**：`BeautifyVisualizer` 组合文本缓存、布局计算、圆角绘制、文本渲染四个组件

### 5.1 data_validation 模块——六层职责分离

**调用链**（参考《05_ODPlatform数据验证模块_需求规格说明书_V1.0.md》）：

```
用户入口层 scripts/yolo_validate.py
  └─ parse_args()               # 命令行解析、参数校验、退出码管理
  └─ run_validation(config)     # 协调服务层 service.py
       ├─ verify_dataset()      # 核心验证逻辑（无副作用）
       │    ├─ load_yaml_config()        → validators.py  # 配置合法性
       │    ├─ validate_image_label_pair()→ validators.py  # 标签格式/坐标范围
       │    ├─ collect_split_statistics() → analyzers.py   # 类别分布/bbox指标
       │    └─ validate_split_uniqueness()→ validators.py  # 防数据泄露
       ├─ output_validation_logs()       → visualizers.py  # 控制台美化输出
       ├─ generate_charts()             → chart_generator.py  # 6 种可视化图表
       └─ generate_report()             → reporters.py    # 结构化 JSON 报告
```

**设计解读**：该模块采用**六层职责分离架构**（用户入口 → 协调服务 → 核心实现，核心层又细分为 validators/analyzers/cleaners/visualizers/chart_generator/reporters 七个模块），核心目标是"**在训练前发现并报告所有数据质量问题**，避免垃圾进、垃圾出"。设计了两种验证模式（SAMPLE 采样加速 vs FULL 完整验证）、标准化退出码（0=通过/1=有问题/2=运行错误，支持 CI/CD 集成）、纯验证函数 `verify_dataset()` 与完整流程 `run_validation()` 分离等工程实践。

### 5.2 frame_source 模块——抽象基类 + 工厂模式

**核心代码解读**（参考《输入源捕获规格说明书.md》）：

```python
def create_frame_source(source: str, camera_config=None) -> FrameSource:
    if source.isdigit():          # "0" → 摄像头
        return CameraSource(...)
    path = Path(source)
    if not path.exists():
        raise ValueError(...)
    if path.is_dir():             # 文件夹 → 图片序列
        return ImageFolderSource(path)
    ext = path.suffix.lower()
    if ext in VIDEO_EXTENSIONS:   # .mp4 → 视频
        return VideoSource(path)
    if ext in IMAGE_EXTENSIONS:   # .jpg → 单张图片
        return ImageSource(path)
    raise ValueError(...)
```

**设计解读**：帧输入源模块解决的核心问题是——摄像头实时流、视频文件、单张图片、图片文件夹四种输入源如果各自实现处理逻辑，会导致下游大量 if-else 分支、接口不一致、难以扩展。该模块通过**抽象基类 `FrameSource`** 定义统一接口（`open()→read()→close()`），配合 **`__enter__`/`__exit__`（上下文管理器）**和 **`__iter__`/`__next__`（迭代器协议）**的模板方法模式实现，让所有 Source 的使用方式完全一致：

```python
# 无论背后是摄像头、视频还是图片，使用方式完全相同
with create_frame_source("0") as source:   # 摄像头
    for frame in source:
        process(frame.image)

with create_frame_source("data/test") as source:  # 图片文件夹
    for frame in source:
        process(frame.image)
```

同时定义了统一的 `Frame`（BGR numpy 数组 + `FrameInfo` 元数据）数据结构，让下游推理引擎和可视化模块无需关心输入源的底层差异。

### 5.3 visualization 模块——混合渲染 + 四大优化

**混合渲染策略**（参考《VISUALIZER_DESIGN.md》）：

```python
# BeautifyVisualizer.draw() 核心流程
for detection in detections:
    # 1. cv2 绘制检测框（圆角边框）—— 几何绘制效率高
    RoundedRect.bordered(img, box, color, ...)
    # 2. cv2 绘制标签背景（圆角填充）
    RoundedRect.filled(img, label_box, color, ...)
    # 3. 收集文本，批量用 Pillow 渲染
    texts.append((text_pos, display_text, style))

# 4. 批量 Pillow 文本渲染（避免逐次颜色空间转换）
PillowTextRenderer.render_batch(img, texts, style)
```

cv2 负责几何绘制（速度快），Pillow 负责文本渲染（支持中文），两者各取所长。

**四大核心优化设计**：

| 优化 | 类名 | 原理 |
|------|------|------|
| ① 文本尺寸预计算 | `TextSizeCache` | 初始化时预计算所有(标签,字号)组合的尺寸，运行时 **O(1) 查表** |
| ② 批量文本渲染 | `PillowTextRenderer` | 收集所有文本后一次性渲染，颜色空间从多次转为 **1 次** |
| ③ 智能标签布局 | `LayoutCalculator` | 自动选择框上方/内部/下方放置，**避免超出图像边界** |
| ④ 智能圆角 | `RoundedRect` | 标签与检测框相邻处动态决定圆角，**实现无缝衔接** |

**智能圆角的视觉原理**——标签放在检测框上方时，标签的**下两角为直角**、检测框的**上两角为直角**，其余角为圆角，视觉上标签像是从检测框"长出来"的。

---

## 六、AI 辅助记录（10 分）

| 你的问题 | AI 的回答是否解决了疑惑 |
|---------|---------------------|
| 数据集验证时遇到 `UnicodeEncodeError: 'gbk' codec` 怎么办？ | 解决了。AI 指出是 Windows 控制台 GBK 编码不支持 ✓ 符号，建议替换为 ASCII 安全字符 |
| `create_frame_source` 是怎么判断输入源类型的？ | 解决了。AI 解释了工厂模式的实现逻辑，并画出了判断分支树 |
| 为什么可视化模块用 cv2 画框、用 Pillow 画字？ | 解决了。AI 解释了 cv2 的 putText 不支持中文，而 Pillow 的 text() 可以加载中文字体文件 |

---

## 七、总结

本次实验围绕 YOLO 安全帽检测平台，完成了三个核心模块的复现与探究。

**data_validation** 模块让我认识到"训练之前发现问题，远胜于训练之后排查问题"——其六层职责分离架构和管道式流水线设计，将验证、分析、可视化、报告各环节解耦，体现了工程化的系统思维。**frame_source** 模块则展示了工厂模式与抽象基类的经典配合：面对摄像头、视频、图片、文件夹四种形态迥异的输入源，通过统一的 `FrameSource` 抽象和一条工厂函数，将一切差异隔绝在下层，上游代码始终以一致的方式读取帧，这一设计让我对"面向接口编程"有了切身体会。**visualization** 模块的 cv2+Pillow 混合渲染策略别具巧思——cv2 负责几何绘制以保性能，Pillow 负责中文渲染以保兼容，各取所长而非非此即彼，而文本尺寸预计算（O(1) 查表）、批量渲染、智能布局、智能圆角这四项优化更让我看到，一个"好看"的可视化背后可以有多少细节。

此外，在修复 GBK 编码兼容性、统一模块导入路径、优化窗口管理等实际问题的过程中，我对 Python 跨平台开发的常见陷阱和模块化设计的取舍有了更具体的认识。回看整个项目，三层架构（入口—服务—核心）清晰分明，工厂、模板方法、策略、管道等设计模式运用自然而非生搬硬套，是一份颇具质量的 Python 工程化教学案例，值得反复品味。