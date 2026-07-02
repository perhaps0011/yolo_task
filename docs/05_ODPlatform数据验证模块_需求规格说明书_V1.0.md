# ODPlatform 数据验证模块 需求规格说明书

**文档编号**: ODP-SRS-VALID-001  
**版本**: V1.0  
**编制日期**: 2025年1月17日  
**文档状态**: 已批准  
**密级**: 内部

---

## 修订记录

| 版本 | 日期 | 修订人 | 审核人 | 修订说明 |
|------|------|--------|--------|----------|
| V1.0 | 2025-01-17 | 研发一部 | 技术总监 | 初始版本 |

---

## 1. 引言

### 1.1 编写目的

本文档定义 ODPlatform（目标检测平台）数据验证模块的功能需求、接口规范、输出格式及验收准则，作为开发、测试和验收的依据。

### 1.2 项目背景

在目标检测模型训练前，数据质量直接决定模型性能。常见的数据问题包括：标签文件缺失、格式错误、类别ID越界、坐标超出归一化范围、训练集与验证集图像重复（数据泄露）等。

数据验证模块的核心目标是**在训练前发现并报告所有数据质量问题**，避免"垃圾进、垃圾出"，同时提供数据集的统计分析和可视化报告，帮助用户全面了解数据分布特征。

### 1.3 术语与缩略语

| 术语/缩略语 | 全称 | 定义 |
|-------------|------|------|
| 数据泄露 | Data Leakage | 训练集与验证集/测试集存在重复样本，导致评估指标失真 |
| 归一化坐标 | Normalized Coordinates | YOLO 格式要求坐标值在 [0.0, 1.0] 范围内 |
| 无效样本 | Invalid Sample | 标签缺失、格式错误或内容不合法的图像-标签对 |
| 类别均衡性 | Class Balance | 各类别样本数量分布的均匀程度 |
| Bbox | Bounding Box | 边界框，用于标注目标物体的矩形区域 |

### 1.4 参考文档

| 文档名称 | 文档编号 | 版本 |
|----------|----------|------|
| ODPlatform 系统架构设计文档 | ODP-SAD-001 | V1.0 |
| ODPlatform 数据转换模块需求规格说明书 | ODP-SRS-CONV-001 | V1.0 |
| YOLO 数据集格式规范 | - | v8 |

---

## 2. 系统概述

### 2.1 系统定位

数据验证模块位于 ODPlatform 数据处理层，采用**六层职责分离架构**：

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         用户入口层 (scripts/)                             │
│                                                                         │
│                          yolo_validate.py                               │
│                 命令行解析 │ 参数校验 │ 退出码管理                            │
├─────────────────────────────────────────────────────────────────────────┤
│                         协调服务层 (data_validation/)                      │
│                                                                          │
│                            service.py                                    │
│           流程编排 │ 结果聚合 │ ValidationConfig/ValidationResult         │
├─────────────────────────────────────────────────────────────────────────┤
│                         核心实现层 (data_validation/core/)                │
│                                                                          │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────────────┐│
│  │ validators  │ │  analyzers  │ │  cleaners   │ │     reporters       ││
│  │ 合法性校验    │ │  统计分析     │ │  文件清理     │ │     JSON 报告       ││
│  └─────────────┘ └─────────────┘ └─────────────┘ └─────────────────────┘│
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐                        │
│  │ visualizers │ │chart_generat│ │  constants  │                        │
│  │ 日志美化      │ │  图表生成     │ │  常量定义   │                        │
│  └─────────────┘ └─────────────┘ └─────────────┘                        │
└─────────────────────────────────────────────────────────────────────────┘
```

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      User Entry Layer (scripts/)                         │
│                                                                         │
│                          yolo_validate.py                               │
│               CLI Parsing │ Parameter Validation │ Exit Code Management  │
├─────────────────────────────────────────────────────────────────────────┤
│                    Orchestration Service Layer (data_validation/)       │
│                                                                         │
│                            service.py                                   │
│        Process Orchestration │ Result Aggregation │ ValidationConfig/    │
│                              │                    │ ValidationResult     │
├─────────────────────────────────────────────────────────────────────────┤
│                     Core Implementation Layer (data_validation/core/)   │
│                                                                         │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────────────┐ │
│  │  validators │ │  analyzers  │ │  cleaners   │ │     reporters       │ │
│  │ Validity    │ │ Statistical │ │ File        │ │     JSON Reports    │ │
│  │ Checking    │ │ Analysis    │ │ Cleaning    │ │                     │ │
│  └─────────────┘ └─────────────┘ └─────────────┘ └─────────────────────┘ │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐                         │
│  │visualizers  │ │chart_genera-│ │  constants  │                         │
│  │Log Beautifi-│ │tors         │ │  Constants  │                         │
│  │cation       │ │Chart        │ │ Definition  │                         │
│  │             │ │Generation   │ │             │                         │
│  └─────────────┘ └─────────────┘ └─────────────┘                         │
└─────────────────────────────────────────────────────────────────────────┘
```



### 2.2 用户角色

| 角色 | 职责 | 与本模块交互方式 |
|------|------|------------------|
| 算法工程师 | 训练前数据检查 | 执行验证脚本，查看报告和图表 |
| 数据标注员 | 标注质量自检 | 根据错误报告修正标注 |
| DevOps 工程师 | CI/CD 流水线 | 自动化验证，根据退出码判断流程 |

### 2.3 运行环境

| 项目 | 规格要求 |
|------|----------|
| 操作系统 | Windows 10/11、Ubuntu 20.04/22.04、macOS 12+ |
| Python | ≥ 3.10 |
| 核心依赖 | matplotlib ≥ 3.5、numpy ≥ 1.20、PyYAML ≥ 6.0 |
| 可选依赖 | seaborn（热力图增强） |

---

## 3. 功能需求

### 3.1 用户入口层 (yolo_validate.py)

#### 3.1.1 功能描述

提供命令行接口，解析用户参数，调用协调层执行验证，并根据结果返回退出码供 CI/CD 使用。

#### 3.1.2 功能要求

| 需求编号 | 需求描述 | 优先级 |
|----------|----------|--------|
| FR-CLI-001 | 支持指定 data.yaml 配置文件路径 | P0 |
| FR-CLI-002 | 支持两种验证模式：SAMPLE（采样）和 FULL（完整） | P0 |
| FR-CLI-003 | 支持两种任务类型：detection 和 segmentation | P0 |
| FR-CLI-004 | 支持配置采样比例和最小样本数 | P1 |
| FR-CLI-005 | 支持启用/禁用图表生成 | P1 |
| FR-CLI-006 | 支持无效文件删除功能（交互确认或自动删除） | P1 |
| FR-CLI-007 | 返回标准化退出码：0=通过、1=有问题、2=运行错误 | P0 |

#### 3.1.3 命令行接口定义

```bash
python scripts/yolo_validate.py \
    --config <配置文件路径> \
    --mode <验证模式> \
    --task <任务类型> \
    --sample-ratio <采样比例> \
    --min-samples <最小样本数> \
    --output-charts \
    --output-dir <输出目录> \
    --delete-invalid \
    --auto-delete
```

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `--config` | Path | 否 | configs/data.yaml | 数据集配置文件路径 |
| `--mode` | string | 否 | FULL | 验证模式：SAMPLE / FULL |
| `--task` | string | 否 | detection | 任务类型：detection / segmentation |
| `--sample-ratio` | float | 否 | 0.1 | SAMPLE 模式采样比例 |
| `--min-samples` | int | 否 | 20 | SAMPLE 模式最小样本数 |
| `--output-charts` | flag | 否 | True | 是否生成可视化图表 |
| `--output-dir` | Path | 否 | runs/data_validation | 输出目录 |
| `--delete-invalid` | flag | 否 | False | 启用无效文件删除 |
| `--auto-delete` | flag | 否 | False | 自动删除（无需确认） |

#### 3.1.4 退出码规范

| 退出码 | 含义 | CI/CD 处理建议 |
|--------|------|----------------|
| 0 | 验证全部通过 | 继续后续流程 |
| 1 | 存在数据质量问题 | 中断流程，通知相关人员 |
| 2 | 程序运行错误 | 检查配置和环境 |

---

### 3.2 协调服务层 (service.py)

#### 3.2.1 功能描述

作为验证流程的编排中心，统一调度底层模块，封装配置和结果为标准数据类。

#### 3.2.2 功能要求

| 需求编号 | 需求描述 | 优先级 |
|----------|----------|--------|
| FR-SVC-001 | 提供 `ValidationConfig` 数据类封装所有配置参数 | P0 |
| FR-SVC-002 | 提供 `ValidationResult` 数据类封装所有验证结果 | P0 |
| FR-SVC-003 | 提供 `verify_dataset()` 纯验证函数（无副作用） | P0 |
| FR-SVC-004 | 提供 `run_validation()` 完整流程函数（推荐入口） | P0 |
| FR-SVC-005 | 支持创建带时间戳的运行目录隔离输出 | P1 |
| FR-SVC-006 | 记录验证总耗时 | P1 |

#### 3.2.3 数据类定义

**ValidationConfig（输入配置）**：
```python
@dataclass
class ValidationConfig:
    yaml_path: Path                    # data.yaml 路径
    mode: str = "FULL"                 # 验证模式
    task_type: str = "detection"       # 任务类型
    sample_ratio: float = 0.1          # 采样比例
    min_samples: int = 20              # 最小样本数
    output_charts: bool = False        # 是否生成图表
    output_dir: Optional[Path] = None  # 输出目录
    delete_invalid: bool = False       # 是否删除无效文件
    auto_delete: bool = False          # 是否自动删除
    logger_instance: Optional[Logger]  # 自定义日志器
```

**ValidationResult（输出结果）**：
```python
@dataclass
class ValidationResult:
    passed: bool                       # 基础验证是否通过
    invalid_samples: List[InvalidSample]  # 无效样本列表
    uniqueness_passed: bool            # 划分唯一性是否通过
    duplicates: Dict[str, List[str]]   # 重复图像详情
    split_stats: Dict[str, SplitStatistics]  # 各划分统计
    splits_info: Dict[str, Dict]       # 各划分基本信息
    nc: int                            # 类别数量
    class_names: List[str]             # 类别名称
    duration_seconds: float            # 验证耗时
    chart_files: Dict[str, Path]       # 生成的图表路径
    run_dir: Optional[Path]            # 运行输出目录
```

---

### 3.3 核心验证层 (validators.py)

#### 3.3.1 功能描述

执行所有合法性校验，回答"数据是否符合 YOLO 规范"。

#### 3.3.2 功能要求

| 需求编号 | 需求描述 | 优先级 |
|----------|----------|--------|
| FR-VAL-001 | 加载并验证 data.yaml 配置文件（nc、names 一致性） | P0 |
| FR-VAL-002 | 检查图像文件是否存在对应的标签文件 | P0 |
| FR-VAL-003 | 验证标签文件格式：字段数量、数值类型 | P0 |
| FR-VAL-004 | 验证类别 ID 是否在合法范围 [0, nc-1] | P0 |
| FR-VAL-005 | 验证坐标值是否在归一化范围 [0.0, 1.0] | P0 |
| FR-VAL-006 | 支持 detection（5字段）和 segmentation（多边形）格式 | P0 |
| FR-VAL-007 | 检查 train/val/test 划分间是否存在重复图像 | P0 |

#### 3.3.3 接口定义

```python
def load_yaml_config(yaml_path: Path) -> Dict
def validate_yaml_content(config: Dict) -> Tuple[List[str], int]
def get_image_paths(directory: Path) -> List[Path]
def validate_label_content(lines: List[str], nc: int, task_type: str) -> Tuple[bool, str]
def validate_image_label_pair(img_path: Path, nc: int, task_type: str) -> Tuple[bool, str, List[str]]
def validate_split_uniqueness(config: Dict) -> Tuple[bool, Dict[str, List[str]]]
```

---

### 3.4 统计分析层 (analyzers.py)

#### 3.4.1 功能描述

收集数据集统计指标，回答"数据集长什么样"。

#### 3.4.2 功能要求

| 需求编号 | 需求描述 | 优先级 |
|----------|----------|--------|
| FR-ANA-001 | 统计每个类别的实例数（instance_count） | P0 |
| FR-ANA-002 | 统计每个类别出现的图像数（image_count） | P0 |
| FR-ANA-003 | 计算 bbox 归一化面积的均值和标准差 | P1 |
| FR-ANA-004 | 计算 bbox 宽高比的均值和标准差 | P1 |
| FR-ANA-005 | 支持按划分（train/val/test）独立统计 | P0 |
| FR-ANA-006 | 使用 @dataclass 结构化存储统计结果 | P1 |

#### 3.4.3 数据类定义

```python
@dataclass
class ClassStatistics:
    class_id: int
    class_name: str
    instance_count: int = 0
    image_count: int = 0
    bbox_areas: List[float]
    bbox_aspect_ratios: List[float]
    
    @property
    def avg_area(self) -> float
    @property
    def std_area(self) -> float
    @property
    def avg_aspect_ratio(self) -> float

@dataclass
class SplitStatistics:
    split_name: str
    total_images: int = 0
    total_instances: int = 0
    class_stats: Dict[int, ClassStatistics]
```

---

### 3.5 文件清理层 (cleaners.py)

#### 3.5.1 功能描述

提供无效数据文件的清理功能。

#### 3.5.2 功能要求

| 需求编号 | 需求描述 | 优先级 |
|----------|----------|--------|
| FR-CLN-001 | 支持删除无效样本的图像和标签文件 | P1 |
| FR-CLN-002 | 删除前应记录详细日志 | P1 |
| FR-CLN-003 | 返回删除统计（图像数、标签数） | P1 |
| FR-CLN-004 | 单个文件删除失败不应中断整体流程 | P1 |

---

### 3.6 日志可视化层 (visualizers.py)

#### 3.6.1 功能描述

格式化输出验证结果到日志系统，提供统一的输出样式。

#### 3.6.2 功能要求

| 需求编号 | 需求描述 | 优先级 |
|----------|----------|--------|
| FR-VIS-001 | 输出数据集摘要（配置路径、类别数、各划分图像数） | P0 |
| FR-VIS-002 | 输出验证结果摘要（通过/失败、无效样本数） | P0 |
| FR-VIS-003 | 输出类别分布表格（ID、名称、实例数、图像数、面积、宽高比） | P1 |
| FR-VIS-004 | 输出无效样本详情（最多显示前10个） | P1 |
| FR-VIS-005 | 输出重复图像警告 | P0 |
| FR-VIS-006 | 支持传入自定义 Logger | P1 |

---

### 3.7 图表生成层 (chart_generator.py)

#### 3.7.1 功能描述

生成符合学术/企业规范的数据可视化图表。

#### 3.7.2 功能要求

| 需求编号 | 需求描述 | 优先级 |
|----------|----------|--------|
| FR-CHT-001 | 生成类别分布柱状图（各划分对比） | P0 |
| FR-CHT-002 | 生成 bbox 面积分布直方图（三子图水平布局） | P1 |
| FR-CHT-003 | 生成宽高比分布直方图（三子图水平布局） | P1 |
| FR-CHT-004 | 生成划分数据量环形图 | P1 |
| FR-CHT-005 | 生成类别均衡性热力图 | P2 |
| FR-CHT-006 | 图表分辨率应为 300 DPI | P1 |
| FR-CHT-007 | 使用色盲友好配色方案 | P2 |

#### 3.7.3 学术规范配置

```python
class AcademicStyle:
    DPI = 300
    FIGURE_SIZE_SINGLE = (8, 6)
    FIGURE_SIZE_WIDE = (14, 5)
    FONT_FAMILY = ['Times New Roman', 'SimSun']
    FONT_SIZE_TITLE = 14
    COLORS = ['#648FFF', '#785EF0', '#DC267F', ...]  # 色盲友好
```

---

### 3.8 报告生成层 (reporters.py)

#### 3.8.1 功能描述

生成结构化 JSON 报告，记录验证过程的完整信息。

#### 3.8.2 功能要求

| 需求编号 | 需求描述 | 优先级 |
|----------|----------|--------|
| FR-RPT-001 | 报告包含元信息（时间戳、执行者、机器、版本） | P0 |
| FR-RPT-002 | 报告包含配置信息（yaml路径、模式、任务类型） | P0 |
| FR-RPT-003 | 报告包含数据集信息（类别数、类别名、各划分统计） | P0 |
| FR-RPT-004 | 报告包含验证结果（通过/失败、无效样本列表） | P0 |
| FR-RPT-005 | 报告包含统计数据（类别分布、bbox指标） | P1 |
| FR-RPT-006 | 报告包含执行操作（删除的文件、生成的图表） | P1 |
| FR-RPT-007 | 报告保存为 JSON 格式，支持中文 | P0 |

#### 3.8.3 报告结构示例

```json
{
  "meta": {
    "run_id": "20251221_145523",
    "timestamp": "2025-12-21T14:55:23",
    "operator": "zhangsan",
    "machine": "dev-server-01",
    "platform": "Linux 5.15.0",
    "tool_version": "1.0.0"
  },
  "config": { ... },
  "dataset_info": { ... },
  "validation_result": {
    "overall_passed": false,
    "basic_validation": { ... },
    "uniqueness_validation": { ... }
  },
  "statistics": { ... },
  "actions": { ... },
  "duration_seconds": 12.5
}
```

---

## 4. 非功能需求

### 4.1 性能需求

| 需求编号 | 需求描述 | 指标 |
|----------|----------|------|
| NFR-PERF-001 | FULL 模式下 10,000 张图像完整验证 | ≤ 60s |
| NFR-PERF-002 | SAMPLE 模式应显著加速大数据集验证 | 采样 10% 时耗时约为 FULL 的 15% |
| NFR-PERF-003 | 图表生成不应显著影响验证速度 | 所有图表生成 ≤ 10s |

### 4.2 可靠性需求

| 需求编号 | 需求描述 |
|----------|----------|
| NFR-REL-001 | 单个文件验证失败不应中断整体流程 |
| NFR-REL-002 | 应记录所有跳过/失败的文件及原因 |
| NFR-REL-003 | 图表生成失败不应影响验证结果 |

### 4.3 可扩展性需求

| 需求编号 | 需求描述 |
|----------|----------|
| NFR-EXT-001 | 新增验证规则仅需修改 validators.py |
| NFR-EXT-002 | 新增统计指标仅需修改 analyzers.py |
| NFR-EXT-003 | 新增图表类型仅需在 ChartGenerator 添加方法 |

---

## 5. 数据流程图

### 5.1 完整验证流程

```
┌─────────────────┐
│  用户执行命令    │
│ yolo_validate.py│
└────────┬────────┘
         │
         ▼
┌─────────────────┐     ┌─────────────────────────────────────────┐
│  解析命令行参数  │────▶│         构建 ValidationConfig           │
└────────┬────────┘     └─────────────────────────────────────────┘
         │
         ▼
┌─────────────────┐
│  service.py     │
│ run_validation()│
└────────┬────────┘
         │
         ├─────────────────────────────────────────────────────────┐
         │                                                          │
         ▼                                                          │
┌─────────────────┐                                                │
│  verify_dataset │                                                │
│  (纯验证逻辑)    │                                                │
└────────┬────────┘                                                │
         │                                                          │
    ┌────┴────┬────────────┬────────────┐                         │
    ▼         ▼            ▼            ▼                          │
┌───────┐ ┌───────┐ ┌───────────┐ ┌───────────┐                   │
│load   │ │validate│ │collect    │ │validate   │                   │
│yaml   │ │label   │ │statistics │ │uniqueness │                   │
│config │ │content │ │           │ │           │                   │
└───────┘ └───────┘ └───────────┘ └───────────┘                   │
    │         │            │            │                          │
    └────┬────┴────────────┴────────────┘                         │
         │                                                          │
         ▼                                                          │
┌─────────────────┐                                                │
│ ValidationResult│◀───────────────────────────────────────────────┘
└────────┬────────┘
         │
    ┌────┴────┬────────────┬────────────┐
    ▼         ▼            ▼            ▼
┌───────┐ ┌───────┐ ┌───────────┐ ┌───────────┐
│output │ │generate│ │handle     │ │generate   │
│logs   │ │charts  │ │invalid    │ │report     │
│       │ │        │ │files      │ │           │
└───────┘ └───────┘ └───────────┘ └───────────┘
    │         │            │            │
    └────┬────┴────────────┴────────────┘
         │
         ▼
┌─────────────────┐
│  返回退出码      │
│  0 / 1 / 2      │
└─────────────────┘
```

### 5.2 输出目录结构

```
runs/data_validation/
└── 20251221_145523/              # 时间戳目录
    ├── report.json               # 结构化 JSON 报告
    └── figures/                  # 可视化图表目录
        ├── class_distribution.png
        ├── bbox_area_histogram.png
        ├── aspect_ratio_histogram.png
        ├── split_comparison.png
        ├── class_balance_heatmap.png
        └── class_count_comparison.png
```

---

## 6. 验收标准

### 6.1 功能验收

| 验收项 | 验收方法 | 预期结果 |
|--------|----------|----------|
| YAML 验证 | 配置 nc 与 names 数量不一致 | 抛出明确 ValueError |
| 标签缺失检测 | 删除部分标签文件 | 识别并报告无效样本 |
| 格式错误检测 | 构造错误格式标签 | 识别并报告具体错误行 |
| 数据泄露检测 | 复制图像到多个划分 | 检测并警告重复 |
| 图表生成 | 启用 --output-charts | 生成全部 6 张图表 |
| 报告生成 | 检查 report.json | 包含所有必需字段 |
| 退出码 | 验证通过/失败场景 | 返回正确退出码 |

### 6.2 性能验收

| 验收项 | 验证方法 | 预期结果 |
|--------|----------|----------|
| 大数据集验证 | 10,000 张图像 FULL 模式 | ≤ 60 秒 |
| 采样模式加速 | 对比 SAMPLE 与 FULL 耗时 | SAMPLE 显著更快 |

---

## 7. 附录

### 7.1 依赖清单

| 依赖包 | 版本要求 | 用途 |
|--------|----------|------|
| matplotlib | ≥ 3.5 | 图表生成 |
| numpy | ≥ 1.20 | 数值计算 |
| PyYAML | ≥ 6.0 | 配置文件解析 |
| colorlog | ≥ 6.0 | 日志彩色输出 |

### 7.2 常量定义

```python
IMG_EXTENSIONS = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp"]
YOLO_SPLITS = ["train", "val", "test"]
DETECTION_FIELDS = 5          # class_id, x_center, y_center, width, height
SEGMENTATION_MIN_FIELDS = 7   # class_id + 至少3对坐标点
DEFAULT_SAMPLE_RATIO = 0.1
DEFAULT_MIN_SAMPLES = 20
```

---

**文档结束**
