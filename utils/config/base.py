# utils/config/base.py
"""
配置系统基础模块
- BaseConfig: 所有模式共享的基础配置（训练、验证、推理）
- ProjectConfig: 项目路径配置（框架内部使用）
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

from utils.common.paths import (
    ROOT_DIR,
    CONFIGS_DIR,
    DATA_DIR,
    MODELS_DIR,
    RUNS_DIR,
    LOGGING_DIR
)


# ============================================================================
# ProjectConfig: 项目路径配置（框架级别）
# ============================================================================

class ProjectConfig(BaseModel):
    """
    项目路径配置：用于框架内部的路径管理和默认值组织。

    注意：
    - 这个配置类不会传递给 model.train()
    - 仅供训练框架内部使用（日志管理、路径拼装等）
    - 不应该出现在 train.yaml 配置文件中
    - 所有路径都从 utils/paths.py 导入，确保全局一致性

    使用场景：
        # >>> proj_config = ProjectConfig()
        # >>> train_service = TrainService(project_config=proj_config)
    """

    root_dir: Path = Field(
        default=ROOT_DIR,
        description="项目根目录（从 paths.py 导入）"
    )

    configs_dir: Path = Field(
        default=CONFIGS_DIR,
        description="配置文件目录（从 paths.py 导入）"
    )

    data_dir: Path = Field(
        default=DATA_DIR,
        description="数据集目录（从 paths.py 导入）"
    )

    models_dir: Path = Field(
        default=MODELS_DIR,
        description="预训练模型目录（从 paths.py 导入）"
    )

    runs_dir: Path = Field(
        default=RUNS_DIR,
        description="训练输出目录（从 paths.py 导入，对齐 Ultralytics 默认）"
    )

    logs_dir: Path = Field(
        default=LOGGING_DIR,
        description="日志文件目录（从 paths.py 导入）"
    )

    @model_validator(mode="after")
    def _normalize_paths(self) -> "ProjectConfig":
        """标准化所有路径为绝对路径"""
        root = self.root_dir.resolve()
        self.root_dir = root
        self.configs_dir = (root / self.configs_dir).resolve()
        self.data_dir = (root / self.data_dir).resolve()
        self.models_dir = (root / self.models_dir).resolve()
        self.runs_dir = (root / self.runs_dir).resolve()
        self.logs_dir = (root / self.logs_dir).resolve()
        return self

    def ensure_dirs(self) -> None:
        """创建所有必需的目录"""
        for dir_path in [
            self.configs_dir,
            self.data_dir,
            self.models_dir,
            self.runs_dir,
            self.logs_dir
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)


# ============================================================================
# BaseConfig: 所有模式共享的基础配置
# ============================================================================

class BaseConfig(BaseModel):
    """
    所有模式（训练、验证、推理）共享的基础配置。

    设计原则：
    - 只包含真正通用的参数
    - 训练特定参数（epochs, optimizer, lr0等）放在 TrainConfig
    - 验证特定参数放在 ValConfig
    - 推理特定参数放在 InferConfig

    字段分组：
    - 核心参数：model, data
    - 输入配置：batch, imgsz, workers, cache, rect
    - 设备配置：device, amp
    - 输出配置：project, name, exist_ok, save
    - 基础设置：verbose, seed, deterministic
    """

    # ========================================================================
    # 核心参数（最常调整）
    # ========================================================================

    model: Optional[str] = Field(
        default=None,
        description="模型文件路径",
        json_schema_extra={
            "group": "核心参数",
            "examples": ["yolo11n.pt", "yolo11s.pt", "path/to/custom.pt"],
            "tips": [
                "支持 .pt 权重文件或 .yaml 配置文件",
                "官方模型：yolo11n/s/m/l/x.pt（n最快，x最准）",
                "训练时如未指定，默认从头训练"
            ],
            "yaml_comment": "模型文件路径（.pt 或 .yaml）"
        }
    )

    data: Optional[str] = Field(
        default=None,
        description="数据集配置文件路径",
        json_schema_extra={
            "group": "核心参数",
            "examples": ["data.yaml", "coco8.yaml", "configs/custom_data.yaml"],
            "tips": [
                "YAML 文件定义数据集路径和类别信息",
                "必须包含：path, train, val, names",
                "推荐使用相对路径或绝对路径"
            ],
            "yaml_comment": "数据集配置文件（YAML 格式）"
        }
    )

    # ========================================================================
    # 输入配置
    # ========================================================================

    batch: Union[int, float] = Field(
        default=16,
        description="批次大小",
        json_schema_extra={
            "group": "输入配置",
            "examples": [8, 16, 32, -1, 0.7],
            "tips": [
                "int: 固定批次大小（如 16）",
                "-1: 自动批次（使用约 60% 显存）",
                "0.0-1.0: 显存利用率（如 0.7 = 70% 显存）",
                "显存不足时建议: 8GB→8-16, 16GB→32-64"
            ],
            "yaml_comment": "批次大小（int=固定值, -1=自动, 0-1=显存利用率）"
        }
    )

    imgsz: int = Field(
        default=640,
        ge=32,
        description="输入图像尺寸",
        json_schema_extra={
            "group": "输入配置",
            "examples": [320, 480, 640, 800, 1280],
            "tips": [
                "推荐使用 32 的倍数（640, 672, 704...）",
                "更大尺寸 = 更高精度 + 更多显存 + 更慢速度",
                "工业检测推荐: 640-800",
                "小目标检测推荐: 1280+"
            ],
            "yaml_comment": "输入图像尺寸（像素）"
        }
    )

    workers: int = Field(
        default=8,
        ge=0,
        description="数据加载工作线程数",
        json_schema_extra={
            "group": "输入配置",
            "examples": [0, 4, 8, 16],
            "tips": [
                "多线程加速数据加载",
                "推荐: CPU核心数的 1-2 倍",
                "Windows 可能需要设为 0",
                "过高会导致内存占用过多"
            ],
            "yaml_comment": "数据加载线程数"
        }
    )

    cache: Union[bool, str] = Field(
        default=False,
        description="数据缓存策略",
        json_schema_extra={
            "group": "输入配置",
            "examples": [False, True, "ram", "disk"],
            "tips": [
                "False: 不缓存（默认）",
                "True/'ram': 缓存到内存（快但占内存）",
                "'disk': 缓存到磁盘（节省内存但慢）",
                "小数据集推荐 ram，大数据集推荐 disk"
            ],
            "yaml_comment": "数据缓存（False/True/ram/disk）"
        }
    )

    rect: bool = Field(
        default=False,
        description="矩形训练（最小填充）",
        json_schema_extra={
            "group": "输入配置",
            "examples": [False, True],
            "tips": [
                "True: 减少填充，提升训练速度",
                "推理时自动启用",
                "可能轻微影响精度"
            ],
            "yaml_comment": "是否启用矩形训练"
        }
    )

    # ========================================================================
    # 设备配置
    # ========================================================================

    device: Optional[Union[int, str, List[Union[int, str]]]] = Field(
        default=None,
        description="训练设备",
        json_schema_extra={
            "group": "设备配置",
            "examples": [0, "0", "cpu", "mps", [0, 1], "0,1"],
            "tips": [
                "None: 自动选择（优先 GPU）",
                "int: GPU 编号（0, 1, 2...）",
                "'cpu': 使用 CPU",
                "'mps': Mac M1/M2 GPU",
                "[0,1] 或 '0,1': 多 GPU 训练",
                "-1: 选择最空闲的 GPU"
            ],
            "yaml_comment": "设备选择（0/cpu/mps/[0,1]/0,1）"
        }
    )

    amp: bool = Field(
        default=True,
        description="自动混合精度",
        json_schema_extra={
            "group": "设备配置",
            "examples": [True, False],
            "tips": [
                "True: 使用 FP16 混合精度（快 + 省显存）",
                "False: 使用 FP32 全精度",
                "现代 GPU（20系+）强烈推荐开启",
                "CPU 训练时自动禁用"
            ],
            "yaml_comment": "是否启用 AMP（推荐开启）"
        }
    )

    # ========================================================================
    # 输出配置
    # ========================================================================

    project: Optional[str] = Field(
        default=None,
        description="输出项目目录",
        json_schema_extra={
            "group": "输出配置",
            "examples": ["runs/detect", "experiments/safety"],
            "tips": [
                "训练输出的根目录",
                "默认: runs/detect（检测）或 runs/segment（分割）",
                "建议使用描述性名称"
            ],
            "yaml_comment": "项目输出目录"
        }
    )

    name: Optional[str] = Field(
        default=None,
        description="实验名称",
        json_schema_extra={
            "group": "输出配置",
            "examples": ["exp", "safety_v1", "baseline"],
            "tips": [
                "每次运行的子目录名",
                "默认: exp, exp2, exp3...",
                "建议使用描述性名称"
            ],
            "yaml_comment": "实验名称"
        }
    )

    exist_ok: bool = Field(
        default=False,
        description="允许覆盖已有实验",
        json_schema_extra={
            "group": "输出配置",
            "examples": [False, True],
            "tips": [
                "False: 自动创建新目录（exp2, exp3...）",
                "True: 覆盖已有目录",
                "生产环境建议 False"
            ],
            "yaml_comment": "是否覆盖已有实验目录"
        }
    )

    save: bool = Field(
        default=True,
        description="保存训练检查点",
        json_schema_extra={
            "group": "输出配置",
            "examples": [True, False],
            "tips": [
                "True: 保存 last.pt 和 best.pt",
                "False: 不保存检查点（节省磁盘）",
                "生产训练必须 True"
            ],
            "yaml_comment": "是否保存检查点"
        }
    )

    # ========================================================================
    # 基础设置
    # ========================================================================

    verbose: bool = Field(
        default=True,
        description="详细输出模式",
        json_schema_extra={
            "group": "基础设置",
            "examples": [True, False],
            "tips": [
                "True: 显示详细日志",
                "False: 只显示关键信息",
                "调试时建议 True"
            ],
            "yaml_comment": "是否显示详细日志"
        }
    )

    seed: int = Field(
        default=0,
        ge=0,
        description="随机种子",
        json_schema_extra={
            "group": "基础设置",
            "examples": [0, 42, 2024],
            "tips": [
                "控制随机性，确保可复现",
                "相同种子 = 相同结果",
                "建议每个实验使用不同种子"
            ],
            "yaml_comment": "随机种子（可复现性）"
        }
    )

    deterministic: bool = Field(
        default=True,
        description="确定性算法",
        json_schema_extra={
            "group": "基础设置",
            "examples": [True, False],
            "tips": [
                "True: 强制使用确定性算法（完全可复现）",
                "False: 允许非确定性算法（可能更快）",
                "实验对比时必须设为 True"
            ],
            "yaml_comment": "是否强制确定性算法"
        }
    )

    # ========================================================================
    # 验证器
    # ========================================================================

    @field_validator("imgsz")
    @classmethod
    def _validate_imgsz(cls, v: int) -> int:
        """验证图像尺寸（建议 32 的倍数，但不强制）"""
        if v % 32 != 0:
            warnings.warn(
                f"imgsz={v} 不是 32 的倍数。"
                f"虽然可以运行，但建议使用 32 的倍数（如 640, 672, 704）以获得最佳性能。",
                UserWarning
            )
        return v

    @field_validator("batch")
    @classmethod
    def _validate_batch(cls, v: Union[int, float]) -> Union[int, float]:
        """验证批次大小格式"""
        if isinstance(v, bool):
            raise TypeError("batch 不能是 bool 类型")

        if isinstance(v, int):
            if v == -1:
                return v  # 自动批次
            if v <= 0:
                raise ValueError("batch 为 int 时必须为 -1（自动）或 >= 1（固定值）")
            return v

        # float: 显存利用率
        v_float = float(v)
        if not (0.0 < v_float <= 1.0):
            raise ValueError(
                f"batch 为 float 时必须在 (0, 1] 范围内，表示显存利用率。"
                f"例如 0.7 表示使用 70% 显存，当前值: {v_float}"
            )
        return v_float

    @field_validator("device")
    @classmethod
    def _validate_device(cls, v: Any) -> Any:
        """标准化设备参数"""
        if v is None:
            return v

        if isinstance(v, str):
            return v.strip()

        if isinstance(v, (int, list)):
            return v

        raise TypeError(
            f"device 必须是 None, str, int 或 list 类型，"
            f"当前类型: {type(v).__name__}"
        )

    @field_validator("cache")
    @classmethod
    def _validate_cache(cls, v: Union[bool, str]) -> Union[bool, str]:
        """验证缓存参数"""
        if isinstance(v, bool):
            return v

        if isinstance(v, str):
            v_lower = v.lower()
            if v_lower not in ["ram", "disk"]:
                raise ValueError(
                    f"cache 为 str 时必须是 'ram' 或 'disk'，"
                    f"当前值: {v}"
                )
            return v_lower

        raise TypeError(
            f"cache 必须是 bool 或 str 类型，"
            f"当前类型: {type(v).__name__}"
        )

    @model_validator(mode="after")
    def _cross_field_validation(self) -> "BaseConfig":
        """跨字段验证"""
        # workers 和 batch 的关系检查（仅警告）
        if isinstance(self.batch, int) and self.batch > 0:
            if self.workers > self.batch * 2:
                warnings.warn(
                    f"workers={self.workers} 远大于 batch={self.batch}，"
                    f"可能造成资源浪费。建议 workers <= batch * 2",
                    UserWarning
                )

        return self

    # ========================================================================
    # 工具方法
    # ========================================================================

    def to_ultralytics_kwargs(self) -> Dict[str, Any]:
        """
        转换为 Ultralytics 训练参数字典。

        注意：
        - 自动过滤 None 值
        - verbose 是框架级参数，不传递给 Ultralytics

        Returns:
            可直接传递给 model.train(**kwargs) 的参数字典
        """
        d = self.model_dump(exclude_none=True)
        d.pop("verbose", None)  # verbose 是框架级参数
        return d

    def get_field_groups(self) -> Dict[str, List[str]]:
        """
        获取字段分组信息。

        Returns:
            {group_name: [field_names]}
        """
        groups: Dict[str, List[str]] = {}

        for field_name, field_info in self.__class__.model_fields.items():
            group = field_info.json_schema_extra.get("group", "其他") if field_info.json_schema_extra else "其他"
            if group not in groups:
                groups[group] = []
            groups[group].append(field_name)

        return groups

    def get_field_metadata(self, field_name: str) -> Dict[str, Any]:
        """
        获取字段的完整元数据。

        Args:
            field_name: 字段名

        Returns:
            字段元数据字典（description, examples, tips, yaml_comment 等）
        """
        if field_name not in self.__class__.model_fields:
            raise ValueError(f"字段 '{field_name}' 不存在")

        field_info = self.__class__.model_fields[field_name]
        metadata = {
            "description": field_info.description,
            "default": field_info.default,
            "examples": [],
            "tips": [],
            "yaml_comment": field_info.description,
            "group": "其他"
        }

        if field_info.json_schema_extra:
            metadata.update(field_info.json_schema_extra)

        return metadata


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("BaseConfig 演示")
    print("=" * 80)

    # 1. 创建默认配置
    print("\n1. 创建默认配置：")
    config = BaseConfig()
    print(config.model_dump_json(indent=2))

    # 2. 创建自定义配置
    print("\n2. 创建自定义配置：")
    config = BaseConfig(
        model="yolo11n.pt",
        data="data.yaml",
        batch=32,
        imgsz=640,
        device=0
    )
    print(config.model_dump_json(indent=2))

    # 3. 获取字段分组
    print("\n3. 字段分组：")
    groups = config.get_field_groups()
    for group, fields in groups.items():
        print(f"  {group}: {fields}")

    # 4. 获取字段元数据
    print("\n4. 字段元数据示例（batch）：")
    metadata = config.get_field_metadata("batch")
    print(f"  描述: {metadata['description']}")
    print(f"  示例: {metadata['examples']}")
    print(f"  提示: {metadata['tips']}")

    # 5. 转换为 Ultralytics 参数
    print("\n5. 转换为 Ultralytics 参数：")
    kwargs = config.to_ultralytics_kwargs()
    print(kwargs)

    # 6. 验证器测试
    print("\n6. 验证器测试：")

    # 测试警告（imgsz 不是 32 的倍数）
    print("\n  测试 imgsz=650（会触发警告）：")
    try:
        config = BaseConfig(imgsz=650)
        print("  ✓ 创建成功（带警告）")
    except Exception as e:
        print(f"  ✗ 错误: {e}")

    # 测试错误（batch 无效值）
    print("\n  测试 batch=0（会触发错误）：")
    try:
        config = BaseConfig(batch=0)
        print("  ✓ 创建成功")
    except Exception as e:
        print(f"  ✗ 错误: {e}")

    # 测试自动批次
    print("\n  测试 batch=-1（自动批次）：")
    try:
        config = BaseConfig(batch=-1)
        print("  ✓ 创建成功")
    except Exception as e:
        print(f"  ✗ 错误: {e}")

    # 测试显存利用率
    print("\n  测试 batch=0.7（显存利用率）：")
    try:
        config = BaseConfig(batch=0.7)
        print("  ✓ 创建成功")
    except Exception as e:
        print(f"  ✗ 错误: {e}")

    # 7. ProjectConfig 演示
    print("\n" + "=" * 80)
    print("ProjectConfig 演示")
    print("=" * 80)

    proj_config = ProjectConfig()
    print("\n项目路径配置（从 paths.py 导入）：")
    for field_name in proj_config.__class__.model_fields:
        value = getattr(proj_config, field_name)
        print(f"  {field_name}: {value}")

    print("\n✅ 演示完成！")