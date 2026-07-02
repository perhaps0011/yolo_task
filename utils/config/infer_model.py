# utils/config/infer_model.py
"""
YOLO 推理配置模型

定义 YOLO model.predict() 所需的参数，与流水线参数分离。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from pydantic import Field, field_validator

from .base import BaseConfig


class YOLOInferConfig(BaseConfig):
    """
    YOLO 推理配置：继承 BaseConfig + 添加推理特定参数

    字段分组：
    - 核心参数：model, data（继承自 BaseConfig）
    - 推理控制：conf, iou, max_det, classes, agnostic_nms
    - 性能设置：half, augment, visualize
    - 输出配置：project, name（继承自 BaseConfig）
    """

    # ========================================================================
    # 推理控制
    # ========================================================================

    conf: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="置信度阈值",
        json_schema_extra={
            "group": "推理控制",
            "examples": [0.25, 0.5, 0.7],
            "tips": [
                "过滤低置信度检测结果",
                "值越高，检测越严格",
                "推荐范围: 0.25-0.5",
                "高精度场景可提高到 0.5+"
            ],
            "yaml_comment": "置信度阈值（过滤低置信度结果）"
        }
    )

    iou: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        description="NMS IoU 阈值",
        json_schema_extra={
            "group": "推理控制",
            "examples": [0.45, 0.5, 0.7],
            "tips": [
                "NMS（非极大值抑制）的 IoU 阈值",
                "值越高，保留越多重叠框",
                "密集目标场景可提高到 0.6-0.7"
            ],
            "yaml_comment": "NMS IoU 阈值"
        }
    )

    max_det: int = Field(
        default=300,
        ge=1,
        description="每张图最大检测数",
        json_schema_extra={
            "group": "推理控制",
            "examples": [100, 300, 1000],
            "tips": [
                "每张图像最多保留的检测框数量",
                "密集目标场景可增加",
                "过大会影响速度"
            ],
            "yaml_comment": "每张图最大检测数"
        }
    )

    classes: Optional[List[int]] = Field(
        default=None,
        description="过滤指定类别",
        json_schema_extra={
            "group": "推理控制",
            "examples": [None, [0], [0, 1, 2]],
            "tips": [
                "None: 检测所有类别",
                "[0]: 只检测类别 0",
                "[0, 2, 5]: 只检测指定类别",
                "类别 ID 从 0 开始"
            ],
            "yaml_comment": "过滤指定类别（None=全部）"
        }
    )

    agnostic_nms: bool = Field(
        default=False,
        description="类别无关的 NMS",
        json_schema_extra={
            "group": "推理控制",
            "examples": [False, True],
            "tips": [
                "False: 按类别分别做 NMS",
                "True: 所有类别一起做 NMS",
                "当不同类别可能重叠时使用"
            ],
            "yaml_comment": "是否使用类别无关的 NMS"
        }
    )

    # ========================================================================
    # 性能设置
    # ========================================================================

    half: bool = Field(
        default=True,
        description="半精度推理",
        json_schema_extra={
            "group": "性能设置",
            "examples": [True, False],
            "tips": [
                "True: 使用 FP16 半精度（快 + 省显存）",
                "False: 使用 FP32 全精度",
                "现代 GPU 推荐开启",
                "CPU 推理时自动禁用"
            ],
            "yaml_comment": "是否使用半精度推理"
        }
    )

    augment: bool = Field(
        default=False,
        description="测试时增强",
        json_schema_extra={
            "group": "性能设置",
            "examples": [False, True],
            "tips": [
                "False: 正常推理",
                "True: 使用 TTA（测试时增强）",
                "TTA 会提高精度但降低速度",
                "实时推理不推荐开启"
            ],
            "yaml_comment": "是否使用测试时增强（TTA）"
        }
    )

    visualize: bool = Field(
        default=False,
        description="可视化特征图",
        json_schema_extra={
            "group": "性能设置",
            "examples": [False, True],
            "tips": [
                "False: 正常推理",
                "True: 保存特征图可视化",
                "用于调试和分析",
                "会显著降低速度"
            ],
            "yaml_comment": "是否可视化特征图"
        }
    )

    # ========================================================================
    # 高级设置
    # ========================================================================

    vid_stride: int = Field(
        default=1,
        ge=1,
        description="视频帧跳跃",
        json_schema_extra={
            "group": "高级设置",
            "examples": [1, 2, 4],
            "tips": [
                "1: 处理每一帧",
                "2: 每隔一帧处理",
                "用于加速视频处理",
                "注意：流水线模式下此参数由流水线控制"
            ],
            "yaml_comment": "视频帧跳跃（1=每帧，2=隔帧）"
        }
    )

    stream_buffer: bool = Field(
        default=False,
        description="流缓冲",
        json_schema_extra={
            "group": "高级设置",
            "examples": [False, True],
            "tips": [
                "False: 不缓冲（实时）",
                "True: 缓冲所有帧",
                "实时推理设为 False"
            ],
            "yaml_comment": "是否缓冲视频流"
        }
    )

    # ========================================================================
    # 验证器
    # ========================================================================

    @field_validator("classes", mode="before")
    @classmethod
    def _validate_classes(cls, v):
        """验证类别列表"""
        if v is None:
            return v
        if isinstance(v, int):
            return [v]
        if isinstance(v, (list, tuple)):
            return [int(c) for c in v]
        raise ValueError(f"classes 必须是 None, int 或 list，当前: {type(v)}")

    # ========================================================================
    # 工具方法
    # ========================================================================

    def to_ultralytics_kwargs(self) -> Dict[str, Any]:
        """
        转换为 Ultralytics predict 参数字典

        Returns:
            可直接传递给 model.predict(**kwargs) 的参数字典
        """
        # 获取所有字段
        d = self.model_dump(exclude_none=True)

        # 移除不传递给 predict 的字段
        keys_to_remove = [
            "model",  # 模型路径单独处理
            "data",  # 数据集配置（推理时不需要）
            "verbose",  # 框架级参数
            "project",  # 输出目录（流水线不使用）
            "name",  # 输出名称（流水线不使用）
            "exist_ok",  # 流水线不使用
            "save",  # 流水线自己控制
            "batch",  # 流水线控制批次
            "workers",  # 流水线控制
            "cache",  # 推理不需要
            "rect",  # 推理不需要
            "seed",  # 推理不需要
            "deterministic",  # 推理不需要
        ]

        for key in keys_to_remove:
            d.pop(key, None)

        return d

    def to_predict_kwargs(self) -> Dict[str, Any]:
        """
        转换为 model.predict() 的核心参数

        只包含推理相关参数，不包含 I/O 参数

        注意：
        - half/augment/visualize 对 TensorRT 引擎可能导致问题，默认不传
        - 如需这些参数，请使用 to_ultralytics_kwargs()
        """
        kwargs = {
            "conf": self.conf,
            "iou": self.iou,
            "max_det": self.max_det,
            "agnostic_nms": self.agnostic_nms,
            "verbose": False,  # 流水线模式下关闭详细输出
        }

        # classes 只在非 None 时传递
        if self.classes is not None:
            kwargs["classes"] = self.classes

        return kwargs


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("YOLOInferConfig 演示")
    print("=" * 80)

    # 1. 创建默认配置
    print("\n1. 创建默认配置：")
    config = YOLOInferConfig()
    print(f"  conf: {config.conf}")
    print(f"  iou: {config.iou}")
    print(f"  half: {config.half}")
    print(f"  max_det: {config.max_det}")

    # 2. 创建自定义配置
    print("\n2. 创建自定义配置：")
    config = YOLOInferConfig(
        model="best.pt",
        conf=0.5,
        iou=0.6,
        classes=[0, 1, 2],
        half=True
    )
    print(f"  model: {config.model}")
    print(f"  conf: {config.conf}")
    print(f"  classes: {config.classes}")

    # 3. 转换为 predict 参数
    print("\n3. 转换为 predict 参数：")
    kwargs = config.to_predict_kwargs()
    print(f"  参数数量: {len(kwargs)}")
    for k, v in kwargs.items():
        print(f"    {k}: {v}")

    # 4. 获取字段分组
    print("\n4. 字段分组：")
    groups = config.get_field_groups()
    for group, fields in groups.items():
        print(f"  {group}: {len(fields)} 个字段")

    print("\n✅ 演示完成！")