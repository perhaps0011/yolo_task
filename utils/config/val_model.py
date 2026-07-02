# utils/config/val_model.py
"""
YOLO 验证配置模型
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Union

from pydantic import Field, field_validator, model_validator

from utils.config.base import BaseConfig


class YOLOValConfig(BaseConfig):
    """
    YOLO 验证配置：继承 BaseConfig + 添加验证特定参数。

    字段分组：
    - 核心参数：model, data（继承自 BaseConfig）
    - 验证控制：split, conf, iou, max_det
    - 评估设置：half, plots, save_json, save_hybrid
    - 输出配置：project, name（继承自 BaseConfig）
    """

    # ========================================================================
    # 验证控制
    # ========================================================================

    split: str = Field(
        default="val",
        description="数据集划分",
        json_schema_extra={
            "group": "验证控制",
            "examples": ["val", "test", "train"],
            "tips": [
                "val: 使用验证集（默认）",
                "test: 使用测试集",
                "train: 使用训练集（调试用）",
                "需要数据集配置中定义对应划分"
            ],
            "yaml_comment": "数据集划分（val/test/train）"
        }
    )

    conf: Optional[float] = Field(
        default=0.001,
        ge=0.0,
        le=1.0,
        description="置信度阈值",
        json_schema_extra={
            "group": "验证控制",
            "examples": [0.001, 0.25, 0.5],
            "tips": [
                "验证时通常设为 0.001（捕获所有预测）",
                "用于计算 mAP 等指标",
                "不影响最终模型，仅影响评估",
                "推理时建议使用更高阈值（0.25-0.5）"
            ],
            "yaml_comment": "置信度阈值（验证时建议 0.001）"
        }
    )

    iou: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="NMS IoU 阈值",
        json_schema_extra={
            "group": "验证控制",
            "examples": [0.5, 0.6, 0.7],
            "tips": [
                "NMS（非极大值抑制）的 IoU 阈值",
                "值越高，保留越多重叠框",
                "COCO 标准: 0.6",
                "密集目标场景可提高到 0.7"
            ],
            "yaml_comment": "NMS IoU 阈值"
        }
    )

    max_det: int = Field(
        default=300,
        ge=1,
        description="每张图最大检测数",
        json_schema_extra={
            "group": "验证控制",
            "examples": [100, 300, 1000],
            "tips": [
                "每张图像最多保留的检测框数量",
                "COCO 默认: 300",
                "密集目标场景可增加",
                "过大会影响速度"
            ],
            "yaml_comment": "每张图最大检测数"
        }
    )

    # ========================================================================
    # 评估设置
    # ========================================================================

    half: bool = Field(
        default=True,
        description="半精度推理",
        json_schema_extra={
            "group": "评估设置",
            "examples": [True, False],
            "tips": [
                "True: 使用 FP16 半精度（快 + 省显存）",
                "False: 使用 FP32 全精度",
                "现代 GPU 推荐开启",
                "CPU 验证时自动禁用"
            ],
            "yaml_comment": "是否使用半精度推理"
        }
    )

    plots: bool = Field(
        default=True,
        description="生成评估图表",
        json_schema_extra={
            "group": "评估设置",
            "examples": [True, False],
            "tips": [
                "True: 生成混淆矩阵、PR 曲线等",
                "False: 不生成图表",
                "建议首次验证时开启",
                "批量验证时可关闭以加速"
            ],
            "yaml_comment": "是否生成评估图表"
        }
    )

    save_json: bool = Field(
        default=True,
        description="保存 COCO JSON 结果",
        json_schema_extra={
            "group": "评估设置",
            "examples": [False, True],
            "tips": [
                "True: 保存 COCO 格式的预测结果",
                "False: 不保存 JSON",
                "用于 COCO 官方评估工具",
                "提交比赛时需要开启"
            ],
            "yaml_comment": "是否保存 COCO JSON 格式结果"
        }
    )

    save_hybrid: bool = Field(
        default=False,
        description="保存混合标签",
        json_schema_extra={
            "group": "评估设置",
            "examples": [False, True],
            "tips": [
                "True: 保存混合标签（预测 + 真实）",
                "False: 不保存",
                "用于调试和分析",
                "一般保持 False"
            ],
            "yaml_comment": "是否保存混合标签"
        }
    )

    # ========================================================================
    # 任务特定参数（分割/姿态）
    # ========================================================================

    mask_ratio: int = Field(
        default=4,
        ge=1,
        description="掩码下采样比例（分割）",
        json_schema_extra={
            "group": "任务特定",
            "examples": [1, 2, 4],
            "tips": [
                "仅实例分割任务使用",
                "掩码相对于原图的下采样倍数",
                "4 表示 1/4 分辨率",
                "值越小精度越高但速度越慢"
            ],
            "yaml_comment": "掩码下采样比例（仅分割任务）"
        }
    )

    overlap_mask: bool = Field(
        default=True,
        description="重叠掩码（分割）",
        json_schema_extra={
            "group": "任务特定",
            "examples": [True, False],
            "tips": [
                "仅实例分割任务使用",
                "True: 允许掩码重叠",
                "False: 掩码不重叠",
                "一般保持 True"
            ],
            "yaml_comment": "是否允许掩码重叠（仅分割任务）"
        }
    )

    # ========================================================================
    # 高级设置
    # ========================================================================

    dnn: bool = Field(
        default=False,
        description="使用 OpenCV DNN",
        json_schema_extra={
            "group": "高级设置",
            "examples": [False, True],
            "tips": [
                "True: 使用 OpenCV DNN 后端",
                "False: 使用 PyTorch（默认）",
                "DNN 适合边缘设备部署",
                "一般保持 False"
            ],
            "yaml_comment": "是否使用 OpenCV DNN 后端"
        }
    )

    task: str = Field(
        default="detect_val",
        description="任务类型/输出目录名",
        json_schema_extra={
            "group": "核心参数",
            "examples": ["detect_val", "segment_val", "detect", "segment", "pose_val"],
            "tips": [
                "决定输出目录: runs/{task}/",
                "可自定义名称，如 detect_val、segment_test",
                "也可用标准名称: detect、segment、classify、pose、obb"
            ],
            "yaml_comment": "任务类型/输出目录名（如 detect_val）"
        }
    )

    # ========================================================================
    # 验证器
    # ========================================================================

    @field_validator("split")
    @classmethod
    def _validate_split(cls, v: str) -> str:
        """验证数据集划分"""
        valid_splits = {"train", "val", "test"}
        if v not in valid_splits:
            raise ValueError(
                f"split 必须是 {valid_splits} 之一，当前值: {v}"
            )
        return v

    @model_validator(mode="after")
    def _cross_field_validation(self) -> "YOLOValConfig":
        """跨字段验证"""
        # 任务特定参数警告（支持 segment、segment_val 等包含 segment 的名称）
        if "segment" not in self.task:
            if self.mask_ratio != 4:
                warnings.warn(
                    f"mask_ratio 仅对 segment 相关任务有效，"
                    f"当前任务: {self.task}",
                    UserWarning
                )

        return self

    # ========================================================================
    # 工具方法
    # ========================================================================

    def to_ultralytics_kwargs(self) -> Dict[str, Any]:
        """
        转换为 Ultralytics 验证参数字典。

        Returns:
            可直接传递给 model.val(**kwargs) 的参数字典
        """
        d = self.model_dump(exclude_none=True)

        # 移除框架级参数
        d.pop("verbose", None)
        d.pop("task", None)  # task 通过模型自动推断

        return d


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("YOLOValConfig 演示")
    print("=" * 80)

    # 1. 创建默认配置
    print("\n1. 创建默认配置：")
    config = YOLOValConfig()
    print(f"  split: {config.split}")
    print(f"  conf: {config.conf}")
    print(f"  iou: {config.iou}")
    print(f"  half: {config.half}")

    # 2. 创建自定义配置
    print("\n2. 创建自定义配置：")
    config = YOLOValConfig(
        model="best.pt",
        data="data.yaml",
        split="test",
        conf=0.001,
        iou=0.7,
        plots=True
    )
    print(f"  model: {config.model}")
    print(f"  split: {config.split}")
    print(f"  iou: {config.iou}")

    # 3. 获取字段分组
    print("\n3. 字段分组：")
    groups = config.get_field_groups()
    for group, fields in groups.items():
        print(f"  {group}: {len(fields)} 个字段")

    # 4. 转换为 Ultralytics 参数
    print("\n4. 转换为 Ultralytics 参数：")
    kwargs = config.to_ultralytics_kwargs()
    print(f"  包含 {len(kwargs)} 个参数")
    for key in ["data", "split", "conf", "iou"]:
        if key in kwargs:
            print(f"  {key}: {kwargs[key]}")

    # 5. 验证器测试
    print("\n5. 验证器测试：")

    # 测试错误情况
    print("\n  测试 split='invalid'（应报错）：")
    try:
        config = YOLOValConfig(split="invalid")
        print("  ✗ 未检测到错误")
    except Exception as e:
        print(f"  ✓ 正确捕获错误: {str(e)[:50]}...")

    print("\n✅ 演示完成！")