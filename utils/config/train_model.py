# utils/config/train_models.py
"""
YOLO 训练配置模型
"""

from __future__ import annotations

from typing import Any, List, Optional, Union

from pydantic import Field, field_validator, model_validator

from utils.config.base import BaseConfig


class YOLOTrainConfig(BaseConfig):
    """
    YOLO 训练配置：继承 BaseConfig + 添加训练特定参数。

    字段分组：
    - 训练控制：epochs, time, patience, resume, close_mosaic, multi_scale, fraction, freeze
    - 优化器配置：optimizer, lr0, lrf, momentum, weight_decay, cos_lr
    - 学习率预热：warmup_epochs, warmup_momentum, warmup_bias_lr
    - 损失权重：box, cls, dfl, pose, kobj, nbs
    - 数据增强-颜色：hsv_h, hsv_s, hsv_v, bgr
    - 数据增强-几何：degrees, translate, scale, shear, perspective, flipud, fliplr
    - 数据增强-拼接：mosaic, mixup, copy_paste
    - 验证和输出：val, plots, save_period
    - 任务特定：overlap_mask, mask_ratio, dropout, copy_paste_mode, auto_augment, erasing
    - 高级设置：compile, profile, pretrained, single_cls, classes, augmentations
    """

    # ========================================================================
    # 训练控制
    # ========================================================================

    epochs: int = Field(
        default=100,
        ge=1,
        description="训练总轮数",
        json_schema_extra={
            "group": "训练控制",
            "examples": [50, 100, 200, 300],
            "tips": [
                "小数据集: 50-100 轮",
                "中等数据集: 100-200 轮",
                "大数据集/工业检测: 200-300 轮",
                "过拟合风险时可减少轮数"
            ],
            "yaml_comment": "训练总轮数（epoch）"
        }
    )

    time: Optional[float] = Field(
        default=None,
        gt=0,
        description="最长训练时间（小时）",
        json_schema_extra={
            "group": "训练控制",
            "examples": [1.0, 2.5, 12.0, 24.0],
            "tips": [
                "限制最长训练时间（小时）",
                "设置后可提前终止训练",
                "适合有时间限制的场景",
                "None 表示不限制"
            ],
            "yaml_comment": "最长训练时间（小时，None=不限制）"
        }
    )

    patience: int = Field(
        default=100,
        ge=0,
        description="Early Stopping 耐心值",
        json_schema_extra={
            "group": "训练控制",
            "examples": [50, 100, 150],
            "tips": [
                "多少轮无提升后停止训练",
                "0 表示禁用 Early Stopping",
                "建议设为 epochs 的 30-50%",
                "小数据集可设小一些（50）"
            ],
            "yaml_comment": "Early Stopping 耐心值（0=禁用）"
        }
    )

    resume: bool = Field(
        default=False,
        description="恢复训练",
        json_schema_extra={
            "group": "训练控制",
            "examples": [False, True],
            "tips": [
                "True: 从最近的检查点恢复",
                "False: 从头开始训练",
                "需要已有 last.pt 检查点",
                "恢复时会保留优化器状态"
            ],
            "yaml_comment": "是否从检查点恢复训练"
        }
    )

    close_mosaic: int = Field(
        default=10,
        ge=0,
        description="关闭 Mosaic 的轮数",
        json_schema_extra={
            "group": "训练控制",
            "examples": [0, 10, 15],
            "tips": [
                "最后 N 轮关闭 mosaic 增强",
                "有助于模型适应真实分布",
                "0 表示不关闭",
                "建议 10-15 轮"
            ],
            "yaml_comment": "最后 N 轮关闭 mosaic（0=不关闭）"
        }
    )

    multi_scale: bool = Field(
        default=False,
        description="多尺度训练",
        json_schema_extra={
            "group": "训练控制",
            "examples": [False, True],
            "tips": [
                "True: 随机改变输入尺寸（±50%）",
                "提升模型对不同尺度的鲁棒性",
                "会略微增加训练时间",
                "小目标检测时推荐开启"
            ],
            "yaml_comment": "是否启用多尺度训练"
        }
    )

    fraction: float = Field(
        default=1.0,
        gt=0,
        le=1.0,
        description="训练数据使用比例",
        json_schema_extra={
            "group": "训练控制",
            "examples": [0.1, 0.5, 1.0],
            "tips": [
                "使用多少比例的训练数据",
                "1.0 表示使用全部数据",
                "0.1 表示使用 10% 数据",
                "调试时可设为小值快速验证"
            ],
            "yaml_comment": "训练数据使用比例（0-1）"
        }
    )

    freeze: Optional[Union[int, List[int]]] = Field(
        default=None,
        description="冻结层",
        json_schema_extra={
            "group": "训练控制",
            "examples": [None, 10, [0, 1, 2]],
            "tips": [
                "None: 不冻结任何层",
                "int: 冻结前 N 层（如 10）",
                "list: 冻结指定层索引",
                "迁移学习时使用"
            ],
            "yaml_comment": "冻结层（None/int/list）"
        }
    )

    # ========================================================================
    # 优化器配置
    # ========================================================================

    optimizer: str = Field(
        default="auto",
        description="优化器类型",
        json_schema_extra={
            "group": "优化器配置",
            "examples": ["auto", "SGD", "Adam", "AdamW", "NAdam", "RAdam"],
            "tips": [
                "auto: 自动选择（推荐）",
                "SGD: 传统随机梯度下降",
                "Adam: 自适应学习率",
                "AdamW: Adam + 权重衰减",
                "小数据集推荐 AdamW"
            ],
            "yaml_comment": "优化器（auto/SGD/Adam/AdamW）"
        }
    )

    lr0: float = Field(
        default=0.01,
        gt=0,
        description="初始学习率",
        json_schema_extra={
            "group": "优化器配置",
            "examples": [0.001, 0.01, 0.1],
            "tips": [
                "SGD 推荐: 0.01",
                "Adam/AdamW 推荐: 0.001",
                "大 batch 可适当增大",
                "小 batch 需适当减小"
            ],
            "yaml_comment": "初始学习率"
        }
    )

    lrf: float = Field(
        default=0.01,
        gt=0,
        description="最终学习率比例",
        json_schema_extra={
            "group": "优化器配置",
            "examples": [0.01, 0.1, 0.2],
            "tips": [
                "最终学习率 = lr0 * lrf",
                "0.01 表示衰减到初始的 1%",
                "配合余弦退火使用",
                "一般保持默认值即可"
            ],
            "yaml_comment": "最终学习率比例（final_lr = lr0 * lrf）"
        }
    )

    momentum: float = Field(
        default=0.937,
        gt=0,
        lt=1.0,
        description="SGD 动量 / Adam beta1",
        json_schema_extra={
            "group": "优化器配置",
            "examples": [0.9, 0.937, 0.95],
            "tips": [
                "SGD 动量参数",
                "Adam 优化器的 beta1",
                "一般保持默认值",
                "增大可提高稳定性"
            ],
            "yaml_comment": "动量参数"
        }
    )

    weight_decay: float = Field(
        default=0.0005,
        ge=0,
        description="权重衰减（L2 正则化）",
        json_schema_extra={
            "group": "优化器配置",
            "examples": [0.0, 0.0001, 0.0005, 0.001],
            "tips": [
                "防止过拟合",
                "小数据集可增大（0.001）",
                "大数据集可减小（0.0001）",
                "0 表示不使用正则化"
            ],
            "yaml_comment": "权重衰减（L2 正则）"
        }
    )

    cos_lr: bool = Field(
        default=False,
        description="余弦学习率调度",
        json_schema_extra={
            "group": "优化器配置",
            "examples": [False, True],
            "tips": [
                "True: 使用余弦退火",
                "False: 使用线性退火",
                "余弦退火通常效果更好",
                "长训练周期推荐开启"
            ],
            "yaml_comment": "是否使用余弦学习率调度"
        }
    )

    # ========================================================================
    # 学习率预热
    # ========================================================================

    warmup_epochs: float = Field(
        default=3.0,
        ge=0,
        description="预热轮数",
        json_schema_extra={
            "group": "学习率预热",
            "examples": [0.0, 1.0, 3.0, 5.0],
            "tips": [
                "前 N 轮逐渐增加学习率",
                "避免初期震荡",
                "3-5 轮通常足够",
                "0 表示禁用预热"
            ],
            "yaml_comment": "学习率预热轮数"
        }
    )

    warmup_momentum: float = Field(
        default=0.8,
        ge=0,
        le=1.0,
        description="预热初始动量",
        json_schema_extra={
            "group": "学习率预热",
            "examples": [0.5, 0.8, 0.9],
            "tips": [
                "预热阶段的初始动量值",
                "逐渐增加到 momentum",
                "一般保持默认值",
                "与 warmup_epochs 配合使用"
            ],
            "yaml_comment": "预热阶段初始动量"
        }
    )

    warmup_bias_lr: float = Field(
        default=0.1,
        ge=0,
        description="预热 bias 学习率",
        json_schema_extra={
            "group": "学习率预热",
            "examples": [0.0, 0.1, 0.2],
            "tips": [
                "预热阶段 bias 层的学习率",
                "通常设为 lr0 的 10 倍",
                "一般保持默认值",
                "与 warmup_epochs 配合使用"
            ],
            "yaml_comment": "预热阶段 bias 学习率"
        }
    )

    # ========================================================================
    # 损失权重
    # ========================================================================

    box: float = Field(
        default=7.5,
        ge=0,
        description="Box Loss 权重",
        json_schema_extra={
            "group": "损失权重",
            "examples": [5.0, 7.5, 10.0],
            "tips": [
                "边界框回归损失权重",
                "定位不准时可增大",
                "一般保持默认值",
                "与 cls、dfl 配合调整"
            ],
            "yaml_comment": "Box Loss 权重"
        }
    )

    cls: float = Field(
        default=0.5,
        ge=0,
        description="Cls Loss 权重",
        json_schema_extra={
            "group": "损失权重",
            "examples": [0.3, 0.5, 1.0],
            "tips": [
                "分类损失权重",
                "类别混淆严重时可增大",
                "一般保持默认值",
                "与 box、dfl 配合调整"
            ],
            "yaml_comment": "Cls Loss 权重"
        }
    )

    dfl: float = Field(
        default=1.5,
        ge=0,
        description="DFL Loss 权重",
        json_schema_extra={
            "group": "损失权重",
            "examples": [1.0, 1.5, 2.0],
            "tips": [
                "Distribution Focal Loss 权重",
                "改善边界框质量",
                "一般保持默认值",
                "YOLO v8+ 使用"
            ],
            "yaml_comment": "DFL Loss 权重"
        }
    )

    pose: float = Field(
        default=12.0,
        ge=0,
        description="Pose Loss 权重（姿态任务）",
        json_schema_extra={
            "group": "损失权重",
            "examples": [10.0, 12.0, 15.0],
            "tips": [
                "仅姿态估计任务使用",
                "关键点定位损失权重",
                "检测任务时不生效",
                "一般保持默认值"
            ],
            "yaml_comment": "Pose Loss 权重（仅姿态任务）"
        }
    )

    kobj: float = Field(
        default=2.0,
        ge=0,
        description="Keypoint Obj Loss 权重（姿态任务）",
        json_schema_extra={
            "group": "损失权重",
            "examples": [1.0, 2.0, 3.0],
            "tips": [
                "仅姿态估计任务使用",
                "关键点置信度损失权重",
                "检测任务时不生效",
                "一般保持默认值"
            ],
            "yaml_comment": "Keypoint Obj Loss 权重（仅姿态任务）"
        }
    )

    nbs: int = Field(
        default=64,
        ge=1,
        description="标称批次大小",
        json_schema_extra={
            "group": "损失权重",
            "examples": [16, 32, 64],
            "tips": [
                "用于损失归一化",
                "与实际 batch 可以不同",
                "影响损失缩放",
                "一般保持默认值 64"
            ],
            "yaml_comment": "标称批次大小（损失归一化）"
        }
    )

    # ========================================================================
    # 数据增强 - 颜色
    # ========================================================================

    hsv_h: float = Field(
        default=0.015,
        ge=0.0,
        le=1.0,
        description="色调扰动",
        json_schema_extra={
            "group": "数据增强-颜色",
            "examples": [0.0, 0.015, 0.05],
            "tips": [
                "HSV 色调随机扰动幅度",
                "0 表示禁用",
                "0.015 为轻度增强",
                "光照变化大时可增大"
            ],
            "yaml_comment": "色调扰动（0-1）"
        }
    )

    hsv_s: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="饱和度扰动",
        json_schema_extra={
            "group": "数据增强-颜色",
            "examples": [0.0, 0.5, 0.7],
            "tips": [
                "HSV 饱和度随机扰动幅度",
                "0 表示禁用",
                "0.7 为中等增强",
                "颜色鲜艳程度变化大时可增大"
            ],
            "yaml_comment": "饱和度扰动（0-1）"
        }
    )

    hsv_v: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description="亮度扰动",
        json_schema_extra={
            "group": "数据增强-颜色",
            "examples": [0.0, 0.3, 0.4],
            "tips": [
                "HSV 亮度随机扰动幅度",
                "0 表示禁用",
                "0.4 为中等增强",
                "明暗变化大时可增大"
            ],
            "yaml_comment": "亮度扰动（0-1）"
        }
    )

    bgr: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="BGR 通道翻转概率",
        json_schema_extra={
            "group": "数据增强-颜色",
            "examples": [0.0, 0.1, 0.5],
            "tips": [
                "RGB ↔ BGR 随机翻转",
                "0 表示禁用",
                "增强颜色鲁棒性",
                "一般不需要开启"
            ],
            "yaml_comment": "BGR 通道翻转概率（0-1）"
        }
    )

    # ========================================================================
    # 数据增强 - 几何
    # ========================================================================

    degrees: float = Field(
        default=0.0,
        ge=0.0,
        le=180.0,
        description="随机旋转角度",
        json_schema_extra={
            "group": "数据增强-几何",
            "examples": [0.0, 10.0, 30.0],
            "tips": [
                "随机旋转的最大角度",
                "0 表示禁用",
                "物体方向多样时可增大",
                "建议 10-30 度"
            ],
            "yaml_comment": "随机旋转角度（0-180）"
        }
    )

    translate: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="随机平移比例",
        json_schema_extra={
            "group": "数据增强-几何",
            "examples": [0.0, 0.1, 0.2],
            "tips": [
                "图像平移的最大比例",
                "0 表示禁用",
                "0.1 表示最多平移 10%",
                "增强位置鲁棒性"
            ],
            "yaml_comment": "随机平移比例（0-1）"
        }
    )

    scale: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="随机缩放增益",
        json_schema_extra={
            "group": "数据增强-几何",
            "examples": [0.0, 0.3, 0.5],
            "tips": [
                "图像缩放的增益范围",
                "0 表示禁用",
                "0.5 表示 0.5-1.5 倍缩放",
                "增强尺度鲁棒性"
            ],
            "yaml_comment": "随机缩放增益（0-1）"
        }
    )

    shear: float = Field(
        default=0.0,
        ge=-180.0,
        le=180.0,
        description="随机错切角度",
        json_schema_extra={
            "group": "数据增强-几何",
            "examples": [0.0, 2.0, 5.0],
            "tips": [
                "图像错切变换的角度",
                "0 表示禁用",
                "一般不需要太大",
                "建议 0-5 度"
            ],
            "yaml_comment": "随机错切角度（-180到180）"
        }
    )

    perspective: float = Field(
        default=0.0,
        ge=0.0,
        le=0.001,
        description="随机透视变换",
        json_schema_extra={
            "group": "数据增强-几何",
            "examples": [0.0, 0.0001, 0.0005],
            "tips": [
                "透视变换的幅度",
                "0 表示禁用",
                "模拟视角变化",
                "一般保持较小值"
            ],
            "yaml_comment": "透视变换幅度（0-0.001）"
        }
    )

    flipud: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="上下翻转概率",
        json_schema_extra={
            "group": "数据增强-几何",
            "examples": [0.0, 0.5],
            "tips": [
                "图像上下翻转的概率",
                "0 表示禁用",
                "物体上下对称时可开启",
                "大多数情况保持 0"
            ],
            "yaml_comment": "上下翻转概率（0-1）"
        }
    )

    fliplr: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="左右翻转概率",
        json_schema_extra={
            "group": "数据增强-几何",
            "examples": [0.0, 0.5, 1.0],
            "tips": [
                "图像左右翻转的概率",
                "0.5 表示 50% 概率翻转",
                "物体左右对称时推荐开启",
                "常用的数据增强手段"
            ],
            "yaml_comment": "左右翻转概率（0-1）"
        }
    )

    # ========================================================================
    # 数据增强 - 拼接混合
    # ========================================================================

    mosaic: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Mosaic 增强概率",
        json_schema_extra={
            "group": "数据增强-拼接",
            "examples": [0.0, 0.5, 1.0],
            "tips": [
                "4 张图拼接成一张",
                "1.0 表示总是使用",
                "增强小目标检测",
                "训练后期会自动关闭（close_mosaic）"
            ],
            "yaml_comment": "Mosaic 增强概率（0-1）"
        }
    )

    mixup: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="MixUp 增强概率",
        json_schema_extra={
            "group": "数据增强-拼接",
            "examples": [0.0, 0.1, 0.15],
            "tips": [
                "两张图混合",
                "0 表示禁用",
                "0.1-0.15 为合理范围",
                "可提升泛化能力"
            ],
            "yaml_comment": "MixUp 增强概率（0-1）"
        }
    )

    copy_paste: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Copy-Paste 增强概率（分割）",
        json_schema_extra={
            "group": "数据增强-拼接",
            "examples": [0.0, 0.1, 0.5],
            "tips": [
                "仅实例分割任务使用",
                "复制粘贴实例到其他图像",
                "0 表示禁用",
                "检测任务时不生效"
            ],
            "yaml_comment": "Copy-Paste 概率（仅分割，0-1）"
        }
    )

    # ========================================================================
    # 验证和输出
    # ========================================================================

    val: bool = Field(
        default=True,
        description="训练期间验证",
        json_schema_extra={
            "group": "验证和输出",
            "examples": [True, False],
            "tips": [
                "True: 每轮后在验证集上评估",
                "False: 不验证（快速调试）",
                "正式训练必须开启",
                "用于监控过拟合"
            ],
            "yaml_comment": "是否在训练期间验证"
        }
    )

    plots: bool = Field(
        default=True,
        description="生成训练曲线图",
        json_schema_extra={
            "group": "验证和输出",
            "examples": [False, True],
            "tips": [
                "True: 生成损失曲线、mAP 曲线等",
                "False: 不生成（节省时间）",
                "正式训练推荐开启",
                "保存在输出目录"
            ],
            "yaml_comment": "是否生成训练可视化图"
        }
    )

    save_period: int = Field(
        default=-1,
        description="检查点保存周期",
        json_schema_extra={
            "group": "验证和输出",
            "examples": [-1, 10, 20, 50],
            "tips": [
                "-1: 只保存 last.pt 和 best.pt",
                ">0: 每 N 轮保存一次检查点",
                "长时间训练推荐开启",
                "避免意外中断丢失进度"
            ],
            "yaml_comment": "检查点保存周期（-1=禁用）"
        }
    )

    # ========================================================================
    # 任务特定参数
    # ========================================================================

    overlap_mask: bool = Field(
        default=True,
        description="合并重叠 Mask（分割）",
        json_schema_extra={
            "group": "任务特定",
            "examples": [True, False],
            "tips": [
                "仅实例分割任务使用",
                "True: 合并重叠的 mask",
                "False: 保持独立 mask",
                "检测任务时不生效"
            ],
            "yaml_comment": "是否合并重叠 mask（仅分割）"
        }
    )

    mask_ratio: int = Field(
        default=4,
        ge=1,
        description="Mask 下采样率（分割）",
        json_schema_extra={
            "group": "任务特定",
            "examples": [2, 4, 8],
            "tips": [
                "仅实例分割任务使用",
                "mask 的下采样倍数",
                "4 表示 1/4 分辨率",
                "检测任务时不生效"
            ],
            "yaml_comment": "Mask 下采样率（仅分割）"
        }
    )

    dropout: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Dropout 比例（分类）",
        json_schema_extra={
            "group": "任务特定",
            "examples": [0.0, 0.2, 0.5],
            "tips": [
                "仅分类任务使用",
                "防止过拟合",
                "0 表示禁用",
                "检测任务时不生效"
            ],
            "yaml_comment": "Dropout 比例（仅分类，0-1）"
        }
    )

    copy_paste_mode: str = Field(
        default="flip",
        description="Copy-Paste 模式（分割）",
        json_schema_extra={
            "group": "任务特定",
            "examples": ["flip", "mixup"],
            "tips": [
                "仅实例分割任务使用",
                "flip: 翻转模式",
                "mixup: 混合模式",
                "配合 copy_paste 使用"
            ],
            "yaml_comment": "Copy-Paste 模式（flip/mixup，仅分割）"
        }
    )

    auto_augment: str = Field(
        default="randaugment",
        description="自动增强策略（分类）",
        json_schema_extra={
            "group": "任务特定",
            "examples": ["randaugment", "autoaugment", "augmix"],
            "tips": [
                "仅分类任务使用",
                "randaugment: 随机增强",
                "autoaugment: 自动增强",
                "augmix: 混合增强"
            ],
            "yaml_comment": "自动增强策略（仅分类）"
        }
    )

    erasing: float = Field(
        default=0.4,
        ge=0.0,
        le=0.9,
        description="随机擦除概率（分类）",
        json_schema_extra={
            "group": "任务特定",
            "examples": [0.0, 0.2, 0.4],
            "tips": [
                "仅分类任务使用",
                "随机擦除图像区域",
                "0 表示禁用",
                "增强遮挡鲁棒性"
            ],
            "yaml_comment": "随机擦除概率（仅分类，0-0.9）"
        }
    )

    # ========================================================================
    # 高级设置
    # ========================================================================

    pretrained: Union[bool, str] = Field(
        default=True,
        description="预训练权重",
        json_schema_extra={
            "group": "高级设置",
            "examples": [True, False, "path/to/weights.pt"],
            "tips": [
                "True: 使用官方预训练权重",
                "False: 从头训练",
                "str: 自定义权重路径",
                "小数据集强烈推荐使用预训练"
            ],
            "yaml_comment": "预训练权重（True/False/path）"
        }
    )

    single_cls: bool = Field(
        default=False,
        description="单类训练模式",
        json_schema_extra={
            "group": "高级设置",
            "examples": [False, True],
            "tips": [
                "True: 将多类数据集视为单类",
                "False: 正常多类训练",
                "特殊场景使用",
                "一般保持 False"
            ],
            "yaml_comment": "是否单类训练"
        }
    )

    classes: Optional[List[int]] = Field(
        default=None,
        description="训练指定类别",
        json_schema_extra={
            "group": "高级设置",
            "examples": [None, [0], [0, 1, 2]],
            "tips": [
                "None: 训练所有类别",
                "list: 只训练指定类别 ID",
                "过滤其他类别",
                "多类数据集只用部分类别时使用"
            ],
            "yaml_comment": "训练指定类别（None/[0,1,2]）"
        }
    )

    compile: Union[bool, str] = Field(
        default=False,
        description="模型编译（PyTorch 2.0+）",
        json_schema_extra={
            "group": "高级设置",
            "examples": [False, True, "default"],
            "tips": [
                "False: 不编译",
                "True: 编译加速（推荐）",
                "PyTorch 2.0+ 支持",
                "首次编译会较慢"
            ],
            "yaml_comment": "是否编译模型（PyTorch 2.0+）"
        }
    )
    task: str = Field(
        default="detect",
        description="任务类型",
        json_schema_extra={
            "group": "核心参数",
            "examples": ["detect", "segment", "classify", "pose", "obb"],
            "tips": [
                "detect: 目标检测",
                "segment: 实例分割",
                "classify: 图像分类",
                "pose: 姿态估计",
                "obb: 旋转框检测"
            ],
            "yaml_comment": "任务类型（detect/segment/classify/pose/obb）"
        }
    )
    profile: bool = Field(
        default=False,
        description="速度分析",
        json_schema_extra={
            "group": "高级设置",
            "examples": [False, True],
            "tips": [
                "True: 进行 ONNX/TensorRT 速度分析",
                "False: 不分析",
                "用于性能优化",
                "训练时一般不需要"
            ],
            "yaml_comment": "是否进行速度分析"
        }
    )

    augmentations: Optional[List[Any]] = Field(
        default=None,
        description="自定义增强（Albumentations）",
        json_schema_extra={
            "group": "高级设置",
            "examples": [None],
            "tips": [
                "None: 使用默认增强",
                "list: 自定义 Albumentations 变换",
                "高级用户使用",
                "需要安装 albumentations"
            ],
            "yaml_comment": "自定义增强（高级用户）"
        }
    )

    # ========================================================================
    # 验证器
    # ========================================================================

    @field_validator("copy_paste_mode")
    @classmethod
    def _validate_copy_paste_mode(cls, v: str) -> str:
        """验证 copy_paste_mode 参数"""
        if v not in {"flip", "mixup"}:
            raise ValueError("copy_paste_mode 必须是 'flip' 或 'mixup'")
        return v

    @field_validator("compile")
    @classmethod
    def _validate_compile(cls, v: Union[bool, str]) -> Union[bool, str]:
        """标准化 compile 参数"""
        if isinstance(v, str):
            return v.strip()
        return v

    @model_validator(mode="after")
    def _cross_field_validation(self) -> "YOLOTrainConfig":
        """跨字段验证"""
        # save_period 和 save 的一致性
        if not self.save and self.save_period > 0:
            raise ValueError("save=False 时不应设置 save_period > 0")

        # close_mosaic 和 mosaic 的逻辑检查（只警告）
        if self.close_mosaic > 0 and self.mosaic == 0.0:
            import warnings
            warnings.warn(
                "mosaic=0.0 但设置了 close_mosaic > 0，"
                "close_mosaic 将不会生效",
                UserWarning
            )

        return self


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("YOLOTrainConfig 演示")
    print("=" * 80)

    # 1. 创建默认配置
    print("\n1. 创建默认配置：")
    config = YOLOTrainConfig()
    print(f"  epochs: {config.epochs}")
    print(f"  batch: {config.batch}")
    print(f"  lr0: {config.lr0}")
    print(f"  optimizer: {config.optimizer}")

    # 2. 创建自定义配置
    print("\n2. 创建自定义配置：")
    config = YOLOTrainConfig(
        model="yolo11n.pt",
        data="data.yaml",
        epochs=200,
        batch=32,
        imgsz=640,
        lr0=0.001,
        optimizer="AdamW"
    )
    print(f"  model: {config.model}")
    print(f"  epochs: {config.epochs}")
    print(f"  optimizer: {config.optimizer}")

    # 3. 获取字段分组
    print("\n3. 字段分组：")
    groups = config.get_field_groups()
    for group, fields in groups.items():
        print(f"  {group}: {len(fields)} 个字段")

    # 4. 获取字段元数据
    print("\n4. 字段元数据示例（epochs）：")
    metadata = config.get_field_metadata("epochs")
    print(f"  描述: {metadata['description']}")
    print(f"  示例: {metadata['examples']}")
    print(f"  提示: {metadata['tips'][0]}")

    # 5. 转换为 Ultralytics 参数
    print("\n5. 转换为 Ultralytics 参数（部分）：")
    kwargs = config.to_ultralytics_kwargs()
    print(f"  包含 {len(kwargs)} 个参数")
    print(f"  epochs: {kwargs.get('epochs')}")
    print(f"  lr0: {kwargs.get('lr0')}")
    print(f"  optimizer: {kwargs.get('optimizer')}")

    # 6. 验证器测试
    print("\n6. 验证器测试：")

    # 测试错误情况
    print("\n  测试 copy_paste_mode='invalid'（应报错）：")
    try:
        config = YOLOTrainConfig(copy_paste_mode="invalid")
        print("  ✗ 未检测到错误")
    except Exception as e:
        print(f"  ✓ 正确捕获错误: {str(e)[:50]}...")

    # 测试警告情况
    print("\n  测试 mosaic=0 + close_mosaic=10（应警告）：")
    try:
        config = YOLOTrainConfig(mosaic=0.0, close_mosaic=10)
        print("  ✓ 创建成功（带警告）")
    except Exception as e:
        print(f"  ✗ 错误: {e}")

    print("\n✅ 演示完成！")