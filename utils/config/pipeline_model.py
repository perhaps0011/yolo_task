# utils/config/pipeline_model.py
"""
流水线配置模型

定义推理流水线的参数，与 YOLO 推理参数分离。
包括：输入源、摄像头配置、显示配置、队列配置、标签配置等。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, Field, field_validator, model_validator


class CameraSettings(BaseModel):
    """摄像头设置（嵌套配置）"""
    width: int = Field(default=1280, ge=1, description="摄像头宽度")
    height: int = Field(default=720, ge=1, description="摄像头高度")
    fps: int = Field(default=60, ge=1, description="摄像头帧率")
    backend: str = Field(default="msmf", description="摄像头后端")


class QueueSettings(BaseModel):
    """队列设置（嵌套配置）"""
    reader_size: int = Field(default=2, ge=1, description="读帧队列大小")
    renderer_input_size: int = Field(default=8, ge=1, description="渲染输入队列大小")
    renderer_output_size: int = Field(default=2, ge=1, description="渲染输出队列大小")
    display_size: int = Field(default=2, ge=1, description="显示队列大小")


class PipelineConfig(BaseModel):
    """
    流水线配置

    字段分组：
    - 输入源：source, camera_*
    - 流水线参数：batch_size, warmup_frames
    - 显示配置：show, window_name, beautify, use_chinese, show_fps
    - 队列配置：queue_*
    - 标签配置：label_names, label_mapping, color_mapping
    """

    # ========================================================================
    # 输入源配置
    # ========================================================================

    source: str = Field(
        default="0",
        description="输入源",
        json_schema_extra={
            "group": "输入源",
            "examples": ["0", "1", "video.mp4", "./images/"],
            "tips": [
                "数字字符串: 摄像头 ID（如 '0', '1'）",
                "视频路径: 支持 mp4, avi 等格式",
                "图片路径: 单张图片",
                "文件夹路径: 图片序列"
            ],
            "yaml_comment": "输入源（摄像头ID/视频路径/图片路径）"
        }
    )

    # 摄像头配置（扁平化，便于 YAML 配置）
    camera_width: int = Field(
        default=1280,
        ge=1,
        description="摄像头宽度",
        json_schema_extra={
            "group": "输入源",
            "examples": [640, 1280, 1920],
            "tips": ["仅摄像头输入有效"],
            "yaml_comment": "摄像头宽度（仅摄像头有效）"
        }
    )

    camera_height: int = Field(
        default=720,
        ge=1,
        description="摄像头高度",
        json_schema_extra={
            "group": "输入源",
            "examples": [480, 720, 1080],
            "tips": ["仅摄像头输入有效"],
            "yaml_comment": "摄像头高度（仅摄像头有效）"
        }
    )

    camera_fps: int = Field(
        default=60,
        ge=1,
        description="摄像头帧率",
        json_schema_extra={
            "group": "输入源",
            "examples": [30, 60, 90, 120],
            "tips": [
                "仅摄像头输入有效",
                "实际帧率取决于摄像头支持"
            ],
            "yaml_comment": "摄像头帧率（仅摄像头有效）"
        }
    )

    camera_backend: str = Field(
        default="msmf",
        description="摄像头后端",
        json_schema_extra={
            "group": "输入源",
            "examples": ["msmf", "dshow", "v4l2", "auto"],
            "tips": [
                "Windows: msmf（推荐）或 dshow",
                "Linux: v4l2",
                "auto: 自动选择"
            ],
            "yaml_comment": "摄像头后端（msmf/dshow/v4l2）"
        }
    )

    # ========================================================================
    # 流水线参数
    # ========================================================================

    batch_size: int = Field(
        default=1,
        ge=1,
        description="批次大小",
        json_schema_extra={
            "group": "流水线参数",
            "examples": [1, 2, 4, 8],
            "tips": [
                "每次推理处理的帧数",
                "增大可提高 GPU 利用率",
                "但会增加延迟"
            ],
            "yaml_comment": "批次大小（每次推理的帧数）"
        }
    )

    warmup_frames: int = Field(
        default=30,
        ge=0,
        description="预热帧数",
        json_schema_extra={
            "group": "流水线参数",
            "examples": [0, 30, 100],
            "tips": [
                "预热期间不计入性能统计",
                "用于排除启动时的不稳定数据"
            ],
            "yaml_comment": "预热帧数（不计入性能统计）"
        }
    )

    # ========================================================================
    # 显示配置
    # ========================================================================

    show: bool = Field(
        default=True,
        description="是否显示画面",
        json_schema_extra={
            "group": "显示配置",
            "examples": [True, False],
            "tips": [
                "True: 显示推理结果窗口",
                "False: 无界面运行（适合服务器）"
            ],
            "yaml_comment": "是否显示画面"
        }
    )

    window_name: str = Field(
        default="YOLO Pipeline",
        description="窗口名称",
        json_schema_extra={
            "group": "显示配置",
            "examples": ["YOLO Pipeline", "Detection"],
            "tips": ["显示窗口的标题"],
            "yaml_comment": "显示窗口名称"
        }
    )

    beautify: bool = Field(
        default=True,
        description="美化可视化",
        json_schema_extra={
            "group": "显示配置",
            "examples": [True, False],
            "tips": [
                "True: 使用美化可视化器（圆角框、渐变等）",
                "False: 使用 YOLO 默认可视化"
            ],
            "yaml_comment": "是否使用美化可视化器"
        }
    )

    use_chinese: bool = Field(
        default=True,
        description="使用中文标签",
        json_schema_extra={
            "group": "显示配置",
            "examples": [True, False],
            "tips": [
                "True: 显示中文标签（需配置 label_mapping）",
                "False: 显示英文标签"
            ],
            "yaml_comment": "是否使用中文标签"
        }
    )

    show_fps: bool = Field(
        default=True,
        description="显示 FPS 信息",
        json_schema_extra={
            "group": "显示配置",
            "examples": [True, False],
            "tips": ["在画面上显示帧率信息"],
            "yaml_comment": "是否显示 FPS 信息"
        }
    )

    # ========================================================================
    # 队列配置
    # ========================================================================

    reader_queue_size: int = Field(
        default=2,
        ge=1,
        description="读帧队列大小",
        json_schema_extra={
            "group": "队列配置",
            "examples": [2, 4, 8],
            "tips": [
                "读帧线程到推理线程的队列",
                "过大会增加延迟"
            ],
            "yaml_comment": "读帧队列大小"
        }
    )

    renderer_input_queue_size: int = Field(
        default=8,
        ge=1,
        description="渲染输入队列大小",
        json_schema_extra={
            "group": "队列配置",
            "examples": [4, 8, 16],
            "tips": ["推理线程到渲染线程的队列"],
            "yaml_comment": "渲染输入队列大小"
        }
    )

    renderer_output_queue_size: int = Field(
        default=2,
        ge=1,
        description="渲染输出队列大小",
        json_schema_extra={
            "group": "队列配置",
            "examples": [2, 4],
            "tips": ["渲染线程到显示线程的队列"],
            "yaml_comment": "渲染输出队列大小"
        }
    )

    display_queue_size: int = Field(
        default=2,
        ge=1,
        description="显示队列大小",
        json_schema_extra={
            "group": "队列配置",
            "examples": [2, 4],
            "tips": ["显示线程的缓冲队列"],
            "yaml_comment": "显示队列大小"
        }
    )

    # ========================================================================
    # 标签配置（可选）
    # ========================================================================

    label_names: Optional[List[str]] = Field(
        default=None,
        description="标签名称列表",
        json_schema_extra={
            "group": "标签配置",
            "examples": [None, ["head", "person", "helmet"]],
            "tips": [
                "None: 自动从模型获取",
                "指定列表: 覆盖模型的标签名"
            ],
            "yaml_comment": "标签名称列表（None=从模型自动获取）"
        }
    )

    label_mapping: Optional[Dict[str, str]] = Field(
        default=None,
        description="标签中文映射",
        json_schema_extra={
            "group": "标签配置",
            "examples": [None, {"head": "头部", "person": "人员"}],
            "tips": [
                "None: 不使用中文映射",
                "用于 beautify 模式的中文显示"
            ],
            "yaml_comment": "标签中文映射（用于美化显示）"
        }
    )

    color_mapping: Optional[Dict[str, List[int]]] = Field(
        default=None,
        description="标签颜色映射",
        json_schema_extra={
            "group": "标签配置",
            "examples": [None, {"head": [255, 128, 0], "person": [0, 255, 0]}],
            "tips": [
                "None: 使用默认颜色",
                "BGR 格式: [B, G, R]",
                "用于 beautify 模式"
            ],
            "yaml_comment": "标签颜色映射（BGR格式）"
        }
    )

    # ========================================================================
    # 验证器
    # ========================================================================

    @field_validator("camera_backend")
    @classmethod
    def _validate_backend(cls, v: str) -> str:
        """验证摄像头后端"""
        valid_backends = {"msmf", "dshow", "v4l2", "auto", ""}
        v_lower = v.lower()
        if v_lower not in valid_backends:
            # 不报错，只是警告，因为可能有其他有效的后端
            pass
        return v_lower if v_lower != "auto" else ""

    @field_validator("color_mapping", mode="before")
    @classmethod
    def _validate_color_mapping(cls, v):
        """验证颜色映射格式"""
        if v is None:
            return v
        if isinstance(v, dict):
            result = {}
            for k, color in v.items():
                if isinstance(color, (list, tuple)) and len(color) == 3:
                    result[k] = list(color)
                else:
                    raise ValueError(f"颜色必须是 [B, G, R] 格式: {k}={color}")
            return result
        raise ValueError(f"color_mapping 必须是字典: {type(v)}")

    # ========================================================================
    # 工具方法
    # ========================================================================

    def get_camera_config(self):
        """
        获取摄像头配置对象

        Returns:
            CameraConfig 实例（需要从 frame_source 导入）
        """
        # 延迟导入，避免循环依赖
        from utils.frame_source import CameraConfig

        return CameraConfig(
            width=self.camera_width,
            height=self.camera_height,
            fps=self.camera_fps,
            backend=self.camera_backend if self.camera_backend else None
        )

    def get_queue_settings(self) -> QueueSettings:
        """获取队列设置"""
        return QueueSettings(
            reader_size=self.reader_queue_size,
            renderer_input_size=self.renderer_input_queue_size,
            renderer_output_size=self.renderer_output_queue_size,
            display_size=self.display_queue_size
        )

    def get_color_mapping_tuple(self) -> Optional[Dict[str, Tuple[int, int, int]]]:
        """获取元组格式的颜色映射"""
        if self.color_mapping is None:
            return None
        return {k: tuple(v) for k, v in self.color_mapping.items()}

    def to_pipeline_kwargs(self) -> Dict[str, Any]:
        """
        转换为流水线构造参数

        Returns:
            可传递给 YOLOPipeline 的参数字典
        """
        return {
            "source": self.source,
            "batch_size": self.batch_size,
            "warmup_frames": self.warmup_frames,
            "show": self.show,
            "window_name": self.window_name,
            "beautify": self.beautify,
            "use_chinese": self.use_chinese,
            "show_fps": self.show_fps,
            "reader_queue_size": self.reader_queue_size,
            "renderer_input_queue_size": self.renderer_input_queue_size,
            "renderer_output_queue_size": self.renderer_output_queue_size,
            "display_queue_size": self.display_queue_size,
            "label_names": self.label_names,
            "label_mapping": self.label_mapping,
            "color_mapping": self.get_color_mapping_tuple(),
        }

    def is_camera_source(self) -> bool:
        """判断是否为摄像头输入"""
        return self.source.isdigit()

    def get_field_groups(self) -> Dict[str, List[str]]:
        """获取字段分组信息"""
        groups: Dict[str, List[str]] = {}

        for field_name, field_info in self.__class__.model_fields.items():
            extra = field_info.json_schema_extra or {}
            group = extra.get("group", "其他")
            if group not in groups:
                groups[group] = []
            groups[group].append(field_name)

        return groups

    def get_field_metadata(self, field_name: str) -> Dict[str, Any]:
        """获取字段的完整元数据"""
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
    print("PipelineConfig 演示")
    print("=" * 80)

    # 1. 创建默认配置
    print("\n1. 创建默认配置：")
    config = PipelineConfig()
    print(f"  source: {config.source}")
    print(f"  batch_size: {config.batch_size}")
    print(f"  show: {config.show}")
    print(f"  beautify: {config.beautify}")

    # 2. 创建自定义配置
    print("\n2. 创建自定义配置：")
    config = PipelineConfig(
        source="0",
        camera_width=1920,
        camera_height=1080,
        batch_size=4,
        beautify=True,
        label_mapping={
            "head": "头部",
            "person": "人员"
        },
        color_mapping={
            "head": [255, 128, 0],
            "person": [0, 255, 0]
        }
    )
    print(f"  camera: {config.camera_width}x{config.camera_height}")
    print(f"  label_mapping: {config.label_mapping}")
    print(f"  color_mapping: {config.color_mapping}")

    # 3. 转换为流水线参数
    print("\n3. 转换为流水线参数：")
    kwargs = config.to_pipeline_kwargs()
    print(f"  参数数量: {len(kwargs)}")
    for k, v in list(kwargs.items())[:5]:
        print(f"    {k}: {v}")
    print("    ...")

    # 4. 判断输入源类型
    print("\n4. 判断输入源类型：")
    print(f"  source='0' 是摄像头: {config.is_camera_source()}")

    config2 = PipelineConfig(source="video.mp4")
    print(f"  source='video.mp4' 是摄像头: {config2.is_camera_source()}")

    # 5. 获取字段分组
    print("\n5. 字段分组：")
    groups = config.get_field_groups()
    for group, fields in groups.items():
        print(f"  {group}: {len(fields)} 个字段")

    print("\n✅ 演示完成！")
