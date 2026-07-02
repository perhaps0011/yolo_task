# utils/inference/service_v0.py
"""
推理服务（简化版）

职责：
- 加载配置
- 加载模型
- 运行流水线
- 输出结果

设计原则：
- 顺序执行，无异步
- 代码简洁，易于理解
- 保留核心功能
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from ultralytics import YOLO

from utils.config.base import ProjectConfig
from utils.config.infer_model import YOLOInferConfig
from utils.config.pipeline_model import PipelineConfig
from utils.config.loaders import YAMLLoader

# 路径配置
try:
    from utils.common.paths import CHECKPOINTS_DIR, PRETRAINED_MODELS_DIR, CONFIGS_DIR
except ImportError:
    CHECKPOINTS_DIR = Path("models/checkpoints")
    PRETRAINED_MODELS_DIR = Path("models/pretrained")
    CONFIGS_DIR = Path("configs")

from .pipeline_v0 import YOLOPipelineV0, PipelineStats

# ============================================================================
# 默认配置（写死的映射）
# ============================================================================

# 标签映射：英文 → 中文
DEFAULT_LABEL_MAPPING = {
    "person": "人员",
    "head": "头部",
    "reflective_vest": "反光背心",
    "safety_helmet": "安全帽",
    "ordinary_clothes": "普通衣服",
}

# 颜色映射：标签 → BGR颜色
DEFAULT_COLOR_MAPPING = {
    "person": (255, 128, 0),  # 橙色
    "head": (255, 255, 0),  # 青色
    "reflective_vest": (0, 255, 0),  # 绿色
    "safety_helmet": (0, 255, 255),  # 黄色
    "ordinary_clothes": (0, 0, 255),  # 红色
}

# 标签列表
DEFAULT_LABEL_NAMES = ["person", "head", "reflective_vest", "safety_helmet", "ordinary_clothes"]


# ============================================================================
# 推理结果
# ============================================================================

@dataclass
class InferResult:
    """推理结果"""
    success: bool
    stats: Optional[PipelineStats] = None
    model_path: Optional[str] = None
    source: Optional[str] = None
    run_time: Optional[float] = None
    error: Optional[str] = None

    def summary(self) -> str:
        """生成结果摘要"""
        if not self.success:
            return f"推理失败: {self.error}"

        lines = [
            "推理结果摘要",
            "=" * 40,
            f"模型: {self.model_path}",
            f"输入源: {self.source}",
        ]

        if self.stats:
            lines.extend([
                f"推理 FPS: {self.stats.inference_fps:.1f}",
                f"循环 FPS: {self.stats.loop_fps:.1f}",
                f"总帧数: {self.stats.total_frames}",
                f"有效帧数: {self.stats.valid_frames}",
            ])

        if self.run_time:
            lines.append(f"运行时间: {self.run_time:.2f}s")

        return "\n".join(lines)


# ============================================================================
# 推理服务
# ============================================================================

class InferServiceV0:
    """
    推理服务（简化版）

    流程：
    1. 加载配置（YAML + CLI 参数）
    2. 解析并加载模型
    3. 创建并运行流水线
    4. 返回结果

    Example:
        >>> service = InferServiceV0()
        >>> result = service.run(
        ...     model_path="best.pt",
        ...     source="0",
        ...     conf=0.5
        ... )
        >>> print(result.summary())
    """

    def __init__(self, project_config: Optional[ProjectConfig] = None):
        """
        Args:
            project_config: 项目配置（可选）
        """
        self.project_config = project_config or ProjectConfig()
        self.checkpoints_dir = CHECKPOINTS_DIR
        self.pretrained_dir = PRETRAINED_MODELS_DIR
        self.configs_dir = CONFIGS_DIR

    def run(
            self,
            model_path: str,
            source: str = "0",
            conf: float = 0.25,
            iou: float = 0.45,
            show: bool = True,
            beautify: bool = True,
            use_chinese: bool = True,
            warmup_frames: int = 30,
            **kwargs
    ) -> InferResult:
        """
        运行推理

        Args:
            model_path: 模型路径
            source: 输入源（摄像头ID 或 视频路径）
            conf: 置信度阈值
            iou: NMS IoU 阈值
            show: 是否显示画面
            beautify: 是否美化绘制
            use_chinese: 是否使用中文标签
            warmup_frames: 预热帧数
            **kwargs: 其他参数

        Returns:
            推理结果
        """
        start_time = datetime.now()

        try:
            # ==============================================================
            # 1. 打印配置信息
            # ==============================================================
            print("=" * 60)
            print("YOLO 推理服务 V0".center(60))
            print("=" * 60)
            print(f"模型: {model_path}")
            print(f"输入源: {source}")
            print(f"置信度: {conf}")
            print(f"IoU: {iou}")
            print(f"显示: {show}")
            print(f"美化: {beautify}")
            print("-" * 60)

            # ==============================================================
            # 2. 加载模型
            # ==============================================================
            resolved_path = self._resolve_model_path(model_path)
            print(f"加载模型: {resolved_path}")
            model = YOLO(resolved_path, task="detect")

            # ==============================================================
            # 3. 准备摄像头配置
            # ==============================================================
            camera_config = None
            if self._is_camera_source(source):
                from utils.frame_source import CameraConfig
                camera_config = CameraConfig(
                    width=kwargs.get("camera_width", 1280),
                    height=kwargs.get("camera_height", 720),
                    fps=kwargs.get("camera_fps", 60),
                    backend=kwargs.get("camera_backend", "auto")
                )

            # ==============================================================
            # 4. 创建流水线
            # ==============================================================
            # 使用默认映射，或者用户传入的覆盖
            label_names = kwargs.get("label_names") or DEFAULT_LABEL_NAMES
            label_mapping = kwargs.get("label_mapping") or DEFAULT_LABEL_MAPPING
            color_mapping = kwargs.get("color_mapping") or DEFAULT_COLOR_MAPPING

            pipeline = YOLOPipelineV0(
                model=model,
                source=source,
                warmup_frames=warmup_frames,
                show=show,
                beautify=beautify,
                use_chinese=use_chinese,
                show_fps=kwargs.get("show_fps", True),
                camera_config=camera_config,
                label_names=label_names,
                label_mapping=label_mapping,
                color_mapping=color_mapping,
            )

            # ==============================================================
            # 5. 运行流水线
            # ==============================================================
            predict_kwargs = {
                "conf": conf,
                "iou": iou,
                "verbose": False,
            }

            # 添加可选参数
            if "max_det" in kwargs:
                predict_kwargs["max_det"] = kwargs["max_det"]
            if "classes" in kwargs:
                predict_kwargs["classes"] = kwargs["classes"]
            if "half" in kwargs:
                predict_kwargs["half"] = kwargs["half"]
            if "device" in kwargs:
                predict_kwargs["device"] = kwargs["device"]

            stats = pipeline.run(predict_kwargs=predict_kwargs)

            # ==============================================================
            # 6. 返回结果
            # ==============================================================
            run_time = (datetime.now() - start_time).total_seconds()

            print("-" * 60)
            print("推理完成".center(60))
            print("-" * 60)

            return InferResult(
                success=True,
                stats=stats,
                model_path=resolved_path,
                source=source,
                run_time=run_time
            )

        except KeyboardInterrupt:
            print("\n用户中断")
            return InferResult(success=False, error="用户中断")

        except Exception as e:
            import traceback
            traceback.print_exc()
            return InferResult(success=False, error=str(e))

    def run_with_config(
            self,
            infer_yaml: str = "infer.yaml",
            pipeline_yaml: str = "pipeline.yaml",
            cli_args: Optional[Dict[str, Any]] = None
    ) -> InferResult:
        """
        使用配置文件运行推理

        Args:
            infer_yaml: 推理配置文件
            pipeline_yaml: 流水线配置文件
            cli_args: CLI 参数（覆盖配置文件）

        Returns:
            推理结果
        """
        cli_args = cli_args or {}

        # 加载配置
        infer_config = self._load_yaml_config(infer_yaml, YOLOInferConfig)
        pipeline_config = self._load_yaml_config(pipeline_yaml, PipelineConfig)

        # CLI 参数覆盖
        model_path = cli_args.get("model", infer_config.model)
        source = cli_args.get("source", pipeline_config.source)
        conf = cli_args.get("conf", infer_config.conf)
        iou = cli_args.get("iou", infer_config.iou)
        show = cli_args.get("show", pipeline_config.show)
        beautify = cli_args.get("beautify", pipeline_config.beautify)
        use_chinese = cli_args.get("use_chinese", pipeline_config.use_chinese)
        warmup_frames = cli_args.get("warmup_frames", pipeline_config.warmup_frames)

        # 运行
        return self.run(
            model_path=model_path,
            source=source,
            conf=conf,
            iou=iou,
            show=show,
            beautify=beautify,
            use_chinese=use_chinese,
            warmup_frames=warmup_frames,
            # 其他参数
            max_det=cli_args.get("max_det", infer_config.max_det),
            classes=cli_args.get("classes", infer_config.classes),
            half=cli_args.get("half", infer_config.half),
            device=cli_args.get("device", infer_config.device),
            camera_width=cli_args.get("camera_width", pipeline_config.camera_width),
            camera_height=cli_args.get("camera_height", pipeline_config.camera_height),
            camera_fps=cli_args.get("camera_fps", pipeline_config.camera_fps),
            camera_backend=cli_args.get("camera_backend", pipeline_config.camera_backend),
            label_names=pipeline_config.label_names,
            label_mapping=pipeline_config.label_mapping,
            color_mapping=pipeline_config.get_color_mapping_tuple() if hasattr(pipeline_config,
                                                                               'get_color_mapping_tuple') else None,
        )

    def _resolve_model_path(self, model_path: str) -> str:
        """
        解析模型路径

        搜索顺序：
        1. 绝对路径
        2. checkpoints 目录
        3. pretrained 目录
        4. 原路径（让 YOLO 自己处理）
        """
        path = Path(model_path)

        # 绝对路径
        if path.is_absolute() and path.exists():
            return str(path)

        # checkpoints 目录
        checkpoint_path = self.checkpoints_dir / model_path
        if checkpoint_path.exists():
            return str(checkpoint_path)

        # pretrained 目录
        pretrained_path = self.pretrained_dir / model_path
        if pretrained_path.exists():
            return str(pretrained_path)

        # 原路径
        return model_path

    def _load_yaml_config(self, yaml_file: str, config_class):
        """加载 YAML 配置"""
        yaml_path = self.configs_dir / yaml_file
        if yaml_path.exists():
            loader = YAMLLoader()
            data = loader.load(yaml_path)
            return config_class(**data)
        return config_class()

    @staticmethod
    def _is_camera_source(source: str) -> bool:
        """判断是否为摄像头源"""
        return source.isdigit()


# ============================================================================
# 便捷函数
# ============================================================================

def run_inference(
        model_path: str,
        source: str = "0",
        conf: float = 0.25,
        show: bool = True,
        beautify: bool = True,
        **kwargs
) -> InferResult:
    """
    便捷推理函数

    Args:
        model_path: 模型路径
        source: 输入源
        conf: 置信度阈值
        show: 是否显示画面
        beautify: 是否美化绘制
        **kwargs: 其他参数

    Returns:
        推理结果

    Example:
        >>> result = run_inference("best.pt", source="0", conf=0.5)
        >>> print(result.summary())
    """
    service = InferServiceV0()
    return service.run(
        model_path=model_path,
        source=source,
        conf=conf,
        show=show,
        beautify=beautify,
        **kwargs
    )


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("InferServiceV0 - 简化同步版推理服务")
    print("=" * 60)
    print("""
用法示例：

    from service_v0 import InferServiceV0, run_inference

    # 方式 1：直接调用
    service = InferServiceV0()
    result = service.run(
        model_path="best.pt",
        source="0",
        conf=0.5,
        show=True,
        beautify=True
    )
    print(result.summary())

    # 方式 2：使用配置文件
    result = service.run_with_config(
        infer_yaml="infer.yaml",
        pipeline_yaml="pipeline.yaml",
        cli_args={"conf": 0.5, "source": "0"}
    )

    # 方式 3：便捷函数
    result = run_inference("best.pt", source="0", conf=0.5)
    """)