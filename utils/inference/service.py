# utils/inference/service.py
"""
推理服务：统一编排推理流程

职责：
- 配置管理：加载、合并、验证配置
- 模型管理：解析路径、加载模型
- 流水线管理：创建、运行流水线
- 日志记录：系统信息、配置信息、运行结果
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from ultralytics import YOLO

from utils.config.base import ProjectConfig
from utils.config.infer_model import YOLOInferConfig
from utils.config.pipeline_model import PipelineConfig
from utils.config.generator import ConfigGenerator
from utils.config.loaders import YAMLLoader, CLILoader
from utils.config.merge import ConfigMerger

# 工具模块
from utils.common.logging_utils import get_logger

# 路径配置（处理可能不存在的变量）
try:
    from utils.common.paths import CHECKPOINTS_DIR
except ImportError:
    CHECKPOINTS_DIR = Path("models/checkpoints")

try:
    from utils.common.paths import PRETRAINED_MODELS_DIR
except ImportError:
    PRETRAINED_MODELS_DIR = Path("models/pretrained")

try:
    from utils.common.paths import CONFIGS_DIR
except ImportError:
    CONFIGS_DIR = Path("configs")

# 可选模块（不存在时提供默认实现）
try:
    from utils.common.system_utils import log_device_info
except ImportError:
    def log_device_info(logger):
        """默认实现：记录基本系统信息"""
        import platform
        try:
            import torch
            cuda_info = f"CUDA: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CUDA: 不可用"
        except:
            cuda_info = "CUDA: 未知"
        logger.info(f"系统: {platform.system()} {platform.release()}")
        logger.info(f"Python: {platform.python_version()}")
        logger.info(cuda_info)

from .pipeline import YOLOPipeline, PipelineStats


# ============================================================================
# 推理结果数据类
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

class InferService:
    """
    推理服务：统一管理推理流程

    职责：
    - 配置管理：加载 infer.yaml 和 pipeline.yaml，合并 CLI 参数
    - 模型管理：解析模型路径，加载模型
    - 流水线管理：创建并运行 YOLOPipeline
    - 日志记录：系统信息、配置信息

    Example:
        >>> from utils.config.base import ProjectConfig
        >>> from utils.inference.service import InferService
        >>>
        >>> # 创建服务
        >>> project_config = ProjectConfig()
        >>> service = InferService(project_config)
        >>>
        >>> # 运行推理
        >>> result = service.run(
        ...     infer_yaml="infer.yaml",
        ...     pipeline_yaml="pipeline.yaml",
        ...     cli_args={"conf": 0.5, "source": "0"}
        ... )
        >>> print(result.summary())
    """

    def __init__(self, project_config: Optional[ProjectConfig] = None):
        """
        Args:
            project_config: 项目路径配置（None 则使用默认）
        """
        self.project_config = project_config if project_config is not None else ProjectConfig()

        # 配置系统组件
        self.generator = ConfigGenerator()
        self.infer_merger = ConfigMerger(track_sources=True)
        self.pipeline_merger = ConfigMerger(track_sources=True)

        # 路径配置
        self.checkpoints_dir = CHECKPOINTS_DIR
        self.pretrained_dir = PRETRAINED_MODELS_DIR
        self.configs_dir = CONFIGS_DIR

        # 当前状态
        self.logger: Optional[logging.Logger] = None
        self.infer_config: Optional[YOLOInferConfig] = None
        self.pipeline_config: Optional[PipelineConfig] = None
        self.model: Optional[YOLO] = None
        self._model_names: Dict[int, str] = {}  # 缓存模型类别名，避免重复访问

    # ========================================================================
    # 公开接口
    # ========================================================================

    def run(
            self,
            infer_yaml: Optional[str] = "infer.yaml",
            pipeline_yaml: Optional[str] = "pipeline.yaml",
            cli_args: Optional[Dict[str, Any]] = None,
            model_path: Optional[str] = None,
    ) -> InferResult:
        """
        执行完整的推理流程

        Args:
            infer_yaml: YOLO 推理配置文件路径
            pipeline_yaml: 流水线配置文件路径
            cli_args: 命令行参数字典
            model_path: 模型路径（可直接指定，优先级最高）

        Returns:
            推理结果
        """
        start_time = datetime.now()

        try:
            # 1. 拆分 CLI 参数
            infer_cli, pipeline_cli = self._split_cli_args(cli_args or {})

            # 2. 加载配置
            self.infer_config = self._load_infer_config(infer_yaml, infer_cli)
            self.pipeline_config = self._load_pipeline_config(pipeline_yaml, pipeline_cli)

            # 如果直接指定了模型路径，覆盖配置
            if model_path:
                self.infer_config.model = model_path

            # 3. 初始化日志
            self._setup_logger()

            # 4. 记录信息
            self.logger.info("=" * 70)
            self.logger.info("YOLO 推理流水线".center(60))
            self.logger.info("=" * 70)

            self._log_system_info()
            self._log_config_info()

            # 5. 加载模型
            self.logger.info("-" * 70)
            self.logger.info("加载模型".center(60))
            self.logger.info("-" * 70)

            self.model = self._load_model()

            # 6. 创建并运行流水线
            self.logger.info("-" * 70)
            self.logger.info("启动流水线".center(60))
            self.logger.info("-" * 70)

            self.logger.info("Controls:")
            self.logger.info("  Space: Pause/Resume")
            self.logger.info("  Q/ESC: Quit")
            self.logger.info("")

            stats = self._run_pipeline()

            # 7. 记录结果
            run_time = (datetime.now() - start_time).total_seconds()

            self.logger.info("-" * 70)
            self.logger.info("推理完成".center(60))
            self.logger.info("-" * 70)
            self._log_stats(stats)

            return InferResult(
                success=True,
                stats=stats,
                model_path=str(self.infer_config.model),
                source=self.pipeline_config.source,
                run_time=run_time
            )

        except KeyboardInterrupt:
            self.logger.info("\n用户中断")
            return InferResult(
                success=False,
                error="用户中断"
            )

        except Exception as e:
            if self.logger:
                self.logger.error(f"推理失败: {e}", exc_info=True)

            return InferResult(
                success=False,
                error=str(e)
            )

    def run_quick(
            self,
            model_path: str,
            source: str = "0",
            show: bool = True,
            **kwargs
    ) -> InferResult:
        """
        快速推理（不使用配置文件）

        Args:
            model_path: 模型路径
            source: 输入源
            show: 是否显示画面
            **kwargs: 其他参数（会自动分配到 infer 或 pipeline）

        Returns:
            推理结果
        """
        cli_args = {
            "model": model_path,
            "source": source,
            "show": show,
            **kwargs
        }

        return self.run(cli_args=cli_args)

    # ========================================================================
    # 配置加载
    # ========================================================================

    def _load_infer_config(
            self,
            yaml_path: Optional[str],
            cli_args: Optional[Dict[str, Any]]
    ) -> YOLOInferConfig:
        """加载 YOLO 推理配置"""
        # 解析路径
        if yaml_path:
            yaml_path = Path(yaml_path)
            if not yaml_path.is_absolute():
                yaml_path = self.configs_dir / yaml_path

            # 不存在则生成
            if not yaml_path.exists():
                print(f"推理配置不存在，自动生成: {yaml_path}")
                self.generator.generate(
                    YOLOInferConfig,
                    yaml_path,
                    overwrite=False,
                    title="YOLO 推理配置"
                )

        # 加载 YAML
        yaml_config = {}
        if yaml_path and yaml_path.exists():
            loader = YAMLLoader()
            yaml_config = loader.load(yaml_path)

        # 合并配置
        return self.infer_merger.merge(
            YOLOInferConfig,
            yaml_config=yaml_config,
            cli_config=cli_args or {}
        )

    def _load_pipeline_config(
            self,
            yaml_path: Optional[str],
            cli_args: Optional[Dict[str, Any]]
    ) -> PipelineConfig:
        """加载流水线配置"""
        # 解析路径
        if yaml_path:
            yaml_path = Path(yaml_path)
            if not yaml_path.is_absolute():
                yaml_path = self.configs_dir / yaml_path

            # 不存在则生成
            if not yaml_path.exists():
                print(f"流水线配置不存在，自动生成: {yaml_path}")
                self.generator.generate(
                    PipelineConfig,
                    yaml_path,
                    overwrite=False,
                    title="流水线配置"
                )

        # 加载 YAML
        yaml_config = {}
        if yaml_path and yaml_path.exists():
            loader = YAMLLoader()
            yaml_config = loader.load(yaml_path)

        # 合并配置
        return self.pipeline_merger.merge(
            PipelineConfig,
            yaml_config=yaml_config,
            cli_config=cli_args or {}
        )

    def _split_cli_args(self, cli_args: Dict[str, Any]) -> tuple:
        """
        拆分 CLI 参数到 infer 和 pipeline

        Args:
            cli_args: 混合的 CLI 参数

        Returns:
            (infer_args, pipeline_args)
        """
        # 获取各配置类的字段名
        infer_fields = set(YOLOInferConfig.model_fields.keys())
        pipeline_fields = set(PipelineConfig.model_fields.keys())

        infer_args = {}
        pipeline_args = {}

        for key, value in cli_args.items():
            # 转换连字符为下划线
            key = key.replace("-", "_")

            if key in pipeline_fields:
                pipeline_args[key] = value
            elif key in infer_fields:
                infer_args[key] = value
            else:
                # 未知参数，尝试两边都加
                # 实际会由 Pydantic 忽略
                infer_args[key] = value
                pipeline_args[key] = value

        return infer_args, pipeline_args

    # ========================================================================
    # 模型管理
    # ========================================================================

    def _load_model(self) -> YOLO:
        """加载 YOLO 模型"""
        model_path = self.infer_config.model or "yolo11n.pt"
        resolved_path = self._resolve_model_path(model_path)

        self.logger.info(f"模型路径: {resolved_path}")

        # 加载模型（不访问任何属性，避免触发 TensorRT 重复初始化）
        model = YOLO(resolved_path, task="detect")

        return model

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

        # 原路径（可能是 yolo11n.pt 这种官方模型名）
        return model_path

    # ========================================================================
    # 流水线管理
    # ========================================================================

    def _run_pipeline(self) -> PipelineStats:
        """运行流水线"""
        # 获取摄像头配置
        camera_config = None
        if self.pipeline_config.is_camera_source():
            camera_config = self.pipeline_config.get_camera_config()

        # 标签名：从配置获取，如果没配置则为 None（运行时从 result.names 获取）
        label_names = self.pipeline_config.label_names

        # 创建流水线
        pipeline = YOLOPipeline(
            model=self.model,
            source=self.pipeline_config.source,
            batch_size=self.pipeline_config.batch_size,
            warmup_frames=self.pipeline_config.warmup_frames,
            show=self.pipeline_config.show,
            window_name=self.pipeline_config.window_name,
            beautify=self.pipeline_config.beautify,
            use_chinese=self.pipeline_config.use_chinese,
            show_fps=self.pipeline_config.show_fps,
            camera_config=camera_config,
            label_names=label_names,  # 使用提取的标签名
            label_mapping=self.pipeline_config.label_mapping,
            color_mapping=self.pipeline_config.get_color_mapping_tuple(),
            reader_queue_size=self.pipeline_config.reader_queue_size,
            renderer_input_queue_size=self.pipeline_config.renderer_input_queue_size,
            renderer_output_queue_size=self.pipeline_config.renderer_output_queue_size,
            display_queue_size=self.pipeline_config.display_queue_size,
        )

        # 获取推理参数
        predict_kwargs = self.infer_config.to_predict_kwargs()

        self.logger.info(f"输入源: {self.pipeline_config.source}")
        self.logger.info(f"批次大小: {self.pipeline_config.batch_size}")
        self.logger.info(f"置信度: {self.infer_config.conf}")
        self.logger.info(f"IoU: {self.infer_config.iou}")
        self.logger.info("")

        # 运行
        return pipeline.run(predict_kwargs=predict_kwargs)

    # ========================================================================
    # 日志管理
    # ========================================================================

    def _setup_logger(self):
        """初始化日志"""
        self.logger = get_logger(
            base_path=self.project_config.logs_dir,
            log_type="infer",
            log_level=logging.INFO,
        )

    def _log_system_info(self):
        """记录系统信息"""
        self.logger.info("系统信息".center(60))
        self.logger.info("-" * 70)
        log_device_info(self.logger)

    def _log_config_info(self):
        """记录配置信息"""
        self.logger.info("-" * 70)
        self.logger.info("推理配置".center(60))
        self.logger.info("-" * 70)

        # YOLO 推理参数
        for key in ["model", "conf", "iou", "max_det", "half", "device"]:
            value = getattr(self.infer_config, key, None)
            meta = self.infer_merger.get_metadata(key)
            source = meta.source.value if meta else "未知"
            self.logger.info(f"  {key}: {value}  (来源: {source})")

        self.logger.info("")
        self.logger.info("流水线配置".center(60))
        self.logger.info("-" * 70)

        # 流水线参数
        for key in ["source", "batch_size", "show", "beautify", "use_chinese"]:
            value = getattr(self.pipeline_config, key, None)
            meta = self.pipeline_merger.get_metadata(key)
            source = meta.source.value if meta else "未知"
            self.logger.info(f"  {key}: {value}  (来源: {source})")

    def _log_stats(self, stats: PipelineStats):
        """记录统计信息"""
        self.logger.info(f"推理 FPS: {stats.inference_fps:.1f}")
        self.logger.info(f"循环 FPS: {stats.loop_fps:.1f}")
        self.logger.info(f"读帧 FPS: {stats.read_fps:.1f}")
        self.logger.info(f"渲染 FPS: {stats.render_fps:.1f}")
        self.logger.info(f"总帧数: {stats.total_frames}")
        self.logger.info(f"有效帧数: {stats.valid_frames}")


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
        beautify: 是否美化可视化
        **kwargs: 其他参数

    Returns:
        推理结果
    """
    service = InferService()
    return service.run_quick(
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
    print("=" * 80)
    print("InferService 演示")
    print("=" * 80)

    print("\n注意：实际运行需要安装 ultralytics 和准备模型文件")
    print("\n用法示例：")
    print("""
    from utils.inference.service import InferService
    from utils.config.base import ProjectConfig

    # 方式 1：使用配置文件
    project_config = ProjectConfig()
    service = InferService(project_config)
    result = service.run(
        infer_yaml="infer.yaml",
        pipeline_yaml="pipeline.yaml",
        cli_args={"conf": 0.5, "source": "0"}
    )

    # 方式 2：快速推理
    result = service.run_quick(
        model_path="best.pt",
        source="0",
        show=True,
        conf=0.5
    )

    # 方式 3：便捷函数
    from utils.inference.service import run_inference
    result = run_inference(
        model_path="best.pt",
        source="0",
        conf=0.5
    )

    print(result.summary())
    """)