# utils/val_service.py
"""
验证服务：统一编排验证流程
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from ultralytics import YOLO

from utils.config.base import ProjectConfig
from utils.config.val_model import YOLOValConfig
from utils.config.generator import ConfigGenerator
from utils.config.loaders import YAMLLoader, CLILoader
from utils.config.merge import ConfigMerger

# 导入工具模块
from utils.common.logging_utils import get_logger
from utils.common.system_utils import log_device_info
from utils.common.datainfo_utils import get_dataset_info
from utils.common.model_utils import rename_log_file
from utils.common.paths import CHECKPOINTS_DIR


# ============================================================================
# 验证结果数据类
# ============================================================================

@dataclass
class ValResult:
    """验证结果"""
    success: bool
    output_dir: Path
    metrics: Dict[str, float] = field(default_factory=dict)
    class_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    speed: Dict[str, float] = field(default_factory=dict)
    val_time: Optional[float] = None
    error: Optional[str] = None

    def summary(self) -> str:
        """生成结果摘要"""
        if not self.success:
            return f"验证失败: {self.error}"

        lines = [
            "验证结果摘要",
            "=" * 40,
            f"mAP50: {self.metrics.get('mAP50', 0):.4f}",
            f"mAP50-95: {self.metrics.get('mAP50-95', 0):.4f}",
            f"Precision: {self.metrics.get('precision', 0):.4f}",
            f"Recall: {self.metrics.get('recall', 0):.4f}",
            f"验证耗时: {self.val_time:.2f}s" if self.val_time else "",
            f"输出目录: {self.output_dir}",
        ]
        return "\n".join(filter(None, lines))


# ============================================================================
# 验证服务
# ============================================================================

class ValService:
    """
    验证服务：统一管理验证流程

    职责：
    - 配置管理：加载、合并、验证配置
    - 环境准备：日志、目录、系统检查
    - 验证编排：加载模型、执行验证、保存结果
    - 信息记录：系统信息、数据集信息、验证结果
    """

    def __init__(self, project_config: Optional[ProjectConfig] = None):
        """
        Args:
            project_config: 项目路径配置（None 则使用默认）
        """
        self.project_config = project_config if project_config is not None else ProjectConfig()

        # 配置系统组件
        self.generator = ConfigGenerator()
        self.merger = ConfigMerger(track_sources=True)

        # 路径配置
        from utils.common.paths import PRETRAINED_MODELS_DIR, CONFIGS_DIR
        self.pretrained_models_dir = PRETRAINED_MODELS_DIR
        self.configs_dir_alt = CONFIGS_DIR

        # 当前验证状态
        self.logger: Optional[logging.Logger] = None
        self.config: Optional[YOLOValConfig] = None
        self.output_dir: Optional[Path] = None

    # ========================================================================
    # 公开接口
    # ========================================================================

    def validate(
            self,
            yaml_path: Optional[str] = None,
            cli_args: Optional[Dict[str, Any]] = None,
            model_path: Optional[str] = None
    ) -> ValResult:
        """
        执行完整的验证流程

        Args:
            yaml_path: YAML 配置文件路径
            cli_args: 命令行参数字典
            model_path: 模型路径（可直接指定，优先级高于配置文件）

        Returns:
            验证结果
        """
        start_time = datetime.now()

        try:
            # 1. 加载配置
            self.config = self.load_config(yaml_path, cli_args)

            # 如果直接指定了模型路径，覆盖配置
            if model_path:
                self.config.model = model_path

            # 2. 初始化日志
            self._setup_logger()

            # 3. 记录系统信息
            self.logger.info("开始验证".center(60))
            self.logger.info("=" * 70)

            self._log_system_info()
            self._log_config_info()
            self._log_dataset_info()

            # 4. 执行验证
            self.logger.info("启动 YOLO 验证".center(60))
            self.logger.info("=" * 70)

            model, results = self._run_validation()

            # 5. 解析验证结果
            self.logger.info("=" * 70)
            self.logger.info("验证完成".center(60))
            self.logger.info("=" * 70)

            result = self._parse_results(results, model, start_time)

            # 6. 记录详细结果
            self._log_results(result)

            # 7. 整理输出文件
            self.logger.info("整理输出文件".center(60))
            self.logger.info("=" * 70)

            # 重命名日志文件
            if result.output_dir.exists() and self.config.model:
                model_name = Path(self.config.model).stem
                new_log_path = rename_log_file(
                    logger_instance=self.logger,
                    save_dir=result.output_dir,
                    model_name=model_name
                )
                if new_log_path:
                    self.logger.info(f"日志文件已保存: {new_log_path}")

            # 8. 输出最终信息
            self.logger.info(f"验证耗时: {result.val_time:.2f} 秒")
            self.logger.info(f"输出目录: {result.output_dir}")
            self.logger.info("=" * 70)

            return result

        except Exception as e:
            if self.logger:
                self.logger.error(f"验证失败: {e}", exc_info=True)

            return ValResult(
                success=False,
                output_dir=self.output_dir or Path("unknown"),
                error=str(e)
            )

    def validate_checkpoint(
            self,
            checkpoint_path: str,
            data_yaml: Optional[str] = None,
            split: str = "val",
            **kwargs
    ) -> ValResult:
        """
        快速验证单个检查点

        Args:
            checkpoint_path: 检查点路径（best.pt / last.pt）
            data_yaml: 数据集配置文件（None 则从配置加载）
            split: 数据集划分（val/test/train）
            **kwargs: 其他验证参数

        Returns:
            验证结果
        """
        cli_args = {
            "model": checkpoint_path,
            "split": split,
            **kwargs
        }

        if data_yaml:
            cli_args["data"] = data_yaml

        return self.validate(cli_args=cli_args)

    def validate_multiple(
            self,
            model_paths: List[str],
            data_yaml: Optional[str] = None,
            **kwargs
    ) -> List[ValResult]:
        """
        批量验证多个模型

        Args:
            model_paths: 模型路径列表
            data_yaml: 数据集配置文件
            **kwargs: 其他验证参数

        Returns:
            验证结果列表
        """
        results = []

        for model_path in model_paths:
            self.logger.info(f"验证模型: {model_path}")
            result = self.validate_checkpoint(
                checkpoint_path=model_path,
                data_yaml=data_yaml,
                **kwargs
            )
            results.append(result)

        return results

    def load_config(
            self,
            yaml_path: Optional[str] = None,
            cli_args: Optional[Dict[str, Any]] = None
    ) -> YOLOValConfig:
        """
        加载并合并配置

        Args:
            yaml_path: YAML 配置文件路径
            cli_args: 命令行参数

        Returns:
            验证后的验证配置
        """
        # 1. 确定配置文件路径
        if yaml_path is None:
            yaml_path = self.project_config.configs_dir / "val.yaml"
        else:
            yaml_path = Path(yaml_path)
            if not yaml_path.is_absolute():
                yaml_path = self.project_config.configs_dir / yaml_path

        # 2. 检查配置文件是否存在，不存在则生成
        if not yaml_path.exists():
            print(f"配置文件不存在，自动生成: {yaml_path}")
            self.generator.generate(
                YOLOValConfig,
                yaml_path,
                overwrite=False,
                title="YOLO 验证配置"
            )
            print(f"✓ 已生成默认配置文件，请根据需要修改后重新运行")
            print(f"  配置文件: {yaml_path}")

        # 3. 加载配置
        yaml_loader = YAMLLoader(config_dir=self.project_config.configs_dir)
        yaml_config = yaml_loader.load(yaml_path)

        cli_loader = CLILoader()
        cli_config = cli_loader.load(cli_args)

        # 4. 合并配置
        config = self.merger.merge(
            YOLOValConfig,
            yaml_config=yaml_config,
            cli_config=cli_config
        )

        # 5. 解析路径
        if config.data:
            config.data = self._resolve_data_path(config.data)

        return config

    # ========================================================================
    # 路径解析
    # ========================================================================

    def _resolve_model_path(self, model: str) -> str:
        """
        解析模型路径

        查找顺序（验证时优先使用训练好的模型）：
        1. 直接路径（绝对路径或相对路径存在）
        2. checkpoints 目录（训练好的模型，优先）
        3. 预训练模型目录
        4. runs 目录下的权重文件

        Args:
            model: 模型文件名或路径

        Returns:
            解析后的完整路径
        """
        model_path = Path(model)

        # 1. 直接路径存在
        if model_path.exists():
            return str(model_path.resolve())

        # 2. checkpoints 目录（训练好的模型，优先查找）
        checkpoint_path = CHECKPOINTS_DIR / model
        if checkpoint_path.exists():
            if self.logger:
                self.logger.info(f"从 checkpoints 目录加载模型: {checkpoint_path}")
            return str(checkpoint_path)

        # 3. 预训练模型目录
        pretrained_path = self.pretrained_models_dir / model
        if pretrained_path.exists():
            if self.logger:
                self.logger.info(f"从预训练目录加载模型: {pretrained_path}")
            return str(pretrained_path)

        # 4. 尝试在 runs 目录下查找
        runs_dir = self.project_config.runs_dir
        if runs_dir.exists():
            # 查找最近的训练目录中的权重
            for task_dir in runs_dir.iterdir():
                if task_dir.is_dir():
                    for exp_dir in sorted(task_dir.iterdir(), reverse=True):
                        weight_path = exp_dir / "weights" / model
                        if weight_path.exists():
                            if self.logger:
                                self.logger.info(f"从训练输出加载模型: {weight_path}")
                            return str(weight_path)

        # 5. 都不存在则返回原始路径（让 YOLO 处理错误）
        return model

    def _resolve_data_path(self, data: str) -> str:
        """
        解析数据集配置路径

        Args:
            data: 数据集配置文件名或路径

        Returns:
            解析后的完整路径
        """
        data_path = Path(data)

        # 绝对路径或存在的相对路径
        if data_path.is_absolute() or data_path.exists():
            if data_path.exists():
                return str(data_path.resolve())
            raise FileNotFoundError(f"数据集配置文件不存在: {data}")

        # 在配置目录查找
        config_path = self.project_config.configs_dir / data
        if config_path.exists():
            if self.logger:
                self.logger.info(f"从配置目录加载数据集配置: {config_path}")
            return str(config_path)

        # 备用配置目录
        config_path_alt = self.configs_dir_alt / data
        if config_path_alt.exists():
            if self.logger:
                self.logger.info(f"从备用配置目录加载数据集配置: {config_path_alt}")
            return str(config_path_alt)

        raise FileNotFoundError(
            f"数据集配置文件不存在: {data}\n"
            f"已查找位置:\n"
            f"  - {data_path.absolute()}\n"
            f"  - {config_path}\n"
            f"  - {config_path_alt}"
        )

    # ========================================================================
    # 内部方法
    # ========================================================================

    def _setup_logger(self):
        """初始化日志系统"""
        self.logger = get_logger(
            base_path=self.project_config.logs_dir,
            log_type="yolo_evaluation",
            model_name=self.config.model,
            temp_log=False,
        )

    def _log_system_info(self):
        """记录系统信息"""
        self.logger.info("系统环境信息".center(60))
        self.logger.info("-" * 60)

        device_info = log_device_info(logger=self.logger)
        return device_info

    def _log_config_info(self):
        """记录配置信息"""
        self.logger.info("=" * 60)
        self.logger.info("验证参数配置".center(60))
        self.logger.info("-" * 60)

        # 记录所有字段及其来源
        for field_name in self.config.__class__.model_fields.keys():
            value = getattr(self.config, field_name)

            # 获取配置来源
            metadata = self.merger.get_metadata(field_name)
            source = metadata.source.value if metadata else "未知"

            self.logger.info(f"{field_name:<20}: {value}  (来源: {source})")

        self.logger.info("-" * 60)

    def _log_dataset_info(self):
        """记录数据集信息"""
        self.logger.info("数据集信息".center(60))
        self.logger.info("-" * 60)

        data_config = self.config.data
        if not data_config:
            self.logger.warning("未指定数据集配置文件")
            return

        data_path = Path(data_config)
        if not data_path.is_absolute():
            data_path = self.project_config.configs_dir / data_path

        # 根据 split 获取对应数据集信息
        split = self.config.split
        try:
            nc, classes, samples, source = get_dataset_info(
                str(data_path),
                mode=split
            )

            self.logger.info(f"数据集划分: {split}")
            self.logger.info(f"  类别数: {nc}")
            self.logger.info(f"  类别名称: {', '.join(classes)}")
            self.logger.info(f"  样本数: {samples}")
            self.logger.info(f"  来源: {source}")

        except Exception as e:
            self.logger.warning(f"无法获取数据集信息: {e}")

    def _run_validation(self):
        """执行 YOLO 验证"""
        # 解析模型路径
        model_path = self.config.model or "yolo11n.pt"
        resolved_model_path = self._resolve_model_path(model_path)

        self.logger.info(f"加载模型: {resolved_model_path}")

        model = YOLO(resolved_model_path)

        # 转换配置为 Ultralytics 参数
        val_kwargs = self.config.to_ultralytics_kwargs()

        # 设置输出目录：runs/{task}/（与训练保持一致，通过 --task 参数控制）
        if not val_kwargs.get('project'):
            val_kwargs['project'] = str(self.project_config.runs_dir / self.config.task)
            self.logger.info(f"任务类型: {self.config.task}")
            self.logger.info(f"输出目录: {val_kwargs['project']}")

        self.logger.info(f"开始验证...")
        self.logger.info("-" * 60)

        # 执行验证
        results = model.val(**val_kwargs)

        # 保存输出目录
        if hasattr(results, 'save_dir'):
            self.output_dir = Path(results.save_dir)

        return model, results

    def _parse_results(self, results, model, start_time: datetime) -> ValResult:
        """解析验证结果"""
        val_time = (datetime.now() - start_time).total_seconds()

        # 获取输出目录
        output_dir = Path(results.save_dir) if hasattr(results, 'save_dir') else Path("unknown")

        # 解析整体指标
        metrics = {}
        if hasattr(results, 'results_dict'):
            rd = results.results_dict
            metrics = {
                "mAP50": rd.get("metrics/mAP50(B)", 0),
                "mAP50-95": rd.get("metrics/mAP50-95(B)", 0),
                "precision": rd.get("metrics/precision(B)", 0),
                "recall": rd.get("metrics/recall(B)", 0),
            }

        # 解析速度信息
        speed = {}
        if hasattr(results, 'speed'):
            speed = results.speed

        # 解析每类指标
        class_metrics = {}
        if hasattr(results, 'box') and hasattr(results.box, 'maps'):
            names = model.names if hasattr(model, 'names') else {}
            for i, map_val in enumerate(results.box.maps):
                class_name = names.get(i, f"class_{i}")
                class_metrics[class_name] = {
                    "mAP50-95": float(map_val)
                }

        return ValResult(
            success=True,
            output_dir=output_dir,
            metrics=metrics,
            class_metrics=class_metrics,
            speed=speed,
            val_time=val_time
        )

    def _log_results(self, result: ValResult):
        """记录验证结果"""
        self.logger.info("验证结果".center(60))
        self.logger.info("-" * 60)

        # 整体指标
        self.logger.info("整体指标:")
        for name, value in result.metrics.items():
            self.logger.info(f"  {name}: {value:.4f}")

        # 速度信息
        if result.speed:
            self.logger.info("")
            self.logger.info("推理速度:")
            for name, value in result.speed.items():
                self.logger.info(f"  {name}: {value:.2f}ms")

        # 每类指标（如果不太多的话）
        if result.class_metrics and len(result.class_metrics) <= 20:
            self.logger.info("")
            self.logger.info("每类 mAP50-95:")
            for class_name, metrics in result.class_metrics.items():
                map_val = metrics.get("mAP50-95", 0)
                self.logger.info(f"  {class_name}: {map_val:.4f}")

    # ========================================================================
    # 工具方法
    # ========================================================================

    def get_config_summary(self) -> Dict[str, Any]:
        """获取配置摘要"""
        if not self.config:
            return {}

        return {
            "model": self.config.model,
            "data": self.config.data,
            "split": self.config.split,
            "conf": self.config.conf,
            "iou": self.config.iou,
            "imgsz": self.config.imgsz,
            "batch": self.config.batch,
            "device": self.config.device
        }

    def compare_results(self, results: List[ValResult]) -> Dict[str, Any]:
        """
        比较多个验证结果

        Args:
            results: 验证结果列表

        Returns:
            比较结果字典
        """
        if not results:
            return {}

        comparison = {
            "count": len(results),
            "best_mAP50": max(r.metrics.get("mAP50", 0) for r in results if r.success),
            "best_mAP50-95": max(r.metrics.get("mAP50-95", 0) for r in results if r.success),
            "avg_mAP50": sum(r.metrics.get("mAP50", 0) for r in results if r.success) / len(results),
            "failed_count": sum(1 for r in results if not r.success),
        }

        return comparison


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    print("=" * 80)
    print("ValService 演示")
    print("=" * 80)

    # 使用临时目录
    temp_root = Path(tempfile.gettempdir()) / "yolo_val_demo"
    temp_root.mkdir(exist_ok=True)

    # 1. 创建项目配置
    print("\n1. 创建项目配置：")
    project_config = ProjectConfig(root_dir=temp_root)

    # 手动创建必要的目录
    for dir_path in [
        project_config.configs_dir,
        project_config.data_dir,
        project_config.models_dir,
        project_config.runs_dir,
        project_config.logs_dir
    ]:
        dir_path.mkdir(parents=True, exist_ok=True)

    print(f"  ✓ 配置目录: {project_config.configs_dir}")
    print(f"  ✓ 日志目录: {project_config.logs_dir}")
    print(f"  ✓ 输出目录: {project_config.runs_dir}")

    # 2. 创建验证服务
    print("\n2. 创建验证服务：")
    service = ValService(project_config)
    print(f"  ✓ ValService 已创建")

    # 3. 测试配置加载
    print("\n3. 测试配置加载：")
    print(f"  配置文件路径: {project_config.configs_dir / 'val.yaml'}")

    try:
        config = service.load_config(
            yaml_path="val.yaml",
            cli_args={
                "split": "val",
                "conf": 0.001,
                "device": "cpu"
            }
        )
        print(f"  ✓ 配置加载成功")
        print(f"    - split: {config.split}")
        print(f"    - conf: {config.conf}")
        print(f"    - device: {config.device}")

        # 4. 显示配置来源
        print("\n4. 配置来源报告：")
        print(service.merger.get_source_report())

    except Exception as e:
        print(f"  ✗ 配置加载失败: {e}")

    # 5. 演示 ValResult
    print("\n5. ValResult 演示：")
    demo_result = ValResult(
        success=True,
        output_dir=Path("/tmp/val_output"),
        metrics={
            "mAP50": 0.856,
            "mAP50-95": 0.623,
            "precision": 0.891,
            "recall": 0.812
        },
        speed={
            "preprocess": 1.2,
            "inference": 8.5,
            "postprocess": 2.3
        },
        val_time=120.5
    )
    print(demo_result.summary())

    # 6. 清理
    print("\n" + "=" * 80)
    print("演示完成")
    print("=" * 80)
    print(f"\n注意：实际验证需要准备好模型和数据集")
    print(f"临时文件保留在: {temp_root}")