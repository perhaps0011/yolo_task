# utils/train_service.py
"""
训练服务：统一编排训练流程
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from ultralytics import YOLO

from utils.config.base import ProjectConfig
from utils.config.train_model import YOLOTrainConfig
from utils.config.generator import ConfigGenerator, generate_train_yaml
from utils.config.loaders import YAMLLoader, CLILoader
from utils.config.merge import ConfigMerger

# 导入工具模块
from utils.common.logging_utils import get_logger
from utils.common.system_utils import log_device_info
from utils.common.datainfo_utils import get_dataset_info, log_dataset_info
from utils.common.result_utils import log_results
from utils.common.model_utils import rename_log_file, copy_checkpoint_models
from utils.common.paths import CHECKPOINTS_DIR
from utils.common.db_utils import ExperimentDB

# ============================================================================
# 训练结果数据类
# ============================================================================

@dataclass
class TrainResult:
    """训练结果"""
    success: bool
    output_dir: Path
    best_weight: Optional[Path] = None
    last_weight: Optional[Path] = None
    metrics: Optional[Dict[str, float]] = None
    train_time: Optional[float] = None
    error: Optional[str] = None


# ============================================================================
# 训练服务
# ============================================================================

class TrainService:
    """
    训练服务：统一管理训练流程

    职责：
    - 配置管理：加载、合并、验证配置
    - 环境准备：日志、目录、系统检查
    - 训练编排：加载模型、执行训练、保存结果
    - 信息记录：系统信息、数据集信息、训练结果
    """

    def __init__(self, project_config: Optional[ProjectConfig] = None):
        """
        Args:
            project_config: 项目路径配置（None 则使用默认）
        """
        # 如果没有传入配置，使用默认配置
        self.project_config = project_config if project_config is not None else ProjectConfig()

        # 注意：paths.py 中的 get_dirs_to_initialize() 已经创建了所有必要目录
        # 因此这里不需要再调用 ensure_dirs()

        # 配置系统组件
        self.generator = ConfigGenerator()
        self.merger = ConfigMerger(track_sources=True)

        # 路径配置（用于解析模型和数据路径）
        from utils.common.paths import PRETRAINED_MODELS_DIR, CONFIGS_DIR
        self.pretrained_models_dir = PRETRAINED_MODELS_DIR
        self.configs_dir_alt = CONFIGS_DIR  # 备用配置目录

        # 当前训练状态
        self.logger: Optional[logging.Logger] = None
        self.config: Optional[YOLOTrainConfig] = None
        self.output_dir: Optional[Path] = None

        # 初始化实验数据库（SQLite，zero config）# 这部分新补充的，数据库相关
        self.db = ExperimentDB(
            db_path=self.project_config.root_dir / "experiments.db"
        )
    # ========================================================================
    # 公开接口
    # ========================================================================

    def train(
            self,
            yaml_path: Optional[str] = None,
            cli_args: Optional[Dict[str, Any]] = None
    ) -> TrainResult:
        """
        执行完整的训练流程

        Args:
            yaml_path: YAML 配置文件路径
            cli_args: 命令行参数字典

        Returns:
            训练结果
        """
        start_time = datetime.now()

        try:
            # 1. 加载配置
            self.config = self.load_config(yaml_path, cli_args)

            # 2. 初始化日志
            self._setup_logger()

            # 3. 记录系统信息
            self.logger.info("开始训练".center(60))
            self.logger.info("=" * 60)

            self._log_system_info()
            self._log_config_info()
            self._log_dataset_info()

            # 4. 准备训练环境
            self._setup_training_environment()

            # 5. 执行训练
            self.logger.info("启动 YOLO 训练".center(70))
            self.logger.info("=" * 70)

            model, results = self._run_training()

            # 6. 记录训练结果
            self.logger.info("训练完成".center(70))
            self.logger.info("=" * 70)

            result_info = log_results(results, model_trainer=model.trainer, logger=self.logger)

            # 7. 构建返回结果
            train_time = (datetime.now() - start_time).total_seconds()
            output_dir = Path(result_info.get("save_dir", "unknown"))

            result = TrainResult(
                success=True,
                output_dir=output_dir,
                best_weight=output_dir / "weights" / "best.pt"
                if output_dir.exists() else None,
                last_weight=output_dir / "weights" / "last.pt"
                if output_dir.exists() else None,
                metrics=result_info.get("overall_metrics", {}),
                train_time=train_time
            )
            # 保存实验到数据库（失败不影响训练流程）
            try:
                exp_id = self.db.save_experiment(self.config, result)
                self.logger.info(f"实验已记录到数据库: {exp_id}")
            except Exception as db_err:
                self.logger.warning(f"数据库记录失败（不影响训练）: {db_err}")  # 这部分其实也是刚刚补充的，数据库相关的
            # 8. 整理输出文件
            self.logger.info("整理输出文件".center(70))
            self.logger.info("=" * 70)

            # 重命名日志文件
            if output_dir.exists() and self.config.model:
                model_name = Path(self.config.model).stem
                new_log_path = rename_log_file(
                    logger_instance=self.logger,
                    save_dir=output_dir,
                    model_name=model_name
                )

            # 复制模型到归档目录
            if output_dir.exists() and self.config.model:
                checkpoint_results = copy_checkpoint_models(
                    train_dir=output_dir,
                    model_filename=self.config.model,
                    checkpoint_dir=CHECKPOINTS_DIR
                )

                if checkpoint_results:
                    self.logger.info("模型归档完成:")
                    for model_type, dest_path in checkpoint_results.items():
                        self.logger.info(f"  {model_type}: {dest_path}")

            # 9. 输出最终信息
            self.logger.info("=" * 70)
            self.logger.info(f"训练总耗时: {train_time:.2f} 秒")
            self.logger.info(f"输出目录: {result.output_dir}")
            self.logger.info(f"最佳权重: {result.best_weight}")
            self.logger.info("=" * 70)

            return result

        except Exception as e:
            if self.logger:
                self.logger.error(f"训练失败: {e}", exc_info=True)

            return TrainResult(
                success=False,
                output_dir=self.output_dir or Path("unknown"),
                error=str(e)
            )

    def load_config(
            self,
            yaml_path: Optional[str] = None,
            cli_args: Optional[Dict[str, Any]] = None
    ) -> YOLOTrainConfig:
        """
        加载并合并配置

        Args:
            yaml_path: YAML 配置文件路径
            cli_args: 命令行参数

        Returns:
            验证后的训练配置
        """
        # 1. 确定配置文件路径
        if yaml_path is None:
            yaml_path = self.project_config.configs_dir / "train.yaml"
        else:
            yaml_path = Path(yaml_path)
            if not yaml_path.is_absolute():
                yaml_path = self.project_config.configs_dir / yaml_path

        # 2. 检查配置文件是否存在，不存在则生成
        if not yaml_path.exists():
            print(f"配置文件不存在，自动生成: {yaml_path}")
            self.generator.generate(
                YOLOTrainConfig,
                yaml_path,
                overwrite=False,
                title="YOLO 训练配置"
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
            YOLOTrainConfig,
            yaml_config=yaml_config,
            cli_config=cli_config
        )

        # 5. 解析 data 路径（仅文件名时自动在配置目录查找）
        if config.data:
            config.data = self._resolve_data_path(config.data)

        return config

    def _resolve_model_path(self, model: str) -> str:
        """
        解析模型路径

        优先级：
        1. 绝对路径 → 直接返回
        2. 相对路径且存在 → 返回相对路径
        3. 仅文件名 → 在 PRETRAINED_MODELS_DIR 查找
        4. 都不存在 → 返回原值（让 YOLO 自动下载）

        Args:
            model: 模型路径或文件名

        Returns:
            解析后的模型路径
        """
        model_path = Path(model)

        # 绝对路径
        if model_path.is_absolute():
            return str(model_path)

        # 相对路径且文件存在
        if model_path.exists():
            return str(model_path)

        # 在预训练模型目录查找
        pretrained_path = self.pretrained_models_dir / model
        if pretrained_path.exists():
            if self.logger:
                self.logger.info(f"从预训练目录加载模型: {pretrained_path}")
            return str(pretrained_path)

        # 都不存在，返回原始值（YOLO 将尝试下载）
        if self.logger:
            self.logger.warning(f"模型文件未找到: {model}，YOLO 将尝试下载")
        return model

    def _resolve_data_path(self, data: str) -> str:
        """
        解析数据集配置路径

        优先级：
        1. 绝对路径 → 直接返回
        2. 相对路径且存在 → 返回相对路径
        3. 仅文件名 → 在 project_config.configs_dir 或 CONFIGS_DIR 查找
        4. 都不存在 → 报错

        Args:
            data: 数据集配置路径或文件名

        Returns:
            解析后的数据集配置路径

        Raises:
            FileNotFoundError: 配置文件不存在
        """
        data_path = Path(data)

        # 绝对路径
        if data_path.is_absolute():
            if not data_path.exists():
                raise FileNotFoundError(f"数据集配置文件不存在: {data}")
            return str(data_path)

        # 相对路径且文件存在
        if data_path.exists():
            return str(data_path)

        # 在 project_config.configs_dir 查找
        config_path = self.project_config.configs_dir / data
        if config_path.exists():
            if self.logger:
                self.logger.info(f"从配置目录加载数据集配置: {config_path}")
            return str(config_path)

        # 在备用 CONFIGS_DIR 查找
        config_path_alt = self.configs_dir_alt / data
        if config_path_alt.exists():
            if self.logger:
                self.logger.info(f"从备用配置目录加载数据集配置: {config_path_alt}")
            return str(config_path_alt)

        # 都不存在则报错
        raise FileNotFoundError(
            f"数据集配置文件不存在: {data}"
            f"已查找位置:"
            f"  - {data_path.absolute()}"
            f"  - {config_path}"
            f"  - {config_path_alt}"
        )

    # ========================================================================
    # 内部方法
    # ========================================================================

    def _setup_logger(self):
        """初始化日志系统"""
        self.logger = get_logger(
            base_path=self.project_config.logs_dir,
            log_type="yolo_train",
            model_name=self.config.model,
            temp_log=False,
        )

    def _log_system_info(self):
        """记录系统信息"""
        self.logger.info("系统环境信息".center(70))
        self.logger.info("=" * 70)

        device_info = log_device_info(logger=self.logger)
        return device_info

    def _log_config_info(self):
        """记录配置信息（易于解析的格式）"""
        self.logger.info("=" * 60)
        self.logger.info("开始记录模型参数信息")
        self.logger.info("=" * 60)

        # 获取所有字段及其来源
        for field_name in self.config.__class__.model_fields.keys():
            value = getattr(self.config, field_name)

            # 获取配置来源
            metadata = self.merger.get_metadata(field_name)
            source = metadata.source.value if metadata else "未知"

            # 格式化输出：参数名对齐20字符，值和来源
            self.logger.info(f"{field_name:<20}: {value}  (来源: {source})")

        self.logger.info("-" * 60)

        # 显示配置覆盖情况
        conflict_report = self.merger.get_conflict_report()
        if "共 0 项" not in conflict_report:
            self.logger.info("配置覆盖情况".center(60))
            self.logger.info("-" * 60)

            # 只输出被覆盖的参数
            for field_name in self.config.__class__.model_fields.keys():
                metadata = self.merger.get_metadata(field_name)
                if metadata and metadata.overridden_from:
                    chain = metadata.chain()
                    if len(chain) > 1:
                        # 显示覆盖链
                        chain_str = " <- ".join(
                            f"{m.value}({m.source.value})" for m in reversed(chain)
                        )
                        self.logger.info(f"{field_name:<20}: {chain_str}")

    def _log_dataset_info(self):
        """记录数据集信息"""
        self.logger.info("数据集信息".center(70))
        self.logger.info("=" * 70)

        # 获取数据集配置文件路径
        data_config = self.config.data
        if not data_config:
            self.logger.warning("未指定数据集配置文件")
            return

        # 转换为 Path 对象
        data_path = Path(data_config)
        if not data_path.is_absolute():
            data_path = self.project_config.configs_dir / data_path

        # 记录训练集信息
        try:
            nc, classes, samples, source = get_dataset_info(
                str(data_path),
                mode="train"
            )

            self.logger.info("训练集信息".center(70))
            self.logger.info(f"  类别数: {nc}")
            self.logger.info(f"  类别名称: {', '.join(classes)}")
            self.logger.info(f"  样本数: {samples}")
            self.logger.info(f"  来源: {source}")

        except Exception as e:
            self.logger.warning(f"无法获取训练集信息: {e}")

        # 记录验证集信息
        if self.config.val:
            try:
                nc, classes, samples, source = get_dataset_info(
                    str(data_path),
                    mode="val"
                )
                self.logger.info("=" * 70)
                self.logger.info("验证集信息".center(70))
                self.logger.info(f"  类别数: {nc}")
                self.logger.info(f"  样本数: {samples}")
                self.logger.info(f"  来源: {source}")

            except Exception as e:
                self.logger.warning(f"无法获取验证集信息: {e}")

    def _setup_training_environment(self):
        """准备训练环境"""
        self.logger.info("准备训练环境".center(70))
        self.logger.info("=" * 70)

        # 保存配置快照
        self._save_config_snapshot()

        self.logger.info("✓ 训练环境准备完成")

    def _save_config_snapshot(self):
        """保存配置快照（用于实验复现）"""
        # 配置快照会保存在 YOLO 的输出目录中
        # 这里只是记录日志
        self.logger.info("配置快照将随训练输出自动保存")

    def _run_training(self):
        """执行 YOLO 训练"""
        # 解析模型路径（仅文件名时自动在预训练目录查找）
        model_path = self.config.model or "yolo11n.pt"
        resolved_model_path = self._resolve_model_path(model_path)

        self.logger.info(f"加载模型: {resolved_model_path}".center(70))

        model = YOLO(resolved_model_path)

        # 转换配置为 Ultralytics 参数
        train_kwargs = self.config.to_ultralytics_kwargs()
        # 如果用户没有指定 project，使用项目配置的 runs_dir
        if not train_kwargs.get('project'):
            train_kwargs['project'] = str(self.project_config.runs_dir / self.config.task)
            self.logger.info(f"任务类型: {self.config.task}")
            self.logger.info(f"输出目录: {train_kwargs['project']}")

        self.logger.info(f"开始训练...")
        self.logger.info("-" * 70)

        # 执行训练
        results = model.train(**train_kwargs)

        return model, results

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
            "epochs": self.config.epochs,
            "batch": self.config.batch,
            "imgsz": self.config.imgsz,
            "lr0": self.config.lr0,
            "optimizer": self.config.optimizer,
            "device": self.config.device
        }


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    print("=" * 80)
    print("TrainService 演示")
    print("=" * 80)

    # 使用临时目录
    temp_root = Path(tempfile.gettempdir()) / "yolo_train_demo"
    temp_root.mkdir(exist_ok=True)

    # 1. 创建项目配置
    print("\n1. 创建项目配置：")
    project_config = ProjectConfig(root_dir=temp_root)

    # 手动创建必要的目录（因为使用的是临时目录）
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

    # 2. 创建训练服务
    print("\n2. 创建训练服务：")
    service = TrainService(project_config)
    print(f"  ✓ TrainService 已创建")

    # 3. 测试配置加载（会自动生成配置文件）
    print("\n3. 测试配置加载：")
    print(f"  配置文件路径: {project_config.configs_dir / 'train.yaml'}")

    try:
        config = service.load_config(
            yaml_path="train.yaml",
            cli_args={
                "epochs": 10,
                "batch": 8,
                "device": "cpu"
            }
        )
        print(f"  ✓ 配置加载成功")
        print(f"    - epochs: {config.epochs}")
        print(f"    - batch: {config.batch}")
        print(f"    - device: {config.device}")

        # 4. 显示配置来源
        print("\n4. 配置来源报告：")
        print(service.merger.get_source_report())

    except Exception as e:
        print(f"  ✗ 配置加载失败: {e}")

    # 5. 清理
    print("\n" + "=" * 80)
    print("演示完成")
    print("=" * 80)
    print(f"\n注意：实际训练需要准备好数据集和模型文件")
    print(f"临时文件保留在: {temp_root}")