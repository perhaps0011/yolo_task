#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :data_validation_utils.py
# @Time      :2025/12/21 20:50:03
# @Author    :雨霓同学
# @Project   :yolo_server
# @Function  : YOLO 数据集验证工具的中间协调层（Facade / Pipeline）

"""
数据验证协调层（data_validation_utils）

================================================================================
模块概述
================================================================================

本模块是整个 YOLO 数据集验证工具的“门面层”和“流水线层”，负责：
    1. 统一调度底层模块（validators、analyzers、cleaners、visualizers、reporters）
    2. 提供简洁的高层接口：verify_dataset()（纯验证） 和 run_validation()（完整流程）
    3. 封装所有结果为 ValidationResult 数据类，便于上层调用和传递
    4. 管理输出流程：日志、图表、报告、运行目录、文件删除

设计理念：
    - 遵循“Facade 模式”：对外隐藏底层复杂性，提供一键式接口
    - 分离“纯验证逻辑”和“带副作用的完整流程”
    - 所有配置通过 ValidationConfig 统一管理
    - 所有结果通过 ValidationResult 统一返回

================================================================================
核心函数对比
================================================================================

    verify_dataset()    → 只验证 + 统计，不输出任何内容（适合单元测试或嵌入式调用）
    run_validation()    → 完整流水线：验证 + 日志 + 图表 + 报告 + 删除（推荐的主入口）

================================================================================
模块协作关系
================================================================================

    validators.py      → 发现问题（无效样本、重复图像）
    analyzers.py       → 统计数据分布
    cleaners.py        → 删除无效文件
    visualizers.py     → 美观日志输出（控制台表格）
    chart_generator.py → 可视化图表（PNG）
    reporters.py       → 结构化 JSON 报告

    本模块 → 负责“指挥”以上所有模块按顺序协作
"""

import sys
import time
import random
import logging
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime

# ============================================================
# 路径配置：确保能正确导入同级子模块
# ============================================================
UTILS_DIR = Path(__file__).resolve().parent  # utils 目录（本文件所在目录）
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

# ============================================================
# 导入常量与子模块
# ============================================================

from utils.data_validation.core.constants import (
    ValidationMode,            # "SAMPLE" / "FULL"
    TaskType,                  # "detection" / "segmentation"
    YOLO_SPLITS,               # ["train", "val", "test"]
    DEFAULT_SAMPLE_RATIO,      # 默认采样比例 0.1
    DEFAULT_MIN_SAMPLES,       # 默认最小样本数 20
)

from utils.data_validation.core.validators import (
    load_yaml_config,
    validate_yaml_content,
    get_image_paths,
    validate_image_label_pair,
    validate_split_uniqueness,
)

from utils.data_validation.core.analyzers import (
    SplitStatistics,
    collect_split_statistics,
)

from utils.data_validation.core.cleaners import (
    InvalidSample,
    delete_invalid_files,
)

from utils.data_validation.core.visualizers import (
    log_dataset_summary,
    log_validation_result,
    log_class_distribution,
    log_invalid_samples,
    log_duplicates,
)

from utils.data_validation.core.chart_generator import ChartGenerator

from utils.data_validation.core.reporters import generate_report

logger = logging.getLogger(__name__)


# ============================================================
# 1. 数据类：验证结果（核心输出）
# ============================================================

@dataclass
class ValidationResult:
    """
    验证完整结果的数据容器（DTO）

    为什么使用 dataclass：
    - 结构清晰、类型安全
    - 自动生成 __repr__，便于调试打印
    - 易于序列化（配合 reporters 模块生成 JSON 报告）

    包含验证过程产生的全部信息，是本工具链的“最终产物”。
    """
    passed: bool                                   # 基础验证是否通过（无无效样本）
    invalid_samples: List[InvalidSample]           # 所有发现的无效样本
    uniqueness_passed: bool                        # 划分唯一性是否通过（无数据泄露）
    duplicates: Dict[str, List[str]]               # 重复图像详情 {"train-val": ["img1.jpg", ...]}
    split_stats: Dict[str, SplitStatistics]        # 各划分详细统计
    splits_info: Dict[str, Dict]                   # 各划分基本信息（路径、图像数量、验证样本数等）
    nc: int                                        # 类别数量
    class_names: List[str]                         # 类别名称列表
    duration_seconds: float = 0.0                   # 验证总耗时
    chart_files: Dict[str, Path] = field(default_factory=dict)  # 生成的图表路径
    run_dir: Optional[Path] = None                 # 本次运行输出目录


# ============================================================
# 2. 数据类：验证配置（核心输入）
# ============================================================

@dataclass
class ValidationConfig:
    """
    验证配置参数容器

    将所有可配置项集中管理，便于：
    - 上层 CLI 脚本构造配置
    - 函数签名简洁
    - 默认值统一控制
    """
    yaml_path: Path                                # data.yaml 路径（必填）
    mode: str = ValidationMode.FULL                # 验证模式
    task_type: str = TaskType.DETECTION            # 任务类型
    sample_ratio: float = DEFAULT_SAMPLE_RATIO     # SAMPLE 模式采样比例
    min_samples: int = DEFAULT_MIN_SAMPLES         # SAMPLE 模式最小样本数
    output_charts: bool = False                    # 是否生成图表
    output_dir: Optional[Path] = None              # 输出基础目录（如 runs/data_validation）
    delete_invalid: bool = False                   # 是否启用删除功能
    auto_delete: bool = False                      # 是否自动删除（无需确认）
    logger_instance: Optional[logging.Logger] = None  # 自定义日志器


# ============================================================
# 3. 核心函数：纯验证逻辑（无副作用）
# ============================================================

def verify_dataset(
        yaml_path: Path,
        mode: str = ValidationMode.FULL,
        task_type: str = TaskType.DETECTION,
        sample_ratio: float = DEFAULT_SAMPLE_RATIO,
        min_samples: int = DEFAULT_MIN_SAMPLES,
) -> ValidationResult:
    """
    执行纯数据集验证与统计（不涉及任何 I/O 输出）

    这是最底层的验证入口，适合：
    - 单元测试
    - 嵌入到其他自动化流程
    - 需要结果对象但不关心日志/图表/报告的场景

    执行步骤：
    1. 加载并验证 data.yaml
    2. 遍历各划分：验证图像-标签对 + 收集统计
    3. 执行划分唯一性检查
    4. 封装结果返回
    """
    start_time = time.time()
    logger.info(f"开始数据集验证: {yaml_path}")

    # 阶段1：加载并验证 YAML 配置
    config = load_yaml_config(yaml_path)
    class_names, nc = validate_yaml_content(config)
    logger.info(f"YAML 验证通过：{nc} 个类别 → {class_names}")

    # 阶段2：确定需要验证的划分
    splits_to_check = [s for s in YOLO_SPLITS if s in config and config[s]]

    # 阶段3：遍历各划分进行验证与统计
    splits_info: Dict[str, Dict] = {}
    invalid_samples: List[InvalidSample] = []
    split_stats: Dict[str, SplitStatistics] = {}

    for split_name in splits_to_check:
        split_path = Path(config[split_name]).resolve()
        logger.info(f"处理 {split_name.upper()} 划分: {split_path}")

        all_images = get_image_paths(split_path)
        splits_info[split_name] = {
            "path": str(split_path),
            "count": len(all_images)
        }

        if not all_images:
            logger.warning(f"{split_name} 划分无图像，跳过")
            continue

        # 根据模式选择验证子集
        if mode == ValidationMode.SAMPLE:
            sample_size = max(min_samples, int(len(all_images) * sample_ratio))
            images_to_verify = random.sample(all_images, min(sample_size, len(all_images)))
            logger.info(f"{split_name} 使用 SAMPLE 模式，抽样 {len(images_to_verify)} / {len(all_images)} 张")
        else:
            images_to_verify = all_images

        splits_info[split_name]["verified_count"] = len(images_to_verify)

        # 验证每个图像-标签对
        for img_path in images_to_verify:
            is_valid, error, _ = validate_image_label_pair(img_path, nc, task_type)
            if not is_valid:
                label_path = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
                invalid_samples.append(InvalidSample(img_path, label_path, error))

        # 统计该划分（使用相同样本集，保证一致性）
        stats = collect_split_statistics(images_to_verify, split_name, class_names, task_type)
        split_stats[split_name] = stats

    # 阶段4：划分唯一性验证
    uniqueness_passed, duplicates = validate_split_uniqueness(config)

    duration = time.time() - start_time

    logger.info(f"验证完成，耗时 {duration:.2f} 秒")
    return ValidationResult(
        passed=len(invalid_samples) == 0,
        invalid_samples=invalid_samples,
        uniqueness_passed=uniqueness_passed,
        duplicates=duplicates,
        split_stats=split_stats,
        splits_info=splits_info,
        nc=nc,
        class_names=class_names,
        duration_seconds=duration
    )


# ============================================================
# 4. 辅助函数：日志输出
# ============================================================

def output_validation_logs(
        result: ValidationResult,
        yaml_path: Path,
        log: logging.Logger = None
):
    """
    将验证结果格式化输出到日志（调用 visualizers 模块）

    输出内容包括：
    - 数据集概览
    - 验证通过情况
    - 类别分布表格
    - 无效样本列表
    - 重复图像警告
    """
    log = log or logger

    log_dataset_summary(
        yaml_path=str(yaml_path),
        nc=result.nc,
        class_names=result.class_names,
        splits_info=result.splits_info,
        logger=log
    )

    log_validation_result(
        passed=result.passed,
        invalid_count=len(result.invalid_samples),
        uniqueness_passed=result.uniqueness_passed,
        duplicates=result.duplicates,
        logger=log
    )

    log_class_distribution(
        split_stats=result.split_stats,
        class_names=result.class_names,
        logger=log
    )

    log_invalid_samples(
        invalid_samples=result.invalid_samples,
        logger=log
    )

    log_duplicates(
        duplicates=result.duplicates,
        logger=log
    )


# ============================================================
# 5. 辅助函数：生成可视化图表
# ============================================================

def generate_charts(
        result: ValidationResult,
        output_dir: Path,
        log: logging.Logger = None
) -> Dict[str, Path]:
    """
    使用 ChartGenerator 生成所有预定义图表

    生成的图表包括：
    - 类别分布、bbox 面积/宽高比直方图
    - 划分对比、类别平衡热力图等

    返回图表路径字典，供报告记录使用
    """
    log = log or logger
    log.info(f"开始生成图表 → {output_dir}")

    generator = ChartGenerator(output_dir=output_dir, logger_instance=log)
    chart_files = generator.generate_all(
        split_stats=result.split_stats,
        class_names=result.class_names,
        splits_info=result.splits_info
    )

    log.info(f"图表生成完成，共 {len(chart_files)} 张")
    return chart_files


# ============================================================
# 6. 辅助函数：创建运行目录
# ============================================================

def create_run_directory(base_dir: Path) -> Path:
    """
    创建带时间戳的运行目录，用于隔离每次验证的输出

    结构：
        runs/data_validation/20251221_145523/
        ├── report.json
        └── figures/
            ├── class_distribution.png
            └── ...
    """
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    figures_dir = run_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    logger.info(f"创建运行目录: {run_dir}")
    return run_dir


# ============================================================
# 7. 辅助函数：处理无效文件（交互/自动删除）
# ============================================================

def handle_invalid_files(
        invalid_samples: List[InvalidSample],
        auto_delete: bool,
        log: logging.Logger = None
) -> Dict[str, int]:
    """
    根据配置决定是否删除无效文件

    支持三种模式：
    1. auto_delete=True        → 自动删除（适合 CI/CD）
    2. 交互终端 + 人工确认   → 询问用户
    3. 非交互环境             → 跳过删除并警告
    """
    log = log or logger

    if not invalid_samples:
        log.info("无无效样本，跳过处理")
        return {}

    log.info(f"发现 {len(invalid_samples)} 个无效样本")

    should_delete = False

    if auto_delete:
        log.info("自动删除模式启用，直接删除所有无效文件")
        should_delete = True
    elif sys.stdin.isatty():
        print(f"\n{'=' * 60}")
        print(f"发现 {len(invalid_samples)} 个无效样本")
        print("是否删除这些文件？（不可恢复！）")
        print("输入 'yes' 确认删除，其他取消: ", end="")
        should_delete = input().strip().lower() == 'yes'
    else:
        log.warning("非交互环境，未启用 auto_delete，跳过删除")

    if should_delete:
        deleted = delete_invalid_files(invalid_samples)
        log.info(f"删除完成：图像 {deleted['images']} 个，标签 {deleted['labels']} 个")
        return deleted
    else:
        log.info("用户取消删除操作")
        return {}


# ============================================================
# 8. 主入口函数：完整验证流程（推荐使用）
# ============================================================

def run_validation(config: ValidationConfig) -> ValidationResult:
    """
    一键执行完整验证流程（推荐的主接口）

    包含所有功能：
    1. 验证 + 统计
    2. 控制台日志输出
    3. 图表生成（可选）
    4. 无效文件删除（可选）
    5. JSON 报告生成（可选）

    上层 CLI 脚本（如 yolo_validate.py）应调用此函数。
    """
    log = config.logger_instance or logger
    log.info("=== 开始完整数据集验证流程 ===")

    # 阶段1：执行核心验证
    result = verify_dataset(
        yaml_path=config.yaml_path,
        mode=config.mode,
        task_type=config.task_type,
        sample_ratio=config.sample_ratio,
        min_samples=config.min_samples
    )

    # 阶段2：输出详细日志
    output_validation_logs(result, config.yaml_path, log)

    # 初始化输出相关变量
    run_dir = None
    chart_files = {}
    deleted_info = {}

    # 阶段3：生成图表（如果启用）
    if config.output_charts and config.output_dir:
        run_dir = create_run_directory(config.output_dir)
        result.run_dir = run_dir

        figures_dir = run_dir / "figures"
        chart_files = generate_charts(result, figures_dir, log)
        result.chart_files = chart_files

    # 阶段4：处理无效文件（如果启用）
    if config.delete_invalid and result.invalid_samples:
        deleted_info = handle_invalid_files(
            result.invalid_samples,
            config.auto_delete,
            log
        )

    # 阶段5：生成结构化报告
    if run_dir:
        generate_report(
            result=result,
            config=config,
            output_dir=run_dir,
            deleted_info=deleted_info,
            chart_files=chart_files,
            logger_instance=log
        )
        log.info(f"完整报告已保存至: {run_dir / 'report.json'}")

    log.info("=== 数据集验证流程结束 ===")
    return result


# ============================================================
# 9. 模块本地测试入口
# ============================================================

if __name__ == "__main__":
    """
    直接运行本文件时执行的简单测试

    注意：本模块主要作为库被调用，此测试仅用于快速验证功能是否正常。
    正式 CLI 功能由顶层 scripts/yolo_validate.py 提供。
    """
    from pathlib import Path

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    print("=== data_validation_utils.py 模块测试 ===\n")

    # ------------------ 请修改以下路径为你的实际路径 ------------------
    TEST_YAML_PATH = Path(r"C:\Users\Matri\Desktop\yolo_server\configs\data.yaml")
    TEST_OUTPUT_DIR = Path(r"C:\Users\Matri\Desktop\yolo_server\tests\test_figure")
    TEST_OUTPUT_CHARTS = True  # 是否生成图表进行测试
    # -----------------------------------------------------------------

    if not TEST_YAML_PATH.exists():
        print(f"错误: 配置文件不存在: {TEST_YAML_PATH}")
        print("请修改 TEST_YAML_PATH 为你的实际 data.yaml 路径")
        sys.exit(1)

    config = ValidationConfig(
        yaml_path=TEST_YAML_PATH,
        mode=ValidationMode.FULL,
        task_type=TaskType.DETECTION,
        output_charts=TEST_OUTPUT_CHARTS,
        output_dir=TEST_OUTPUT_DIR,
        delete_invalid=False,      # 测试时建议关闭删除
        auto_delete=False,
        logger_instance=logger
    )

    result = run_validation(config)

    print(f"\n{'=' * 50}")
    print("测试结果摘要")
    print('=' * 50)
    print(f"总体验证通过: {result.passed and result.uniqueness_passed}")
    print(f"无效样本数量: {len(result.invalid_samples)}")
    print(f"验证耗时: {result.duration_seconds:.2f} 秒")

    if result.run_dir:
        print(f"输出目录: {result.run_dir}")
    if result.chart_files:
        print(f"生成图表数量: {len(result.chart_files)}")

    print("\n模块测试完成！")