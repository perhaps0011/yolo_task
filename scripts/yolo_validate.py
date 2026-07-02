#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :yolo_validate.py
# @Time      :2025/12/21 21:10:09
# @Author    :雨霓同学
# @Project   :yolo_server
# @Function  : YOLO 数据集验证工具的顶层命令行入口（CLI）

"""
YOLO 数据集验证工具 - CLI 入口

================================================================================
模块概述
================================================================================

本脚本是整个 YOLO 数据集验证工具的**用户入口**，负责：
    1. 解析用户命令行参数
    2. 构建 ValidationConfig 配置对象
    3. 初始化全局日志
    4. 调用中间协调层（data_validation_utils.run_validation）执行完整流程
    5. 根据验证结果返回合适的退出码（供 CI/CD 使用）

本脚本遵循“薄 CLI，厚逻辑”的最佳实践：
    - 所有核心验证、统计、图表、报告、删除逻辑都在 utils/data_validation 包中
    - 本脚本只负责“参数解析 → 配置构建 → 调用 → 退出”

================================================================================
功能列表
================================================================================

    1. 验证 data.yaml 配置合法性
    2. 检查图像与标签文件成对存在
    3. 验证标签格式（字段数、坐标范围、类别 ID）
    4. 统计类别分布与 bbox 指标
    5. 检查 train/val/test 划分唯一性（防止数据泄露）
    6. 生成可视化图表（可选）
    7. 删除无效文件（交互确认或自动）

================================================================================
退出码说明（重要！用于自动化流程）
================================================================================

    0 → 验证全部通过（无无效样本且无重复图像）
    1 → 验证存在问题（有无效样本或划分重复）
    2 → 程序运行错误（配置文件不存在、异常等）

================================================================================
输出目录结构（启用 --output-charts 时）
================================================================================

    runs/data_validation/
    └── 20251221_145523/                    # 时间戳目录，隔离每次运行
        ├── report.json                     # 结构化 JSON 报告
        └── figures/                        # 可视化图表目录
            ├── class_distribution.png
            ├── bbox_area_histogram.png
            └── ...
"""

import sys
import argparse
from pathlib import Path

# ============================================================
# 路径配置：动态计算项目根目录并加入 sys.path
# ============================================================
#
# 说明：
#     通过 __file__ 获取当前脚本路径，向上推导项目根目录。
#     确保无论从哪里运行脚本（cd 到 scripts/ 或项目根），都能正确导入 utils 模块。
#
# 项目结构：
#     yolo_server/                  ← PROJECT_ROOT
#     ├── scripts/
#     │   └── yolo_validate.py      ← 当前脚本
#     └── utils/                    ← UTILS_DIR
#         └── data_validation/
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent          # scripts/ 目录
PROJECT_ROOT = SCRIPT_DIR.parent                       # yolo_server/ 项目根目录
UTILS_DIR = PROJECT_ROOT / "utils"                     # utils/ 目录

# 将项目根和 utils 目录加入模块搜索路径（优先级最高）
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))


# ============================================================
# 导入项目内部模块
# ============================================================

# 路径常量：配置文件、日志、运行输出目录
from utils.common.paths import (
    CONFIGS_DIR,      # 默认配置文件目录：yolo_server/configs/
    LOGGING_DIR,      # 日志目录：yolo_server/logging/
    RUNS_DIR,         # 运行结果目录：yolo_server/runs/
)

# 常量定义：验证模式、任务类型、默认采样参数
from utils.data_validation.core.constants import (
    ValidationMode,           # "SAMPLE" / "FULL"
    TaskType,                 # "detection" / "segmentation"
    DEFAULT_SAMPLE_RATIO,     # 默认采样比例 0.1
    DEFAULT_MIN_SAMPLES,      # 默认最小样本数 20
)

# 中间协调层：核心验证流程
from utils.data_validation.service import (
    run_validation,           # 执行完整验证流程（推荐入口）
    ValidationConfig,         # 验证配置数据类
)

# 日志工具：统一日志管理
from utils.common.logging_utils import get_logger


# ============================================================
# 全局日志器初始化
# ============================================================
#
# 说明：
#     在模块级别创建 logger，确保整个验证流程（包括子模块）使用同一日志实例。
#     日志同时输出到控制台和文件（文件保存在 LOGGING_DIR）。
# ============================================================

logger = get_logger(
    base_path=LOGGING_DIR,
    log_type="yolo_validate",     # 日志文件名如 yolo_validate_20251221.log
    temp_log=False                # 是否生成临时日志（这里关闭）
)


# ============================================================
# 命令行参数解析
# ============================================================

def parse_args() -> argparse.Namespace:
    """
    解析所有命令行参数

    使用 argparse 提供清晰的帮助信息、参数校验和默认值。
    参数设计遵循“显式优于隐式”，所有重要选项都可通过命令行控制。

    Returns:
        argparse.Namespace: 包含所有解析后参数的命名空间对象
    """
    parser = argparse.ArgumentParser(
        description="YOLO 数据集验证工具 - 检查数据质量、生成报告与图表",
        formatter_class=argparse.RawDescriptionHelpFormatter,  # 保留 epilog 格式
        epilog="""
示例用法：
  python yolo_validate.py --mode FULL --task detection
  python yolo_validate.py --mode SAMPLE --sample-ratio 0.2 --min-samples 50
  python yolo_validate.py --output-charts --output-dir ./validation_results
  python yolo_validate.py --delete-invalid                    # 交互确认删除
  python yolo_validate.py --delete-invalid --auto-delete      # 自动删除（CI/CD适用）
        """
    )

    # ---------------------- 基础配置 ----------------------
    parser.add_argument(
        "--config", "-c",
        type=Path,
        default=CONFIGS_DIR / "data.yaml",
        help="data.yaml 配置文件路径（默认: configs/data.yaml）"
    )

    parser.add_argument(
        "--mode", "-m",
        type=str,
        choices=[ValidationMode.SAMPLE, ValidationMode.FULL],
        default=ValidationMode.FULL,
        help="验证模式：SAMPLE（采样加速）或 FULL（完整验证）（默认: FULL）"
    )

    parser.add_argument(
        "--task", "-t",
        type=str,
        choices=[TaskType.DETECTION, TaskType.SEGMENTATION],
        default=TaskType.DETECTION,
        help="任务类型：detection（目标检测）或 segmentation（实例分割）（默认: detection）"
    )

    # ---------------------- 采样参数 ----------------------
    parser.add_argument(
        "--sample-ratio",
        type=float,
        default=DEFAULT_SAMPLE_RATIO,
        help=f"SAMPLE 模式下采样比例（0.0-1.0）（默认: {DEFAULT_SAMPLE_RATIO}）"
    )

    parser.add_argument(
        "--min-samples",
        type=int,
        default=DEFAULT_MIN_SAMPLES,
        help=f"SAMPLE 模式下每个划分最小验证样本数（默认: {DEFAULT_MIN_SAMPLES}）"
    )

    # ---------------------- 输出选项 ----------------------
    parser.add_argument(
        "--output-charts",
        action="store_true",
        default=True,
        help="是否生成可视化图表（类别分布、bbox 面积等）（默认开启）"
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RUNS_DIR / "data_validation",
        help="运行结果输出目录（包含报告和图表）（默认: runs/data_validation）"
    )

    # ---------------------- 文件清理选项 ----------------------
    parser.add_argument(
        "--delete-invalid",
        action="store_true",
        help="启用无效文件删除功能（会在终端询问确认）"
    )

    parser.add_argument(
        "--auto-delete",
        action="store_true",
        help="自动删除无效文件（无需确认，适合 CI/CD 流水线，需配合 --delete-invalid）"
    )

    return parser.parse_args()


# ============================================================
# 主函数：程序执行入口
# ============================================================

def main():
    """
    主函数：完整执行流程

    执行步骤：
    1. 解析命令行参数
    2. 打印启动信息（日志 + 控制台）
    3. 检查配置文件是否存在
    4. 构建 ValidationConfig 配置对象
    5. 调用 run_validation 执行完整验证流程
    6. 根据结果输出总结并返回退出码

    异常处理：
    - 配置文件不存在 → 退出码 2
    - 验证过程异常 → 捕获并记录，退出码 2
    """
    global logger

    # 阶段1：解析参数
    args = parse_args()

    # 阶段2：打印启动信息
    logger.info("=" * 80)
    logger.info("YOLO 数据集验证工具启动".center(80))
    logger.info("=" * 80)
    logger.info(f"配置文件      : {args.config}")
    logger.info(f"验证模式      : {args.mode}")
    logger.info(f"任务类型      : {args.task}")
    logger.info(f"采样比例      : {args.sample_ratio}")
    logger.info(f"最小样本数    : {args.min_samples}")
    logger.info(f"生成图表      : {args.output_charts}")
    logger.info(f"输出目录      : {args.output_dir}")
    logger.info(f"删除无效文件  : {args.delete_invalid} {'(自动)' if args.auto_delete else '(需确认)'}")
    logger.info("=" * 80)

    # 阶段3：检查配置文件
    if not args.config.exists():
        error_msg = f"错误：配置文件不存在 → {args.config}"
        logger.error(error_msg)
        print(f"\n{error_msg}")
        print("请检查路径或使用 --config 指定正确路径")
        sys.exit(2)

    # 阶段4：构建配置对象
    config = ValidationConfig(
        yaml_path=args.config,
        mode=args.mode,
        task_type=args.task,
        sample_ratio=args.sample_ratio,
        min_samples=args.min_samples,
        output_charts=args.output_charts,
        output_dir=args.output_dir,
        delete_invalid=args.delete_invalid,
        auto_delete=args.auto_delete,
        logger_instance=logger
    )

    # 阶段5：执行完整验证流程
    try:
        logger.info("开始执行完整验证流程...")
        result = run_validation(config)
    except KeyboardInterrupt:
        logger.warning("用户中断验证流程")
        print("\n验证被用户中断")
        sys.exit(2)
    except Exception as e:
        logger.exception(f"验证过程发生未捕获异常: {e}")
        print(f"\n错误：验证过程发生异常，请查看日志文件")
        sys.exit(2)

    # 阶段6：输出总结与退出码
    overall_passed = result.passed and result.uniqueness_passed

    logger.info("=" * 80)
    logger.info(f"验证总耗时: {result.duration_seconds:.2f} 秒")

    if overall_passed:
        logger.info("[OK] 数据集验证全部通过！恭喜！")
    else:
        logger.warning("✗ 数据集验证存在问题，请根据日志修复")
        print("\n✗ 数据集验证存在问题")
        if not result.passed:
            logger.warning(f"  → 发现 {len(result.invalid_samples)} 个无效样本（标签缺失/格式错误）")
            print(f"  → 发现 {len(result.invalid_samples)} 个无效样本")
        if not result.uniqueness_passed:
            logger.warning("  → 发现划分间重复图像（严重数据泄露风险！）")
            print("  → 发现划分间重复图像（数据泄露！）")

    if result.run_dir:
        logger.info(f"完整结果已保存至: {result.run_dir}")
        # print(f"\n结果目录: {result.run_dir}")
        # print(f"  ├── report.json      ← 结构化报告")
        # print(f"  └── figures/         ← 可视化图表")

    logger.info("=" * 80)

    # 返回退出码（供 shell 脚本或 CI 判断）
    sys.exit(0 if overall_passed else 1)


# ============================================================
# 程序入口点
# ============================================================

if __name__ == "__main__":
    """
    标准 Python 脚本入口
    """
    main()