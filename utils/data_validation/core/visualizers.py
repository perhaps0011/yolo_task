#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""
可视化输出模块

职责：
    1. 格式化输出验证结果到日志系统
    2. 提供统一的输出样式（标题、分节、表格等）
    3. 输出数据集统计、类别分布、无效样本等信息

设计说明：
    - 使用 logger 而非 print，与项目日志系统统一
    - 所有函数支持传入 logger 参数，灵活适配不同调用场景
    - 若未传入 logger，则使用模块默认的 logger（便于单独测试）

使用示例：
    from data_validation.visualizers import log_dataset_summary, log_validation_result

    # 方式1：传入自定义 logger（推荐）
    log_dataset_summary(yaml_path, nc, class_names, splits_info, logger=my_logger)

    # 方式2：使用默认 logger
    log_dataset_summary(yaml_path, nc, class_names, splits_info)

依赖模块：
    - analyzers.py: SplitStatistics 数据类
    - cleaners.py: InvalidSample 数据类
"""

import logging
from typing import Dict, List, Optional

# 导入数据类（用于类型注解）
from utils.data_validation.core.analyzers import SplitStatistics
from utils.data_validation.core.cleaners import InvalidSample

from utils.common.string_utils import (
    get_display_width,
    pad_to_width,
    format_table_row,
    format_table_separator,
)


# ============================================================
# 内部工具函数
# ============================================================

def _get_logger(logger: logging.Logger = None) -> logging.Logger:
    """
    获取 logger 实例

    设计说明：
        如果调用方传入了 logger，则使用传入的 logger；
        否则使用模块默认的 logger（名称为 "data_validation.visualizers"）。
        这样设计既支持集成到项目日志系统，又支持独立测试。

    Args:
        logger: 外部传入的 logger 实例，可为 None

    Returns:
        logging.Logger: 可用的 logger 实例
    """
    return logger if logger else logging.getLogger(__name__)


def _header(title: str, width: int = 60, char: str = "=") -> str:
    """
    生成居中标题样式

    输出效果：
        ============================================================
                        标题文字
        ============================================================

    Args:
        title: 标题文字
        width: 总宽度（字符数）
        char: 填充字符

    Returns:
        格式化后的标题字符串（包含换行符）
    """
    return f"\n{char * width}\n{title.center(width)}\n{char * width}"


def _section(title: str, width: int = 60, char: str = "-") -> str:
    """
    生成分节标题样式

    输出效果：
        --- 分节标题 --------------------------------------------------

    Args:
        title: 分节标题文字
        width: 总宽度（字符数）
        char: 填充字符

    Returns:
        格式化后的分节标题字符串
    """
    return f"\n{char * 3} {title} {char * (width - len(title) - 5)}"


# ============================================================
# 数据集摘要输出
# ============================================================

def log_dataset_summary(
        yaml_path: str,
        nc: int,
        class_names: List[str],
        splits_info: Dict[str, Dict],
        logger: logging.Logger = None
):
    """
    输出数据集摘要信息

    输出内容包括：
        - 配置文件路径
        - 类别数量和名称
        - 各划分（train/val/test）的图像数量

    输出效果：
        ============================================================
                        数据集摘要 Dataset Summary
        ============================================================
          配置文件: /path/to/data.yaml
          类别数量: 3
          类别列表: cat, dog, bird

          数据集划分:
            train: 1000 张图像
              val: 200 张图像
             test: 未配置

    Args:
        yaml_path: data.yaml 配置文件路径
        nc: 类别数量（number of classes）
        class_names: 类别名称列表，如 ["cat", "dog", "bird"]
        splits_info: 各划分信息字典，格式如：
            {
                "train": {"path": "/data/train", "count": 1000},
                "val": {"path": "/data/val", "count": 200}
            }
        logger: 外部传入的 logger 实例，可为 None
    """
    log = _get_logger(logger)

    # 输出标题
    log.info(_header("数据集摘要 Dataset Summary"))

    # 输出基本信息
    log.info(f"  配置文件: {yaml_path}")
    log.info(f"  类别数量: {nc}")
    log.info(f"  类别列表: {', '.join(class_names)}")
    log.info("")

    # 输出各划分信息
    log.info("  数据集划分:")
    for split_name, info in splits_info.items():
        count = info.get('count', 0)
        # 根据图像数量显示不同状态
        status = f"{count} 张图像" if count > 0 else "未配置"
        # 右对齐划分名称，保证输出整齐
        log.info(f"    {split_name:>5}: {status}")


# ============================================================
# 验证结果输出
# ============================================================

def log_validation_result(
        passed: bool,
        invalid_count: int = 0,
        uniqueness_passed: bool = True,
        duplicates: Optional[Dict] = None,
        logger: logging.Logger = None
):
    """
    输出验证结果摘要

    输出内容包括：
        - 基础验证结果（图像-标签匹配、格式正确性）
        - 唯一性验证结果（是否存在数据泄露）
        - 总体结果

    输出效果：
        ============================================================
                         验证结果 Validation Result
        ============================================================
          ✓ 基础验证: 通过
          ✓ 唯一性验证: 通过

          ★ 总体结果: 全部通过 ★

    Args:
        passed: 基础验证是否通过
        invalid_count: 无效样本数量（仅在 passed=False 时显示）
        uniqueness_passed: 唯一性验证是否通过
        duplicates: 重复图像信息字典，格式如：
            {"train-val": ["img1", "img2"], "train-test": ["img3"]}
        logger: 外部传入的 logger 实例
    """
    log = _get_logger(logger)

    log.info(_header("验证结果 Validation Result"))

    # ----------------------------------------------------------
    # 基础验证结果
    # ----------------------------------------------------------
    if passed:
        log.info("  [OK] 基础验证: 通过")
    else:
        log.info(f"  [FAIL] 基础验证: 失败 ({invalid_count} 个无效样本)")

    # ----------------------------------------------------------
    # 唯一性验证结果
    # ----------------------------------------------------------
    if uniqueness_passed:
        log.info("  [OK] 唯一性验证: 通过")
    else:
        log.info("  ✗ 唯一性验证: 失败")
        # 如果有重复图像，显示详情
        if duplicates:
            for key, samples in duplicates.items():
                log.info(f"      {key}: {len(samples)} 张重复")

    # ----------------------------------------------------------
    # 总体结果
    # ----------------------------------------------------------
    log.info("")
    overall = passed and uniqueness_passed
    if overall:
        log.info("  ★ 总体结果: 全部通过 ★")
    else:
        log.info("  ★ 总体结果: 存在问题，请检查 ★")


# ============================================================
# 类别分布输出
# ============================================================

def log_class_distribution(
        split_stats: Dict[str, SplitStatistics],
        class_names: List[str],
        logger: logging.Logger = None
    ):
    """输出类别分布统计表格"""
    log = _get_logger(logger)

    log.info(_header("类别分布 Class Distribution"))

    for split_name, stats in split_stats.items():
        log.info(_section(f"{split_name.upper()} 划分"))

        if stats.total_images == 0:
            log.info("  (无数据)")
            continue

        log.info(f"  图像总数: {stats.total_images}")
        log.info(f"  实例总数: {stats.total_instances}")

        if not stats.class_stats:
            log.info("  (无标注实例)")
            continue

        log.info("")

        # ----------------------------------------------------------
        # 定义表格格式
        # ----------------------------------------------------------
        widths = [6, 20, 10, 10, 12, 12]
        aligns = ['left', 'left', 'right', 'right', 'right', 'right']

        # 表头
        header = format_table_row(
            ['ID', '类别名称', '实例数', '图像数', '均面积', '均宽高比'],
            widths, aligns
        )
        separator = format_table_separator(widths)

        log.info(f"  {header}")
        log.info(f"  {separator}")

        # ----------------------------------------------------------
        # 数据行
        # ----------------------------------------------------------
        for cid in sorted(stats.class_stats.keys()):
            cs = stats.class_stats[cid]

            row = format_table_row(
                [
                    str(cid),
                    cs.class_name,
                    str(cs.instance_count),
                    str(cs.image_count),
                    f"{cs.avg_area:.4f}",
                    f"{cs.avg_aspect_ratio:.2f}"
                ],
                widths, aligns
            )
            log.info(f"  {row}")


# ============================================================
# 无效样本输出
# ============================================================

def log_invalid_samples(
        invalid_samples: List[InvalidSample],
        max_show: int = 10,
        logger: logging.Logger = None
):
    """
    输出无效样本详情列表

    输出效果：
        --- 无效样本详情 (共 5 个) -------------------------------------
          [1] image001.jpg
              错误: 标签文件不存在
          [2] image002.jpg
              错误: 第3行: 类别ID 10 超出范围 [0, 2]
          ... 还有 3 个未显示

    Args:
        invalid_samples: 无效样本列表，每个元素为 InvalidSample 对象
        max_show: 最多显示的样本数量，避免输出过长（默认10个）
        logger: 外部传入的 logger 实例
    """
    log = _get_logger(logger)

    # 如果没有无效样本，直接返回（不输出任何内容）
    if not invalid_samples:
        return

    log.info(_section(f"无效样本详情 (共 {len(invalid_samples)} 个)"))

    # 输出前 max_show 个样本
    for i, sample in enumerate(invalid_samples[:max_show], 1):
        log.info(f"  [{i}] {sample.image_path.name}")  # 只显示文件名，不显示完整路径
        log.info(f"      错误: {sample.error_message}")

    # 如果还有更多样本未显示，提示用户
    remaining = len(invalid_samples) - max_show
    if remaining > 0:
        log.info(f"  ... 还有 {remaining} 个未显示")


# ============================================================
# 重复图像输出
# ============================================================

def log_duplicates(
        duplicates: Dict[str, List[str]],
        max_show: int = 5,
        logger: logging.Logger = None
):
    """
    输出重复图像警告信息

    重复图像意味着数据泄露风险：
        - train-val 重复：验证集无法真实评估模型性能
        - train-test 重复：测试结果不可信
        - val-test 重复：验证和测试结果有偏差

    输出效果：
        --- 重复图像警告 -----------------------------------------------
          train-val: 发现 3 张重复
            - image001
            - image002
            - image003
          train-test: 发现 10 张重复
            - image004
            - image005
            ... 还有 5 张

    Args:
        duplicates: 重复图像字典，格式如：
            {
                "train-val": ["img1", "img2", "img3"],
                "train-test": ["img4", "img5", ...]
            }
        max_show: 每组最多显示的图像数量（默认5个）
        logger: 外部传入的 logger 实例
    """
    log = _get_logger(logger)

    # 如果没有重复图像，直接返回
    if not duplicates:
        return

    log.info(_section("重复图像警告"))

    # 遍历每组重复
    for key, samples in duplicates.items():
        log.info(f"  {key}: 发现 {len(samples)} 张重复")

        # 显示前 max_show 个文件名
        for s in samples[:max_show]:
            log.info(f"    - {s}")

        # 提示还有更多
        remaining = len(samples) - max_show
        if remaining > 0:
            log.info(f"    ... 还有 {remaining} 张")


# ============================================================
# 完成信息输出
# ============================================================

def log_completion(
        duration_seconds: float = 0.0,
        logger: logging.Logger = None
):
    """
    输出验证完成信息

    输出效果：
        ============================================================
                        验证完成 Validation Complete
        ============================================================
        耗时: 12.50 秒

    Args:
        duration_seconds: 验证耗时（秒），为0则不显示
        logger: 外部传入的 logger 实例
    """
    log = _get_logger(logger)

    log.info(_header("验证完成 Validation Complete"))

    # 只有耗时大于0才显示
    if duration_seconds > 0:
        log.info(f"  耗时: {duration_seconds:.2f} 秒")


# ============================================================
# 模块测试入口
# ============================================================

if __name__ == "__main__":
    """
    模块测试入口

    用法：
        python visualizers.py

    测试内容：
        使用模拟数据测试各输出函数的显示效果
    """
    # 配置测试用的日志格式
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)-8s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    test_logger = logging.getLogger(__name__)

    print("=== visualizers.py 模块测试 ===\n")

    # 测试数据集摘要输出
    log_dataset_summary(
        yaml_path=r"C:\Users\Matri\Desktop\yolo_server\configs\data.yaml",
        nc=3,
        class_names=['head', 'ordinary_clothes', 'person', 'reflective_vest', 'safety_helmet'],
        splits_info={
            "train": {"path": r"C:\Users\Matri\Desktop\yolo_server\data\train", "count": 1000},
            "val": {"path": r"C:\Users\Matri\Desktop\yolo_server\data\test", "count": 200},
            "test": {"path": r"C:\Users\Matri\Desktop\yolo_server\data\val", "count": 0}
        },
        logger=test_logger
    )

    # 测试验证结果输出
    # log_validation_result(
    #     passed=False,
    #     invalid_count=3,
    #     uniqueness_passed=False,
    #     duplicates={"train-val": ["img1", "img2"]},
    #     logger=test_logger
    # )
    #
    # # 测试完成信息输出
    # log_completion(duration_seconds=12.5, logger=test_logger)

    print("\n测试完成！")