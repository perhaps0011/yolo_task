#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :model_utils.py
# @Time      :2025/12/22 21:26:35
# @Author    :雨霓同学
# @Project   :yolo_server
# @Function  :
# !/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模型工具：日志重命名、模型归档
"""

import re
import logging
import shutil
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


def rename_log_file(logger_instance, save_dir: Path, model_name: str) -> Path:
    """
    重命名日志文件为：trainN_时间戳_模型名.log

    Args:
        logger_instance: 日志记录器实例
        save_dir: 训练输出目录（如 runs/detect/train3）
        model_name: 模型名称（如 yolo11n）

    Returns:
        新的日志文件路径（失败返回 None）

    示例:
        原文件名: train_20251222-153045_yolo11n.log
        新文件名: train3_20251222-153045_yolo11n.log
    """
    for handler in list(logger_instance.handlers):
        if isinstance(handler, logging.FileHandler):
            old_log_file = Path(handler.baseFilename)

            # 提取时间戳
            timestamp_match = re.findall(r"(\d{8}-\d{6})", old_log_file.stem)
            if not timestamp_match:
                logger.warning("无法从日志文件名提取时间戳")
                continue

            timestamp = timestamp_match[0]
            train_prefix = save_dir.name  # 如 train3

            # 构建新文件名：train3_20251222-153045_yolo11n.log
            new_log_file = old_log_file.parent / f"{train_prefix}_{timestamp}_{model_name}.log"

            # 关闭并移除旧 handler
            handler.close()
            logger_instance.removeHandler(handler)

            # 重命名文件
            if old_log_file.exists():
                try:
                    old_log_file.rename(new_log_file)

                    # 创建新 handler（使用新文件）
                    new_handler = logging.FileHandler(new_log_file, encoding='utf-8')

                    # 复制原来的 formatter
                    if handler.formatter:
                        new_handler.setFormatter(handler.formatter)

                    logger_instance.addHandler(new_handler)
                    logger_instance.info(f"日志文件已重命名: {new_log_file.name}")

                    return new_log_file

                except OSError as e:
                    logger_instance.error(f"重命名日志文件失败: {e}")
                    # 失败时重新添加旧 handler
                    re_handler = logging.FileHandler(old_log_file, encoding='utf-8')
                    if handler.formatter:
                        re_handler.setFormatter(handler.formatter)
                    logger_instance.addHandler(re_handler)
            else:
                logger_instance.warning(f"旧日志文件不存在: {old_log_file}")

            break

    return None


def copy_checkpoint_models(
        train_dir: Path,
        model_filename: str,
        checkpoint_dir: Path
) -> dict:
    """
    复制训练好的模型到归档目录

    Args:
        train_dir: 训练输出目录（如 runs/detect/train3）
        model_filename: 模型文件名（如 yolo11n.pt）
        checkpoint_dir: 归档目录（如 models/checkpoints）

    Returns:
        {model_type: dest_path} 复制结果

    示例:
        best.pt → train3-20251222-153045-yolo11n-best.pt
        last.pt → train3-20251222-153045-yolo11n-last.pt
    """
    results = {}

    # 验证输入
    if not train_dir.is_dir():
        logger.error(f"训练目录不存在: {train_dir}")
        return results

    # 确保归档目录存在
    try:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        logger.error(f"创建归档目录失败: {e}")
        return results

    # 准备文件名组件
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base_model_name = Path(model_filename).stem  # yolo11n
    train_suffix = train_dir.name  # train3

    # 复制 best 和 last 模型
    for model_type in ['best', 'last']:
        src_path = train_dir / "weights" / f"{model_type}.pt"

        if not src_path.exists():
            logger.warning(f"模型文件不存在: {src_path}")
            continue

        # 新文件名：train3-20251222-153045-yolo11n-best.pt
        checkpoint_name = f"{train_suffix}-{timestamp}-{base_model_name}-{model_type}.pt"
        dest_path = checkpoint_dir / checkpoint_name

        try:
            shutil.copy2(src_path, dest_path)
            logger.info(f"模型已归档: {checkpoint_name}")
            results[model_type] = dest_path

        except Exception as e:
            logger.error(f"复制模型失败 ({model_type}): {e}")

    return results


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    print("=" * 80)
    print("model_utils 演示")
    print("=" * 80)

    # 创建临时测试目录
    temp_dir = Path('./') / "model_utils_demo"
    temp_dir.mkdir(exist_ok=True)

    # 1. 测试日志重命名
    print("\n1. 日志重命名测试：")

    # 创建测试日志
    log_dir = temp_dir / "logs"
    log_dir.mkdir(exist_ok=True)

    test_log = log_dir / "train_20251222-153045_yolo11n.log"
    test_log.write_text("test log content", encoding="utf-8")

    # 创建测试 logger
    test_logger = logging.getLogger("test_logger")
    test_handler = logging.FileHandler(test_log, encoding="utf-8")
    test_logger.addHandler(test_handler)

    # 模拟 save_dir
    save_dir = Path("runs/detect/train3")

    print(f"  原日志: {test_log.name}")
    new_log = rename_log_file(test_logger, save_dir, "yolo11n")
    if new_log:
        print(f"  新日志: {new_log.name}")

    # 2. 测试模型归档
    print("\n2. 模型归档测试：")

    # 创建测试模型文件
    train_dir = temp_dir / "runs/detect/train3"
    weights_dir = train_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    (weights_dir / "best.pt").write_text("best model", encoding="utf-8")
    (weights_dir / "last.pt").write_text("last model", encoding="utf-8")

    checkpoint_dir = temp_dir / "checkpoints"

    results = copy_checkpoint_models(train_dir, "yolo11n.pt", checkpoint_dir)

    print(f"  归档结果:")
    for model_type, dest_path in results.items():
        print(f"    {model_type}: {dest_path.name}")

    # 清理
    print("\n3. 清理测试文件...")
    import shutil as sh

    sh.rmtree(temp_dir)
    print("  ✓ 已清理")

    print("\n" + "=" * 80)
    print("✅ 演示完成")
    print("=" * 80)
