#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :result_utils.py
# @Time      :2025/6/26 14:30:50
# @Author    :雨霓同学
# @Project   :BTD
# @Function  :训练结果记录工具

import logging
from datetime import datetime
from typing import Optional, Dict, Any
import json
import numpy as np

from utils.common.string_utils import pad_to_width


def log_results(
        results,
        model_trainer=None,
        logger: Optional[logging.Logger] = None
) -> Dict[str, Any]:
    """
    智能地记录 YOLO 模型（检测或分割任务）的评估结果信息。
    根据 tasks 类型自动提取并展示相关指标。

    Args:
        results: Ultralytics 的 DetMetrics 或 SegmentMetrics 对象，
                包含模型的评估结果。
        model_trainer: (可选) Ultralytics 的 Trainer 对象，用于获取 save_dir，
                    以防 results 对象中缺失或不准确。
        logger: (可选) 日志记录器，如果为 None 则使用模块级 logger

    Returns:
        dict: 包含模型评估结果的结构化字典。
    """
    # 如果没有传入 logger，使用模块级 logger
    if logger is None:
        logger = logging.getLogger(__name__)

    def safe_float_conversion(value, default_val=np.nan):
        """安全地转换为 float"""
        if value is None:
            return default_val
        try:
            return float(value)
        except (TypeError, ValueError):
            return default_val

    # --- 1. 提取通用信息 ---
    task = getattr(results, 'task', 'unknown_task')

    # 优先从 results.save_dir 获取，如果为空则尝试从 model_trainer 获取
    save_dir_from_results = getattr(results, 'save_dir', None)
    if save_dir_from_results:
        save_dir = str(save_dir_from_results)
    elif model_trainer and hasattr(model_trainer, 'save_dir'):
        save_dir = str(model_trainer.save_dir)
        logger.info(f"从 model.trainer.save_dir 获取到模型保存路径: {save_dir}")
    else:
        save_dir = 'N/A'
        logger.warning("未能从 results 或 model.trainer 获取到有效的模型保存路径。")

    fitness = safe_float_conversion(getattr(results, 'fitness', np.nan))
    names = getattr(results, 'names', {})
    maps = getattr(results, 'maps', np.array([]))

    # 提取速度信息
    speed = getattr(results, 'speed', {})
    preprocess_ms = safe_float_conversion(speed.get('preprocess'))
    inference_ms = safe_float_conversion(speed.get('inference'))
    loss_ms = safe_float_conversion(speed.get('loss'))
    postprocess_ms = safe_float_conversion(speed.get('postprocess'))

    # 计算总时间
    if all(not np.isnan(v) for v in [preprocess_ms, inference_ms, loss_ms, postprocess_ms]):
        total_time_ms = preprocess_ms + inference_ms + loss_ms + postprocess_ms
    else:
        total_time_ms = np.nan

    # 提取指标字典
    metrics_dict = getattr(results, 'results_dict', {})

    # --- 2. 构建结果数据结构 ---
    result_data = {
        "task": task,
        "save_dir": save_dir,
        "timestamp": datetime.now().isoformat(),
        "speed_ms_per_image": {
            "preprocess": preprocess_ms,
            "inference": inference_ms,
            "loss": loss_ms,
            "postprocess": postprocess_ms,
            "total_processing": total_time_ms
        },
        "overall_metrics": {
            "fitness": fitness
        },
        "class_mAP50-95": {}
    }

    # 添加其他指标
    for key, value in metrics_dict.items():
        result_data["overall_metrics"][key] = safe_float_conversion(value)

    # 添加类别级别的 mAP
    if names and maps.size > 0:
        for idx, class_name in names.items():
            if idx < maps.size:
                result_data["class_mAP50-95"][class_name] = safe_float_conversion(maps[idx])
            else:
                logger.warning(f"类别 '{class_name}' ({idx}) 没有对应的mAP值。可能 maps 数组长度不足。")
    else:
        logger.info("未获取到类别名称或类别 mAP 数据。")

    # --- 3. 日志输出 ---

    logger.info(f"YOLO 训练结果总结 ({task.capitalize()} Task)")
    logger.info('=' * 60)

    key_width = 20

    # 基本信息
    logger.info(f"基本信息".center(60))
    logger.info('-' * 60)
    logger.info(f"{pad_to_width('任务类型', key_width)}: {task}")
    logger.info(f"{pad_to_width('保存目录', key_width)}: {save_dir}")
    logger.info(f"{pad_to_width('时间戳', key_width)}: {result_data['timestamp']}")

    # 处理速度
    logger.info(f"处理速度 (ms/image)".center(60))
    logger.info('=' * 60)
    speed_info = result_data['speed_ms_per_image']
    logger.info(f"{pad_to_width('预处理', key_width)}: {speed_info.get('preprocess', np.nan):.3f} ms")
    logger.info(f"{pad_to_width('推理', key_width)}: {speed_info.get('inference', np.nan):.3f} ms")
    logger.info(f"{pad_to_width('损失计算', key_width)}: {speed_info.get('loss', np.nan):.3f} ms")
    logger.info(f"{pad_to_width('后处理', key_width)}: {speed_info.get('postprocess', np.nan):.3f} ms")
    logger.info(f"{pad_to_width('总计', key_width)}: {speed_info.get('total_processing', np.nan):.3f} ms")

    # 整体评估指标
    logger.info(f"整体评估指标".center(60))
    logger.info('-' * 60)
    overall = result_data['overall_metrics']
    logger.info(f"{pad_to_width('Fitness 分数', key_width)}: {overall.get('fitness', np.nan):.4f}")

    if task == 'detect' or task == 'segment':
        # 检测/分割任务的边界框指标
        logger.info(f"{pad_to_width('Precision(B)', key_width)}: {overall.get('metrics/precision(B)', np.nan):.4f}")
        logger.info(f"{pad_to_width('Recall(B)', key_width)}: {overall.get('metrics/recall(B)', np.nan):.4f}")
        logger.info(f"{pad_to_width('mAP50(B)', key_width)}: {overall.get('metrics/mAP50(B)', np.nan):.4f}")
        logger.info(f"{pad_to_width('mAP50-95(B)', key_width)}: {overall.get('metrics/mAP50-95(B)', np.nan):.4f}")

        # 分割任务的掩码指标
        if task == 'segment':
            logger.info(f"掩码指标".center(60))
            logger.info('-' * 60)
            logger.info(f"{pad_to_width('Precision(M)', key_width)}: {overall.get('metrics/precision(M)', np.nan):.4f}")
            logger.info(f"{pad_to_width('Recall(M)', key_width)}: {overall.get('metrics/recall(M)', np.nan):.4f}")
            logger.info(f"{pad_to_width('mAP50(M)', key_width)}: {overall.get('metrics/mAP50(M)', np.nan):.4f}")
            logger.info(f"{pad_to_width('mAP50-95(M)', key_width)}: {overall.get('metrics/mAP50-95(M)', np.nan):.4f}")
    else:
        logger.info(f"当前任务类型 '{task}' 的详细评估指标未完全支持。")
        for key, value in overall.items():
            if key not in ['fitness', 'metrics/precision(B)', 'metrics/recall(B)',
                        'metrics/mAP50(B)', 'metrics/mAP50-95(B)',
                        'metrics/precision(M)', 'metrics/recall(M)',
                        'metrics/mAP50(M)', 'metrics/mAP50-95(M)']:
                logger.info(f"{pad_to_width(key, key_width)}: {value:.4f}")

    # 类别级别的 mAP
    if result_data['class_mAP50-95']:
        logger.info(f"类别级别 mAP@0.5:0.95 (Box)".center(60))
        logger.info('-' * 60)

        valid_class_maps = {k: v for k, v in result_data['class_mAP50-95'].items() if not np.isnan(v)}
        if valid_class_maps:
            # 按 mAP 降序排序
            sorted_class_maps = sorted(valid_class_maps.items(), key=lambda item: item[1], reverse=True)
            for class_name, mAP_value in sorted_class_maps:
                logger.info(f"{pad_to_width(class_name, key_width)}: {mAP_value:.4f}")
        else:
            logger.warning("所有类别 mAP 值均为 NaN，无法进行排序和打印。")
    else:
        logger.warning("未获取到类别级别的 mAP 数据。")

    logger.info('=' * 60)

    return result_data


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


    class MockTrainer:
        """模拟训练器"""

        def __init__(self, save_dir):
            self.save_dir = save_dir


    class MockDetMetrics:
        """模拟检测指标"""

        def __init__(self, use_none_for_save_dir=False):
            self.ap_class_index = np.array([0, 1, 2])
            self.fitness = np.float64(0.32892779095815666)
            self.maps = np.array([0.31131, 0.35184, 0.26699])
            self.names = {0: 'glioma_tumor', 1: 'meningioma_tumor', 2: 'pituitary_tumor'}
            self.results_dict = {
                'metrics/precision(B)': np.float64(0.7081976737523137),
                'metrics/recall(B)': np.float64(0.15791069143002587),
                'metrics/mAP50(B)': np.float64(0.4988374355141157),
                'metrics/mAP50-95(B)': np.float64(0.3100489415630501),
                'fitness': np.float64(0.32892779095815666)
            }
            self.speed = {
                'preprocess': 0.18323289473779655,
                'inference': 2.5247460526280086,
                'loss': 0.0005986842097627232,
                'postprocess': 2.7326578947335483
            }
            self.save_dir = None if use_none_for_save_dir else 'runs/detect/train_det'
            self.task = 'detect'


    # --- 测试 1: 使用默认 logger ---
    print("\n" + "=" * 80)
    print("测试 1: 使用默认 logger")
    print("=" * 80)
    det_results_normal = MockDetMetrics()
    logged_det_info_normal = log_results(det_results_normal)
    print("\n检测任务结果 (JSON):")
    print(json.dumps(logged_det_info_normal, indent=4, ensure_ascii=False))

    # --- 测试 2: 使用自定义 logger ---
    print("\n" + "=" * 80)
    print("测试 2: 使用自定义 logger")
    print("=" * 80)
    custom_logger = logging.getLogger("custom_test")
    custom_logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    custom_logger.addHandler(handler)

    mock_trainer = MockTrainer(save_dir='runs/detect/train_det_from_trainer')
    det_results_no_save_dir = MockDetMetrics(use_none_for_save_dir=True)
    logged_det_info_from_trainer = log_results(
        det_results_no_save_dir,
        model_trainer=mock_trainer,
        logger=custom_logger
    )
    print("\n检测任务结果 (JSON):")
    print(json.dumps(logged_det_info_from_trainer, indent=4, ensure_ascii=False))

    # --- 测试 3: save_dir 完全缺失 ---
    print("\n" + "=" * 80)
    print("测试 3: save_dir 完全缺失")
    print("=" * 80)
    det_results_completely_missing = MockDetMetrics(use_none_for_save_dir=True)
    logged_det_info_missing = log_results(det_results_completely_missing, logger=custom_logger)
    print("\n检测任务结果 (JSON):")
    print(json.dumps(logged_det_info_missing, indent=4, ensure_ascii=False))

    print("\n✅ 测试完成！")