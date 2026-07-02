#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :validators.py
# @Time      :2025/12/21 20:23:06
# @Author    :雨霓同学
# @Project   :yolo_server
# @Function  : YOLO 数据集验证核心模块 —— 负责所有“合法性检查”相关功能

"""
本模块专注于数据集的“验证”（Validation）部分，只回答一个问题：
“这个数据集是否符合 YOLO 的规范要求？”

包含以下几类验证：
1. data.yaml 配置文件的加载与内容一致性检查
2. 图像文件与对应标签文件的存在性、一一对应关系检查
3. 单个标签文件（.txt）的格式、类别 ID、归一化坐标范围检查（支持 detection 和 segmentation）
4. train/val/test 划分之间是否出现重复图像（防止数据泄露）

所有函数均采用防御性编程风格，及早发现问题并抛出明确异常或返回详细错误信息。
"""

import yaml
import logging
from pathlib import Path
from typing import List, Dict, Tuple

# 从常量模块导入统一管理的配置项，避免魔法值散落
from utils.data_validation.core.constants import (
    IMG_EXTENSIONS,          # 支持的图像文件后缀模式列表
    YOLO_SPLITS,             # 标准划分名称：["train", "val", "test"]
    DEFAULT_ENCODING,        # 文件读取编码，统一为 utf-8
    TaskType,                # 任务类型枚举（DETECTION / SEGMENTATION）
    DETECTION_FIELDS,        # 目标检测格式每行所需字段数（5：class x y w h）
    SEGMENTATION_MIN_FIELDS, # 实例分割格式最小字段数（7：class + 至少3对坐标）
)

logger = logging.getLogger(__name__)


# ============================================================
# 1. YAML 配置验证相关函数
# ============================================================

def load_yaml_config(yaml_path: Path) -> Dict:
    """
    安全加载并解析 data.yaml 配置文件。

    为什么单独封装：
    - 集中处理文件不存在、编码问题、YAML 语法错误等常见异常
    - 让上层调用者无需重复编写 try-except 逻辑

    Args:
        yaml_path (Path): data.yaml 的完整路径

    Returns:
        Dict: 解析成功的配置字典

    Raises:
        FileNotFoundError: 文件不存在
        yaml.YAMLError: YAML 格式错误或内容不是字典
    """
    if not yaml_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {yaml_path}")

    try:
        with open(yaml_path, "r", encoding=DEFAULT_ENCODING) as f:
            config = yaml.safe_load(f)

        if not isinstance(config, dict):
            raise yaml.YAMLError("YAML 文件内容不是有效的字典结构")

        return config
    except yaml.YAMLError as e:
        # safe_load 已捕获大部分错误，这里再包装一层便于上层识别
        raise yaml.YAMLError(f"解析 data.yaml 失败: {e}")


def validate_yaml_content(config: Dict) -> Tuple[List[str], int]:
    """
    验证 data.yaml 中类别相关字段的合法性与一致性。

    主要检查点：
    - 是否存在 'names' 和 'nc' 字段
    - 'names' 是否为非空字符串列表
    - 'nc' 是否为正整数
    - len(names) 是否严格等于 nc（YOLO 训练时必须一致）

    Args:
        config (Dict): 由 load_yaml_config 返回的配置字典

    Returns:
        Tuple[List[str], int]: (类别名称列表, 类别数量 nc)

    Raises:
        ValueError: 任意检查不通过时抛出，附带清晰错误描述
    """
    names = config.get("names", [])
    nc = config.get("nc", 0)

    if not names or not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("缺少 'names' 字段或格式不正确（应为非空字符串列表）")

    if not isinstance(nc, int) or nc <= 0:
        raise ValueError("缺少 'nc' 字段或其值无效（必须为大于0的整数）")

    if len(names) != nc:
        raise ValueError(f"类别数量不一致: names 长度为 {len(names)}, nc 为 {nc}，两者必须相等")

    logger.info(f"YAML 配置验证通过：共 {nc} 个类别，名称为 {names}")
    return names, nc


# ============================================================
# 2. 图像与标签文件验证相关函数
# ============================================================

def get_image_paths(directory: Path) -> List[Path]:
    """
    递归获取指定目录下所有支持格式的图像文件路径。

    Args:
        directory (Path): 图像所在目录（如 data/train/images）

    Returns:
        List[Path]: 匹配到的图像 Path 对象列表（无顺序保证）

    Note:
        若目录不存在会记录警告并返回空列表，不会抛异常（便于上层继续处理其他划分）
    """
    if not directory.exists():
        logger.warning(f"图像目录不存在: {directory}")
        return []

    images = []
    for ext in IMG_EXTENSIONS:  # 如 "*.jpg", "*.jpeg", "*.png" 等
        images.extend(directory.glob(ext))

    if images:
        logger.info(f"目录 {directory} 下找到 {len(images)} 张图像")
    else:
        logger.warning(f"目录 {directory} 下未找到任何图像文件")

    return images


def read_label_file(label_path: Path) -> List[str]:
    """
    安全读取 YOLO 标签文件（.txt），返回按行分割的字符串列表。

    Args:
        label_path (Path): 标签文件路径

    Returns:
        List[str]: 每行内容（已去除换行符），空文件返回 []
    """
    try:
        with open(label_path, "r", encoding=DEFAULT_ENCODING) as f:
            return f.read().splitlines()
    except Exception as e:
        logger.error(f"读取标签文件失败: {label_path}，错误: {e}")
        return []


def validate_label_content(
    lines: List[str],
    nc: int,
    task_type: str = TaskType.DETECTION
) -> Tuple[bool, str]:
    """
    核心标签内容格式验证函数。

    检查内容包括：
    1. 字段数量是否符合任务类型
    2. 类别 ID 是否在合法范围 [0, nc-1]
    3. 所有坐标值是否在归一化范围 [0.0, 1.0]
    4. 所有字段是否能正确转换为数值

    Args:
        lines (List[str]): 标签文件按行分割的内容
        nc (int): 数据集类别总数（来自 data.yaml）
        task_type (str): 任务类型，默认为检测

    Returns:
        Tuple[bool, str]: (是否全部合法, 错误信息字符串；合法时错误信息为空)
    """
    # 空标签文件是合法的（表示该图像无目标）
    if not lines:
        return True, ""

    for idx, line in enumerate(lines, 1):  # 从1开始计数，便于报错定位
        parts = line.strip().split()
        if not parts:  # 空行也视为合法（某些标注工具可能产生）
            continue

        # 1. 字段数量检查
        if task_type == TaskType.DETECTION:
            expected = DETECTION_FIELDS
            if len(parts) != expected:
                return False, f"第{idx}行: 检测任务需要 {expected} 个字段（class x_center y_center w h），实际 {len(parts)} 个"
        elif task_type == TaskType.SEGMENTATION:
            if len(parts) < SEGMENTATION_MIN_FIELDS or (len(parts) - 1) % 2 != 0:
                return False, f"第{idx}行: 分割任务格式错误（class_id 后必须为偶数个坐标值，且至少3对坐标）"

        # 2. 数值类型与范围检查
        try:
            class_id = int(parts[0])
            if not (0 <= class_id < nc):
                return False, f"第{idx}行: 类别ID {class_id} 超出合法范围 [0, {nc-1}]"

            # 将坐标部分转为 float 并检查归一化范围
            coords = [float(x) for x in parts[1:]]
            if not all(0.0 <= x <= 1.0 for x in coords):
                return False, f"第{idx}行: 存在坐标值超出归一化范围 [0.0, 1.0]"

        except ValueError:
            return False, f"第{idx}行: 包含无法转换为数值的字段（要求 class_id 为整数，其余为浮点数）"

    return True, ""


def validate_image_label_pair(
    img_path: Path,
    nc: int,
    task_type: str = TaskType.DETECTION
) -> Tuple[bool, str, List[str]]:
    """
    对单张图像及其对应标签文件进行完整性与格式验证。

    标签路径推导规则（YOLO 标准布局）：
        images/train/xxx.jpg  →  labels/train/xxx.txt
    即：将 images 替换为 labels，保持同级目录结构。

    Args:
        img_path (Path): 图像文件路径
        nc (int): 类别总数
        task_type (str): 任务类型

    Returns:
        Tuple[bool, str, List[str]]:
            - 是否合法
            - 错误信息（合法时为空字符串）
            - 标签文件内容行列表（供上层统计使用）
    """
    # 构造对应的标签路径：从 images 目录向上两级到共同父目录，再进入 labels 同名文件
    label_path = img_path.parent.parent / "labels" / (img_path.stem + ".txt")

    if not label_path.exists():
        return False, f"对应的标签文件不存在: {label_path}", []

    lines = read_label_file(label_path)
    is_valid, error_msg = validate_label_content(lines, nc, task_type)

    if not is_valid:
        return False, f"标签内容错误 ({label_path}): {error_msg}", lines

    return True, "", lines


# ============================================================
# 3. 数据集划分唯一性验证（防止数据泄露）
# ============================================================

def validate_split_uniqueness(config: Dict) -> Tuple[bool, Dict[str, List[str]]]:
    """
    检查 train / val / test 三个划分之间是否出现图像文件名重复。

    重复图像会导致严重的数据泄露（data leakage），使验证集/测试集指标失去意义。
    本函数仅通过文件名 stem 比较（不比较路径），即可高效检测大多数重复情况。

    Args:
        config (Dict): 已加载的 data.yaml 配置字典

    Returns:
        Tuple[bool, Dict[str, List[str]]]:
            - 整体是否通过验证（True 表示无重复）
            - 重复详情字典，key 为 "train-val" 等，value 为示例重复文件名列表（最多前10个）
    """
    split_stems: Dict[str, set] = {}   # 每个划分的图像 stem 集合
    duplicates: Dict[str, List[str]] = {}  # 记录发现的重复对

    # Step 1: 收集每个有效划分的图像文件名 stem
    for split in YOLO_SPLITS:
        if split not in config or config[split] is None:
            logger.info(f"data.yaml 中未定义 {split} 路径，跳过该划分检查")
            continue

        split_path = Path(config[split]).resolve()
        if not split_path.exists():
            logger.warning(f"{split} 划分路径不存在: {split_path}")
            continue

        stems = {img.stem for ext in IMG_EXTENSIONS for img in split_path.glob(ext)}
        split_stems[split] = stems
        logger.info(f"{split.upper()} 划分共收集到 {len(stems)} 张唯一图像")

    # Step 2: 两两比较常见的三组划分
    comparison_pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    all_passed = True

    for s1, s2 in comparison_pairs:
        if s1 not in split_stems or s2 not in split_stems:
            continue

        common_stems = split_stems[s1].intersection(split_stems[s2])
        if common_stems:
            all_passed = False
            example_list = sorted(list(common_stems))[:10]  # 只展示前10个避免日志过长
            duplicates[f"{s1}-{s2}"] = example_list
            logger.error(f"在 {s1.upper()} 和 {s2.upper()} 划分间发现 {len(common_stems)} 张重复图像，示例: {example_list}")

    if all_passed:
        logger.info("数据集划分唯一性验证通过：train/val/test 之间无重复图像")
    else:
        logger.error("数据集划分唯一性验证失败，存在跨划分重复图像，请立即处理！")

    return all_passed, duplicates


# ============================================================
# 直接运行时的简单测试入口（便于本地快速验证）
# ============================================================

if __name__ == "__main__":
    """
    当直接执行 python validators.py 时，提供一个简易的命令行测试功能。
    用于快速检查单个划分（如 train）的图像-标签对是否合法。
    注意：这仅用于开发调试，不建议在生产流程中依赖此入口。
    """
    import sys
    from pathlib import Path

    # 默认测试路径（可根据实际情况修改）
    default_data_path = Path(r"C:\Users\Matri\Desktop\yolo_server\data\train")
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_data_path

    print(f"=== 开始验证数据集划分: {data_path} ===\n")

    images_dir = data_path / "images"
    images_ = get_image_paths(images_dir)
    print(f"在 {images_dir} 下找到 {len(images_)} 张图像\n")

    if not images_:
        print("未找到任何图像文件，请检查路径是否正确")
        sys.exit(1)

    # 这里假设类别数为 5（实际使用时应从 data.yaml 读取）
    nc_assumed = 5
    invalid_count = 0

    print("正在逐张检查图像-标签对合法性...\n")
    for img_path in images_:
        is_valid, error_msg, _ = validate_image_label_pair(img_path, nc_assumed, TaskType.DETECTION)
        if not is_valid:
            print(f"✗ 不合法 - {img_path.name} → {error_msg}")
            invalid_count += 1
        # else:
        #     print(f"✓ 通过 - {img_path.name}")

    print(f"\n=== 验证完成 ===")
    print(f"总图像数   : {len(images_)}")
    print(f"验证通过   : {len(images_) - invalid_count}")
    print(f"验证失败   : {invalid_count}")

    if invalid_count == 0:
        print("\n恭喜！当前划分所有图像-标签对均合法！")
    else:
        print(f"\n发现 {invalid_count} 个问题，请根据上方信息修复后重新训练。")