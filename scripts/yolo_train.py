#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :yolo_train.py
# @Time      :2025/12/22 20:43:39
# @Author    :雨霓同学
# @Project   :yolo_server
# @Function  :YOLO 训练脚本（极简版）
"""
YOLO 训练脚本

使用示例：
    # 使用默认配置
    python scripts/yolo_train.py

    # 指定配置文件
    python scripts/yolo_train.py --config configs/train.yaml

    # 覆盖配置参数
    python scripts/yolo_train.py --config configs/train.yaml --epochs 200 --batch 32

    # 快速调试
    python scripts/yolo_train.py --epochs 10 --batch 8 --device cpu
"""

import argparse
import sys
from pathlib import Path

import sys
# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.config.base import ProjectConfig
from utils.training.service import TrainService

import matplotlib.pyplot as plt

# 全局放大字体（建议 1.4~2.0 倍，看你屏幕大小）
import matplotlib.pyplot as plt
import seaborn as sns
import functools

original_heatmap = sns.heatmap

@functools.wraps(original_heatmap)
def patched_heatmap(*args, **kwargs):
    kwargs.setdefault('linewidths', 1)     # 如果没传就强制用
    kwargs.setdefault('linecolor', 'white')
    return original_heatmap(*args, **kwargs)

sns.heatmap = patched_heatmap
# ------------------- 学术出版友好设置 -------------------
plt.rcParams.update({
    # 字体（你已经有的，很棒）
    'font.family': ['Times New Roman', 'SimSun'],  # 英文优先Times，中文用SimSun
    'font.size': 14,
    'axes.titlesize': 18,
    'axes.labelsize': 16,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 14,
    'figure.titlesize': 20,

    # 高质量保存核心参数（会影响所有 plt.savefig）
    'savefig.dpi': 600,          # 学术常用 300~600，建议600
    'savefig.format': 'png',     # 或 'pdf'/'eps'（矢量）
    'savefig.bbox': 'tight',     # 自动裁掉多余白边！！超级重要
    'savefig.pad_inches': 0.1,   # tight模式下的小padding，0.05~0.15都行，0也ok
    'figure.constrained_layout.use': True,  # 自动紧凑布局，防止标签挤压
})
def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="YOLO 训练脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
基础训练:
    python scripts/yolo_train.py --data data.yaml --epochs 100

0使用配置文件:
    python scripts/yolo_train.py --config configs/train.yaml

覆盖配置参数:
    python scripts/yolo_train.py --config configs/train.yaml --batch 32 --lr0 0.001

指定GPU:
    python scripts/yolo_train.py --device 0
    python scripts/yolo_train.py --device 0,1  # 多GPU
        """
    )

    # 配置文件
    parser.add_argument(
        "--config",
        type=str,
        default="train.yaml", # 如果没有这一句,会使用YAML配置文件中的参数0
        help="YAML 配置文件路径 (默认: configs/train.yaml)"
    )

    # 核心参数
    parser.add_argument(
        "--model",
        type=str,
        default="yolo12n.pt",
        help="模型路径 (.pt 或 .yaml，默认: yolo11n.pt)"
    )

    parser.add_argument(
        "--data",
        type=str,
        default="data.yaml",
        help="数据集配置文件 (默认: data.yaml)"
    )

    # 训练控制
    parser.add_argument("--epochs",default=3, type=int, help="训练轮数")
    parser.add_argument("--batch", default=16, type=int, help="批次大小")
    parser.add_argument("--imgsz", type=int, help="输入图像尺寸")
    parser.add_argument("--device", type=str, help="训练设备 (0/cpu/0,1)")

    # 优化器
    parser.add_argument("--lr0", type=float, help="初始学习率")
    parser.add_argument("--optimizer", type=str, help="优化器类型")

    # 输出
    parser.add_argument("--project", type=str, help="输出项目目录")
    parser.add_argument("--name", type=str, help="实验名称")
    parser.add_argument("--exist-ok", action="store_true", help="允许覆盖已有目录")


    # 训练策略
    parser.add_argument("--patience", type=int, help="Early stopping 耐心值")
    parser.add_argument("--resume", action="store_true", help="恢复训练")
    parser.add_argument("--pretrained", type=str, help="预训练权重")

    # 验证
    parser.add_argument("--val", action="store_true", help="训练期间验证")
    parser.add_argument("--no-val", dest="val", action="store_false", help="不进行验证")
    parser.set_defaults(val=None)

    # 其他
    parser.add_argument("--workers",default=8, type=int, help="数据加载线程数")
    parser.add_argument("--seed", type=int, help="随机种子")

    return parser.parse_args()


def main():
    """主函数"""
    try:
        # 1. 解析参数
        args = parse_args()

        # 2. 创建项目配置
        project_config = ProjectConfig(root_dir=project_root)

        # 3. 创建训练服务
        service = TrainService(project_config)

        # 4. 转换参数为字典（过滤 None 值）
        cli_args = {
            k: v for k, v in vars(args).items()
            if v is not None and k != "config"
        }

        # 5. 执行训练（所有日志由 service 内部处理）
        result = service.train(
            yaml_path=args.config,
            cli_args=cli_args
        )
        # 6. 返回状态码（成功=0, 失败=1）
        return 0 if result.success else 1

    except KeyboardInterrupt:
        # Ctrl+C 中断
        return 130

    except Exception as e:
        # 未预期的错误
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())