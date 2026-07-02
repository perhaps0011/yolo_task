#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""
图表生成模块

职责：
    生成符合学术/企业规范的数据可视化图表

图表类型：
    1. 类别分布柱状图 (class_distribution)
    2. Bbox 面积分布直方图 (bbox_area_histogram) - 三子图水平布局
    3. 宽高比分布直方图 (aspect_ratio_histogram) - 三子图水平布局
    4. 划分数据量环形图 (split_comparison) - 环状饼图
    5. 类别均衡性热力图 (class_balance_heatmap) - 新增

学术规范：
    - 分辨率：300 DPI
    - 字体：Arial（英文），SimHei（中文）
    - 配色：色盲友好配色方案
"""

import logging
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

from utils.data_validation.core.analyzers import SplitStatistics

logger = logging.getLogger(__name__)


# ============================================================
# 学术规范配置
# ============================================================

class AcademicStyle:
    """学术图表样式配置"""

    # 分辨率与尺寸
    DPI = 300
    FIGURE_SIZE_SINGLE = (8, 6)
    FIGURE_SIZE_WIDE = (14, 5)  # 三子图水平布局
    FIGURE_SIZE_SQUARE = (8, 8)
    FIGURE_SIZE_HEATMAP = (10, 6)  # 热力图尺寸

    # 字体配置
    FONT_FAMILY = ['Times New Roman','Simsun']
    FONT_FAMILY_CN = 'Simsun'
    FONT_SIZE_TITLE = 14
    FONT_SIZE_SUBTITLE = 12  # 子图标题
    FONT_SIZE_LABEL = 12
    FONT_SIZE_TICK = 10
    FONT_SIZE_LEGEND = 10
    FONT_SIZE_ANNOTATION = 10
    FONT_SIZE_PIE = 12  # 饼图字体（大些）

    # 配色方案（色盲友好）
    COLORS = [
        '#648FFF',  # 蓝色
        '#785EF0',  # 紫色
        '#DC267F',  # 品红
        '#FE6100',  # 橙色
        '#FFB000',  # 黄色
        '#009E73',  # 青绿
        '#56B4E9',  # 天蓝
        '#E69F00',  # 橙黄
        '#F0E442',  # 亮黄
        '#0072B2',  # 深蓝
    ]

    # 划分专用颜色
    SPLIT_COLORS = {
        'train': '#648FFF',  # 蓝色
        'val': '#FE6100',  # 橙色
        'test': '#009E73',  # 青绿
    }

    # 网格与边框
    GRID_ALPHA = 0.3
    GRID_LINESTYLE = '--'
    SPINE_LINEWIDTH = 1.2

    # 柱状图
    BAR_WIDTH = 0.6
    BAR_EDGE_COLOR = 'black'
    BAR_EDGE_WIDTH = 0.8

    # 直方图
    HIST_BINS = 30
    HIST_ALPHA = 0.7


# ============================================================
# 图表生成器
# ============================================================

class ChartGenerator:
    """
    图表生成器

    Example:
        generator = ChartGenerator(output_dir=Path("figures"))
        generator.generate_all(split_stats, class_names, splits_info)
    """

    def __init__(
            self,
            output_dir: Path,
            style: AcademicStyle = None,
            logger_instance: logging.Logger = None
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.style = style or AcademicStyle()
        self.logger = logger_instance or logger

        self._apply_global_style()

    def _apply_global_style(self):
        """应用全局样式"""
        plt.rcParams.update({
            'font.family': self.style.FONT_FAMILY,
            'font.size': self.style.FONT_SIZE_TICK,
            'axes.titlesize': self.style.FONT_SIZE_TITLE,
            'axes.labelsize': self.style.FONT_SIZE_LABEL,
            'xtick.labelsize': self.style.FONT_SIZE_TICK,
            'ytick.labelsize': self.style.FONT_SIZE_TICK,
            'legend.fontsize': self.style.FONT_SIZE_LEGEND,
            'axes.linewidth': self.style.SPINE_LINEWIDTH,
            'grid.linestyle': self.style.GRID_LINESTYLE,
            'grid.alpha': self.style.GRID_ALPHA,
            'figure.autolayout': True,
            'savefig.dpi': self.style.DPI,
            'savefig.bbox': 'tight',
        })

        try:
            plt.rcParams['axes.unicode_minus'] = False
            if any(self.style.FONT_FAMILY_CN in f.name for f in fm.fontManager.ttflist):
                plt.rcParams['font.sans-serif'] = [self.style.FONT_FAMILY_CN, self.style.FONT_FAMILY]
        except Exception:
            pass

    def _save_figure(self, fig: plt.Figure, filename: str) -> Path:
        """保存图表"""
        filepath = self.output_dir / filename
        fig.savefig(filepath, dpi=self.style.DPI, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        self.logger.info(f"图表已保存: {filepath}")
        return filepath

    # ----------------------------------------------------------
    # 1. 类别分布柱状图（保持不变）
    # ----------------------------------------------------------

    def plot_class_distribution(
            self,
            split_stats: Dict[str, SplitStatistics],
            class_names: List[str],
            filename: str = "class_distribution.png"
    ) -> Path:
        """绘制类别分布柱状图"""
        splits = list(split_stats.keys())
        n_classes = len(class_names)
        n_splits = len(splits)

        fig, ax = plt.subplots(figsize=self.style.FIGURE_SIZE_SINGLE)

        x = np.arange(n_classes)
        width = 0.8 / n_splits

        for i, split_name in enumerate(splits):
            stats = split_stats[split_name]
            counts = [
                stats.class_stats[cid].instance_count if cid in stats.class_stats else 0
                for cid in range(n_classes)
            ]

            offset = (i - n_splits / 2 + 0.5) * width
            color = self.style.SPLIT_COLORS.get(split_name, self.style.COLORS[i])

            bars = ax.bar(
                x + offset, counts, width,
                label=split_name.upper(),
                color=color,
                edgecolor=self.style.BAR_EDGE_COLOR,
                linewidth=self.style.BAR_EDGE_WIDTH
            )

            for bar, count in zip(bars, counts):
                if count > 0:
                    ax.annotate(
                        f'{count}',
                        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3),
                        textcoords='offset points',
                        ha='center', va='bottom',
                        fontsize=self.style.FONT_SIZE_ANNOTATION
                    )

        ax.set_xlabel('Class')
        ax.set_ylabel('Instance Count')
        ax.set_title('Class Distribution Across Splits')
        ax.set_xticks(x)
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.legend(loc='upper right')
        ax.grid(axis='y', alpha=self.style.GRID_ALPHA, linestyle=self.style.GRID_LINESTYLE)
        ax.set_ylim(bottom=0)

        return self._save_figure(fig, filename)

    # ----------------------------------------------------------
    # 2. Bbox 面积分布直方图（三子图水平布局）
    # ----------------------------------------------------------

    def plot_bbox_area_histogram(
            self,
            split_stats: Dict[str, SplitStatistics],
            filename: str = "bbox_area_histogram.png"
    ) -> Path:
        """
        绘制 Bbox 面积分布直方图

        三个子图水平布局，每个划分独立展示
        """
        splits = list(split_stats.keys())
        n_splits = len(splits)

        # 创建子图
        fig, axes = plt.subplots(1, n_splits, figsize=self.style.FIGURE_SIZE_WIDE, sharey=True)

        # 如果只有一个划分，确保 axes 是列表
        if n_splits == 1:
            axes = [axes]

        # 收集所有面积数据，确定统一的 bin 范围
        all_areas = []
        for stats in split_stats.values():
            for cs in stats.class_stats.values():
                all_areas.extend(cs.bbox_areas)

        if not all_areas:
            plt.close(fig)
            self.logger.warning("没有面积数据可绘制")
            return None

        # 统一的 bin 范围
        bins = np.linspace(0, max(all_areas) * 1.1, self.style.HIST_BINS)

        # 绘制每个子图
        for ax, split_name in zip(axes, splits):
            stats = split_stats[split_name]
            areas = []
            for cs in stats.class_stats.values():
                areas.extend(cs.bbox_areas)

            color = self.style.SPLIT_COLORS.get(split_name, self.style.COLORS[0])

            if areas:
                ax.hist(
                    areas, bins=bins,
                    color=color, alpha=self.style.HIST_ALPHA,
                    edgecolor='white', linewidth=0.5
                )

                # 添加统计信息
                mean_val = np.mean(areas)
                ax.axvline(mean_val, color='red', linestyle='--', linewidth=1.5, label=f'Mean: {mean_val:.4f}')
                ax.legend(loc='upper right', fontsize=self.style.FONT_SIZE_ANNOTATION)

            ax.set_title(f'{split_name.upper()} (n={len(areas)})', fontsize=self.style.FONT_SIZE_SUBTITLE)
            ax.set_xlabel('Normalized Bbox Area')
            ax.grid(axis='y', alpha=self.style.GRID_ALPHA, linestyle=self.style.GRID_LINESTYLE)

        # 只在最左边显示 y 轴标签
        axes[0].set_ylabel('Frequency')

        # 总标题
        fig.suptitle('Bounding Box Area Distribution', fontsize=self.style.FONT_SIZE_TITLE, y=1.02)

        plt.tight_layout()
        return self._save_figure(fig, filename)

    # ----------------------------------------------------------
    # 3. 宽高比分布直方图（三子图水平布局）
    # ----------------------------------------------------------

    def plot_aspect_ratio_histogram(
            self,
            split_stats: Dict[str, SplitStatistics],
            filename: str = "aspect_ratio_histogram.png"
    ) -> Path:
        """
        绘制宽高比分布直方图

        三个子图水平布局，每个划分独立展示
        """
        splits = list(split_stats.keys())
        n_splits = len(splits)

        fig, axes = plt.subplots(1, n_splits, figsize=self.style.FIGURE_SIZE_WIDE, sharey=True)

        if n_splits == 1:
            axes = [axes]

        # 收集所有宽高比数据
        all_ratios = []
        for stats in split_stats.values():
            for cs in stats.class_stats.values():
                all_ratios.extend(cs.bbox_aspect_ratios)

        if not all_ratios:
            plt.close(fig)
            self.logger.warning("没有宽高比数据可绘制")
            return None

        # 统一的 bin 范围
        bins = np.linspace(0, min(max(all_ratios) * 1.1, 5), self.style.HIST_BINS)

        for ax, split_name in zip(axes, splits):
            stats = split_stats[split_name]
            ratios = []
            for cs in stats.class_stats.values():
                ratios.extend(cs.bbox_aspect_ratios)

            color = self.style.SPLIT_COLORS.get(split_name, self.style.COLORS[0])

            if ratios:
                ax.hist(
                    ratios, bins=bins,
                    color=color, alpha=self.style.HIST_ALPHA,
                    edgecolor='white', linewidth=0.5
                )

                # 添加 1:1 参考线和均值
                ax.axvline(1.0, color='gray', linestyle=':', linewidth=1.5, alpha=0.7, label='Square (1:1)')
                mean_val = np.mean(ratios)
                ax.axvline(mean_val, color='red', linestyle='--', linewidth=1.5, label=f'Mean: {mean_val:.2f}')
                ax.legend(loc='upper right', fontsize=self.style.FONT_SIZE_ANNOTATION)

            ax.set_title(f'{split_name.upper()} (n={len(ratios)})', fontsize=self.style.FONT_SIZE_SUBTITLE)
            ax.set_xlabel('Aspect Ratio (W/H)')
            ax.grid(axis='y', alpha=self.style.GRID_ALPHA, linestyle=self.style.GRID_LINESTYLE)

        axes[0].set_ylabel('Frequency')
        fig.suptitle('Bounding Box Aspect Ratio Distribution', fontsize=self.style.FONT_SIZE_TITLE, y=1.02)

        plt.tight_layout()
        return self._save_figure(fig, filename)

    # ----------------------------------------------------------
    # 4. 划分数据量环形图
    # ----------------------------------------------------------

    def plot_split_comparison(
            self,
            splits_info: Dict[str, Dict],
            filename: str = "split_comparison.png"
    ) -> Path:
        """
        绘制划分数据量环形饼图

        中空环形设计，字体加大，更清晰
        """
        fig, ax = plt.subplots(figsize=self.style.FIGURE_SIZE_SQUARE)

        # 准备数据
        labels = []
        sizes = []
        colors = []

        for split_name, info in splits_info.items():
            count = info.get('count', 0)
            if count > 0:
                labels.append(split_name.upper())
                sizes.append(count)
                colors.append(self.style.SPLIT_COLORS.get(split_name, self.style.COLORS[len(colors)]))

        if not sizes:
            plt.close(fig)
            self.logger.warning("没有数据可绘制饼图")
            return None

        # 绘制环形图
        wedges, texts, autotexts = ax.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct=lambda pct: f'{pct:.1f}%\n({int(pct / 100 * sum(sizes))})',
            startangle=90,
            explode=[0.02] * len(sizes),
            wedgeprops={
                'edgecolor': 'white',
                'linewidth': 2,
                'width': 0.6  # 环形宽度，小于1形成中空
            },
            pctdistance=0.75  # 百分比标签位置
        )

        # 设置字体大小
        for text in texts:
            text.set_fontsize(self.style.FONT_SIZE_PIE)
            text.set_fontweight('bold')

        for autotext in autotexts:
            autotext.set_fontsize(self.style.FONT_SIZE_PIE)
            autotext.set_fontweight('bold')
            autotext.set_color('white')

        # 中心添加总数
        total = sum(sizes)
        ax.text(0, 0, f'Total\n{total}', ha='center', va='center',
                fontsize=self.style.FONT_SIZE_TITLE + 2, fontweight='bold')

        ax.set_title('Dataset Split Distribution', fontsize=self.style.FONT_SIZE_TITLE, pad=20)
        ax.axis('equal')

        return self._save_figure(fig, filename)

    # ----------------------------------------------------------
    # 5. 类别均衡性热力图（新增）
    # ----------------------------------------------------------

    def plot_class_balance_heatmap(
            self,
            split_stats: Dict[str, SplitStatistics],
            class_names: List[str],
            filename: str = "class_balance_heatmap.png"
    ) -> Path:
        """
        绘制类别均衡性热力图

        展示各划分中每个类别的样本占比，便于发现不均衡问题
        行：类别
        列：划分 (train/val/test)
        颜色：该类别在该划分中的实例占比
        """
        splits = list(split_stats.keys())
        n_classes = len(class_names)
        n_splits = len(splits)

        # 构建数据矩阵（百分比）
        data = np.zeros((n_classes, n_splits))

        for j, split_name in enumerate(splits):
            stats = split_stats[split_name]
            total = stats.total_instances if stats.total_instances > 0 else 1

            for i in range(n_classes):
                if i in stats.class_stats:
                    data[i, j] = stats.class_stats[i].instance_count / total * 100

        # 创建图表
        fig, ax = plt.subplots(figsize=self.style.FIGURE_SIZE_HEATMAP)

        # 绘制热力图
        im = ax.imshow(data, cmap='YlOrRd', aspect='auto')

        # 添加颜色条
        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Percentage (%)', fontsize=self.style.FONT_SIZE_LABEL)

        # 设置坐标轴
        ax.set_xticks(np.arange(n_splits))
        ax.set_yticks(np.arange(n_classes))
        ax.set_xticklabels([s.upper() for s in splits], fontsize=self.style.FONT_SIZE_LABEL)
        ax.set_yticklabels(class_names, fontsize=self.style.FONT_SIZE_TICK)

        # 在每个格子中显示数值
        for i in range(n_classes):
            for j in range(n_splits):
                value = data[i, j]
                # 根据背景色选择文字颜色
                text_color = 'white' if value > 50 else 'black'
                ax.text(j, i, f'{value:.1f}%', ha='center', va='center',
                        color=text_color, fontsize=self.style.FONT_SIZE_ANNOTATION)

        ax.set_xlabel('Split', fontsize=self.style.FONT_SIZE_LABEL)
        ax.set_ylabel('Class', fontsize=self.style.FONT_SIZE_LABEL)
        ax.set_title('Class Distribution Balance Across Splits', fontsize=self.style.FONT_SIZE_TITLE, pad=15)

        plt.tight_layout()
        return self._save_figure(fig, filename)

    # ----------------------------------------------------------
    # 6. 各划分类别数量对比图（新增）
    # ----------------------------------------------------------

    def plot_class_count_comparison(
            self,
            split_stats: Dict[str, SplitStatistics],
            class_names: List[str],
            filename: str = "class_count_comparison.png"
    ) -> Path:
        """
        绘制各划分类别数量对比图（堆叠水平条形图）

        每个类别一行，展示在各划分中的数量
        便于直观对比同一类别在不同划分中的分布
        """
        splits = list(split_stats.keys())
        n_classes = len(class_names)

        fig, ax = plt.subplots(figsize=(10, max(6, n_classes * 0.5)))

        y = np.arange(n_classes)
        bar_height = 0.25

        for i, split_name in enumerate(splits):
            stats = split_stats[split_name]
            counts = [
                stats.class_stats[cid].instance_count if cid in stats.class_stats else 0
                for cid in range(n_classes)
            ]

            offset = (i - len(splits) / 2 + 0.5) * bar_height
            color = self.style.SPLIT_COLORS.get(split_name, self.style.COLORS[i])

            bars = ax.barh(y + offset, counts, bar_height, label=split_name.upper(), color=color)

            # 添加数值标签
            for bar, count in zip(bars, counts):
                if count > 0:
                    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                            f'{count}', va='center', fontsize=self.style.FONT_SIZE_ANNOTATION)

        ax.set_yticks(y)
        ax.set_yticklabels(class_names)
        ax.set_xlabel('Instance Count')
        ax.set_ylabel('Class')
        ax.set_title('Class Instance Count Comparison Across Splits', fontsize=self.style.FONT_SIZE_TITLE)
        ax.legend(loc='lower right')
        ax.grid(axis='x', alpha=self.style.GRID_ALPHA, linestyle=self.style.GRID_LINESTYLE)

        plt.tight_layout()
        return self._save_figure(fig, filename)

    # ----------------------------------------------------------
    # 批量生成所有图表
    # ----------------------------------------------------------

    def generate_all(
            self,
            split_stats: Dict[str, SplitStatistics],
            class_names: List[str],
            splits_info: Dict[str, Dict]
    ) -> Dict[str, Path]:
        """批量生成所有图表"""
        self.logger.info("开始生成数据可视化图表...")

        generated_files = {}

        # 1. 类别分布柱状图
        try:
            path = self.plot_class_distribution(split_stats, class_names)
            generated_files['class_distribution'] = path
        except Exception as e:
            self.logger.error(f"生成类别分布图失败: {e}")

        # 2. Bbox 面积直方图（三子图）
        try:
            path = self.plot_bbox_area_histogram(split_stats)
            if path:
                generated_files['bbox_area_histogram'] = path
        except Exception as e:
            self.logger.error(f"生成面积直方图失败: {e}")

        # 3. 宽高比直方图（三子图）
        try:
            path = self.plot_aspect_ratio_histogram(split_stats)
            if path:
                generated_files['aspect_ratio_histogram'] = path
        except Exception as e:
            self.logger.error(f"生成宽高比直方图失败: {e}")

        # 4. 划分对比环形图
        try:
            path = self.plot_split_comparison(splits_info)
            if path:
                generated_files['split_comparison'] = path
        except Exception as e:
            self.logger.error(f"生成划分对比图失败: {e}")

        # 5. 类别均衡性热力图（新增）
        try:
            path = self.plot_class_balance_heatmap(split_stats, class_names)
            generated_files['class_balance_heatmap'] = path
        except Exception as e:
            self.logger.error(f"生成均衡性热力图失败: {e}")

        # 6. 类别数量对比图（新增）
        try:
            path = self.plot_class_count_comparison(split_stats, class_names)
            generated_files['class_count_comparison'] = path
        except Exception as e:
            self.logger.error(f"生成数量对比图失败: {e}")

        self.logger.info(f"图表生成完成，共 {len(generated_files)} 张")

        return generated_files


# ============================================================
# 模块测试入口
# ============================================================

if __name__ == "__main__":
    """
    模块测试

    直接运行，图表生成到当前目录
    """
    from pathlib import Path

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    print("=== chart_generator.py 模块测试 ===\n")

    # ----------------------------------------------------------
    # 测试配置
    # ----------------------------------------------------------
    OUTPUT_DIR = Path(r"C:\Users\Matri\Desktop\yolo_server\tests\test_figure")  # 当前目录

    # ----------------------------------------------------------
    # 创建模拟数据
    # ----------------------------------------------------------
    from analyzers import SplitStatistics, ClassStatistics

    # 模拟 train 统计（数据多）
    train_stats = SplitStatistics(split_name="train", total_images=100, total_instances=500)
    train_stats.class_stats = {
        0: ClassStatistics(
            class_id=0, class_name="cat",
            instance_count=200, image_count=80,
            bbox_areas=[0.05, 0.08, 0.03, 0.06, 0.04, 0.07, 0.09, 0.02] * 25,
            bbox_aspect_ratios=[1.2, 0.8, 1.0, 1.1, 0.9, 1.3, 0.7, 1.15] * 25
        ),
        1: ClassStatistics(
            class_id=1, class_name="dog",
            instance_count=180, image_count=70,
            bbox_areas=[0.06, 0.10, 0.04, 0.08, 0.07, 0.05, 0.09, 0.03] * 22,
            bbox_aspect_ratios=[1.1, 0.9, 1.2, 1.0, 0.85, 1.05, 0.95, 1.1] * 22
        ),
        2: ClassStatistics(
            class_id=2, class_name="bird",
            instance_count=120, image_count=50,
            bbox_areas=[0.02, 0.03, 0.01, 0.025, 0.015, 0.018, 0.022, 0.028] * 15,
            bbox_aspect_ratios=[0.7, 0.6, 0.8, 0.75, 0.65, 0.72, 0.68, 0.78] * 15
        ),
    }

    # 模拟 val 统计（数据中等）
    val_stats = SplitStatistics(split_name="val", total_images=20, total_instances=100)
    val_stats.class_stats = {
        0: ClassStatistics(
            class_id=0, class_name="cat",
            instance_count=40, image_count=16,
            bbox_areas=[0.05, 0.07, 0.04, 0.06, 0.055, 0.065] * 7,
            bbox_aspect_ratios=[1.1, 0.9, 1.0, 1.15, 0.95, 1.05] * 7
        ),
        1: ClassStatistics(
            class_id=1, class_name="dog",
            instance_count=35, image_count=14,
            bbox_areas=[0.06, 0.09, 0.05, 0.08, 0.07, 0.055] * 6,
            bbox_aspect_ratios=[1.0, 1.1, 0.95, 1.05, 0.9, 1.08] * 6
        ),
        2: ClassStatistics(
            class_id=2, class_name="bird",
            instance_count=25, image_count=10,
            bbox_areas=[0.02, 0.03, 0.015, 0.025, 0.018, 0.022] * 4,
            bbox_aspect_ratios=[0.7, 0.8, 0.65, 0.75, 0.72, 0.68] * 4
        ),
    }

    # 模拟 test 统计（数据少）
    test_stats = SplitStatistics(split_name="test", total_images=10, total_instances=50)
    test_stats.class_stats = {
        0: ClassStatistics(
            class_id=0, class_name="cat",
            instance_count=20, image_count=8,
            bbox_areas=[0.05, 0.06, 0.04, 0.055] * 5,
            bbox_aspect_ratios=[1.1, 0.95, 1.0, 1.05] * 5
        ),
        1: ClassStatistics(
            class_id=1, class_name="dog",
            instance_count=18, image_count=7,
            bbox_areas=[0.07, 0.08, 0.06, 0.075] * 4,
            bbox_aspect_ratios=[1.0, 1.05, 0.95, 1.02] * 4
        ),
        2: ClassStatistics(
            class_id=2, class_name="bird",
            instance_count=12, image_count=5,
            bbox_areas=[0.02, 0.025, 0.018, 0.022] * 3,
            bbox_aspect_ratios=[0.7, 0.75, 0.68, 0.72] * 3
        ),
    }

    split_stats = {"train": train_stats, "val": val_stats, "test": test_stats}
    class_names = ["cat", "dog", "bird"]
    splits_info = {
        "train": {"path": "/data/train", "count": 100},
        "val": {"path": "/data/val", "count": 20},
        "test": {"path": "/data/test", "count": 10}
    }

    # ----------------------------------------------------------
    # 生成图表
    # ----------------------------------------------------------
    generator = ChartGenerator(output_dir=OUTPUT_DIR)
    files = generator.generate_all(split_stats, class_names, splits_info)

    # ----------------------------------------------------------
    # 输出结果
    # ----------------------------------------------------------
    print(f"\n{'=' * 50}")
    print("生成的图表文件:")
    print('=' * 50)
    for name, path in files.items():
        print(f"  ✓ {name}")
        print(f"    {path}")

    print(f"\n总计生成 {len(files)} 张图表")
    print("测试完成！")