#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :generator.py
# @Time      :2025/12/22 20:22:45
# @Author    :雨霓同学
# @Project   :yolo_server
# @Function  :
# utils/config/generator.py
"""
配置文件生成器：自动生成 YAML 配置文件模板
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Type

from pydantic import BaseModel

logger = logging.getLogger(__name__)


# ============================================================================
# 配置文件生成器
# ============================================================================

class ConfigGenerator:
    """
    通用配置文件生成器

    功能：
    - 从 Pydantic 模型自动生成 YAML 配置文件
    - 按字段分组组织内容
    - 生成详细的注释和使用说明
    - 不覆盖已有文件（可选）
    """

    def __init__(self, indent: int = 2):
        """
        Args:
            indent: YAML 缩进空格数
        """
        self.indent = indent

    def generate(
            self,
            config_class: Type[BaseModel],
            output_path: str | Path,
            *,
            overwrite: bool = False,
            title: str | None = None
    ) -> bool:
        """
        生成配置文件

        Args:
            config_class: Pydantic 配置类
            output_path: 输出文件路径
            overwrite: 是否覆盖已有文件
            title: 配置文件标题（默认使用类名）

        Returns:
            是否生成了文件（True=已生成, False=已存在未生成）
        """
        output_path = Path(output_path)

        # 检查文件是否存在
        if output_path.exists() and not overwrite:
            logger.info(f"配置文件已存在，跳过生成: {output_path}")
            return False

        # 确保目录存在
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 生成 YAML 内容
        content = self._generate_yaml(config_class, title)

        # 写入文件
        output_path.write_text(content, encoding="utf-8")
        logger.info(f"配置文件已生成: {output_path}")

        return True

    def _generate_yaml(
            self,
            config_class: Type[BaseModel],
            title: str | None = None
    ) -> str:
        """生成 YAML 内容"""
        lines = []

        # 文件头部
        lines.append("#" + "=" * 78)
        lines.append(f"# {title or config_class.__name__}")
        lines.append(f"# 自动生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("#" + "=" * 78)
        lines.append("")

        # 创建默认实例
        config = config_class()

        # 获取字段分组
        groups = config.get_field_groups()

        # 按分组生成配置
        for group_name, field_names in groups.items():
            # 分组标题
            lines.append("")
            lines.append("#" + "-" * 78)
            lines.append(f"# {group_name}")
            lines.append("#" + "-" * 78)
            lines.append("")

            # 生成每个字段
            for field_name in field_names:
                field_lines = self._generate_field(config, field_name)
                lines.extend(field_lines)
                lines.append("")

        # 文件尾部
        lines.append("")
        lines.append("#" + "=" * 78)
        lines.append("# 常见问题")
        lines.append("#" + "=" * 78)
        lines.append("#")
        lines.append("# Q: 如何修改配置？")
        lines.append("# A: 直接编辑对应参数的值，保存后重新运行即可")
        lines.append("#")
        lines.append("# Q: 命令行参数会覆盖配置文件吗？")
        lines.append("# A: 是的，命令行参数优先级最高：CLI > YAML > 默认值")
        lines.append("#")
        lines.append("# Q: 如何恢复默认配置？")
        lines.append("# A: 删除此文件，程序会自动重新生成")
        lines.append("#")
        lines.append("#" + "=" * 78)

        return "\n".join(lines)

    def _generate_field(
            self,
            config: BaseModel,
            field_name: str
    ) -> List[str]:
        """生成单个字段的 YAML 内容（含注释）"""
        lines = []

        # 获取字段元数据
        metadata = config.get_field_metadata(field_name)

        # 主注释
        yaml_comment = metadata.get("yaml_comment", metadata.get("description", ""))
        if yaml_comment:
            lines.append(f"# {yaml_comment}")

        # 示例值
        examples = metadata.get("examples", [])
        if examples:
            examples_str = ", ".join(str(e) for e in examples[:5])  # 最多显示5个
            lines.append(f"# 示例: {examples_str}")

        # 使用提示
        tips = metadata.get("tips", [])
        if tips:
            lines.append("# 提示:")
            for tip in tips:
                lines.append(f"#   - {tip}")

        # 字段值
        value = getattr(config, field_name)
        yaml_value = self._format_value(value)
        lines.append(f"{field_name}: {yaml_value}")

        return lines

    def _format_value(self, value: Any) -> str:
        """格式化值为 YAML 字符串"""
        if value is None:
            return "null"

        if isinstance(value, bool):
            return "true" if value else "false"

        if isinstance(value, str):
            # 字符串需要引号（如果包含特殊字符）
            if any(c in value for c in [":", "#", "[", "]", "{", "}"]):
                return f'"{value}"'
            return value

        if isinstance(value, (list, tuple)):
            if not value:
                return "[]"
            # 简单列表用行内格式
            items = ", ".join(str(v) for v in value)
            return f"[{items}]"

        if isinstance(value, dict):
            if not value:
                return "{}"
            return "{}"  # 复杂字典需要多行，这里简化

        # 数字等其他类型
        return str(value)


# ============================================================================
# 便捷函数
# ============================================================================

def generate_train_yaml(
        output_path: str | Path = "configs/train.yaml",
        overwrite: bool = False
) -> bool:
    """
    生成训练配置文件

    Args:
        output_path: 输出路径
        overwrite: 是否覆盖已有文件

    Returns:
        是否生成了文件
    """
    from utils.config.train_model import YOLOTrainConfig

    generator = ConfigGenerator()
    return generator.generate(
        YOLOTrainConfig,
        output_path,
        overwrite=overwrite,
        title="YOLO 训练配置"
    )


def generate_all_configs(
        config_dir: str | Path = "configs",
        overwrite: bool = False
) -> Dict[str, bool]:
    """
    生成所有配置文件

    Args:
        config_dir: 配置文件目录
        overwrite: 是否覆盖已有文件

    Returns:
        {配置名: 是否生成}
    """
    from utils.config.train_model import YOLOTrainConfig

    config_dir = Path(config_dir)
    generator = ConfigGenerator()

    results = {}

    # 训练配置
    results["train"] = generator.generate(
        YOLOTrainConfig,
        config_dir / "train.yaml",
        overwrite=overwrite,
        title="YOLO 训练配置"
    )

    # TODO: 添加其他配置
    # results["val"] = generator.generate(ValConfig, ...)
    # results["infer"] = generator.generate(InferConfig, ...)

    return results


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    from pathlib import Path

    print("=" * 80)
    print("ConfigGenerator 演示")
    print("=" * 80)

    # 使用临时目录
    temp_dir = Path(r"C:\Users\Matri\Desktop\yolo_server") / "configs"
    temp_dir.mkdir(exist_ok=True)

    # 1. 生成训练配置
    print("\n1. 生成训练配置文件：")
    output_path = temp_dir / "train.yaml"

    success = generate_train_yaml(output_path, overwrite=True)

    if success:
        print(f"  ✓ 已生成: {output_path}")
        print(f"  文件大小: {output_path.stat().st_size} 字节")

        # 显示前20行
        print("\n  文件预览（前30行）：")
        lines = output_path.read_text(encoding="utf-8").split("\n")
        for i, line in enumerate(lines[:30], 1):
            print(f"  {i:2d} | {line}")

        if len(lines) > 30:
            print(f"  ... 还有 {len(lines) - 30} 行")
    else:
        print(f"  - 文件已存在: {output_path}")

    # 2. 测试不覆盖
    print("\n" + "=" * 80)
    print("2. 测试不覆盖已有文件：")
    print("=" * 80)

    success = generate_train_yaml(output_path, overwrite=False)

    if success:
        print("  ✓ 已生成（不应该看到这条）")
    else:
        print("  ✓ 文件已存在，跳过生成")

    # 3. 测试覆盖
    print("\n" + "=" * 80)
    print("3. 测试覆盖已有文件：")
    print("=" * 80)

    success = generate_train_yaml(output_path, overwrite=True)

    if success:
        print("  ✓ 已覆盖并重新生成")
    else:
        print("  - 未生成（不应该看到这条）")

    # 4. 生成所有配置
    print("\n" + "=" * 80)
    print("4. 生成所有配置文件：")
    print("=" * 80)

    results = generate_all_configs(temp_dir, overwrite=True)

    print(f"\n  生成结果：")
    for name, generated in results.items():
        status = "✓ 已生成" if generated else "- 已存在"
        print(f"    {name}.yaml: {status}")

    # 5. 显示生成的文件
    print("\n" + "=" * 80)
    print("5. 生成的文件列表：")
    print("=" * 80)

    yaml_files = list(temp_dir.glob("*.yaml"))
    print(f"\n  目录: {temp_dir}")
    print(f"  文件数: {len(yaml_files)}")
    for yaml_file in yaml_files:
        size = yaml_file.stat().st_size
        print(f"    - {yaml_file.name} ({size} 字节)")


    print("\n" + "=" * 80)
    print("✅ 演示完成！")
    print("=" * 80)