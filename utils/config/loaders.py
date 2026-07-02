# utils/config/loaders.py
"""
配置加载器：从不同来源加载配置（不负责验证和合并）
- YAMLLoader: 加载 YAML 配置文件
- CLILoader: 加载命令行参数
"""

from __future__ import annotations

import logging
import tempfile
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import yaml

logger = logging.getLogger(__name__)


# ============================================================================
# 工具函数
# ============================================================================

def _drop_none(d: Mapping[str, Any]) -> Dict[str, Any]:
    """过滤 None 值，保留 False/0/'' 等显式值"""
    return {k: v for k, v in d.items() if v is not None}


# ============================================================================
# YAML 加载器
# ============================================================================

class YAMLLoader:
    """
    YAML 配置文件加载器

    功能：
    - 加载单个 YAML 文件
    - 支持相对路径和绝对路径
    - 文件不存在时返回空字典
    - 自动过滤 None 值
    #
    # 示例：
    #     >>> loader = YAMLLoader(config_dir="configs")
    #     >>> config = loader.load("train.yaml")
    """

    def __init__(self, config_dir: Optional[Union[str, Path]] = None):
        """
        Args:
            config_dir: 配置文件目录，用于解析相对路径
        """
        self.config_dir = Path(config_dir) if config_dir else None

    def load(self, filename: Union[str, Path]) -> Dict[str, Any]:
        """
        加载 YAML 配置文件

        Args:
            filename: 文件名或路径（相对/绝对）

        Returns:
            配置字典（文件不存在时返回空字典）

        Raises:
            ValueError: YAML 格式错误或顶层不是字典
        """
        # 解析文件路径
        filepath = self._resolve_path(filename)

        # 文件不存在时返回空字典
        if not filepath.exists():
            logger.debug(f"YAML 文件不存在，跳过: {filepath}")
            return {}

        # 读取文件（先尝试 UTF-8，失败则用系统默认编码）
        try:
            content = filepath.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            logger.warning(f"UTF-8 解码失败，尝试系统默认编码: {filepath}")
            content = filepath.read_text()

        if not content.strip():
            logger.debug(f"YAML 文件为空: {filepath}")
            return {}

        # 解析 YAML
        try:
            data = yaml.safe_load(content)
        except yaml.YAMLError as e:
            raise ValueError(f"YAML 格式错误: {filepath}\n{e}")

        # 处理空文件和非字典
        if data is None:
            return {}

        if not isinstance(data, dict):
            raise ValueError(
                f"YAML 顶层必须是字典，当前是 {type(data).__name__}: {filepath}"
            )

        # 过滤 None 值（YAML 中的 null）
        return _drop_none(data)

    def _resolve_path(self, filename: Union[str, Path]) -> Path:
        """解析文件路径（相对路径基于 config_dir）"""
        path = Path(filename)

        # 绝对路径直接返回
        if path.is_absolute():
            return path

        # 相对路径：基于 config_dir
        if self.config_dir:
            return (self.config_dir / path).resolve()

        # 没有 config_dir 时，基于当前目录
        return path.resolve()


# ============================================================================
# CLI 加载器
# ============================================================================

class CLILoader:
    """
    命令行参数加载器

    功能：
    - 从 argparse.Namespace 或字典加载参数
    - 自动过滤 None 值
    - 排除控制字段（help, config 等）
    - 支持参数名映射

    示例：
        # >>> loader = CLILoader()
        # >>> config = loader.load(args)
        #
        # >>> loader = CLILoader(
        # ...     exclude=['debug'],
        # ...     mapping={'learning_rate': 'lr0'}
        # ... )
        # >>> config = loader.load(args)
    """

    # 默认排除的控制字段
    DEFAULT_EXCLUDE = {
        "help",
        "config",
        "cfg",
        "yaml_path",
        "debug",
        "version"
    }

    def __init__(
            self,
            exclude: Optional[list[str]] = None,
            mapping: Optional[Dict[str, str]] = None
    ):
        """
        Args:
            exclude: 额外排除的字段列表
            mapping: 参数名映射 {原名: 新名}
        """
        self.exclude = self.DEFAULT_EXCLUDE | set(exclude or [])
        self.mapping = mapping or {}

    def load(
            self,
            args: Optional[Union[Namespace, Dict[str, Any]]] = None,
            filter_none: bool = True
    ) -> Dict[str, Any]:
        """
        加载命令行参数

        Args:
            args: argparse.Namespace 或字典
            filter_none: 是否过滤 None 值

        Returns:
            配置字典
        """
        if args is None:
            return {}

        # 转换为字典
        if isinstance(args, Namespace):
            raw = vars(args)
        elif isinstance(args, dict):
            raw = args
        else:
            raise TypeError(
                f"args 必须是 Namespace 或 dict，当前是 {type(args).__name__}"
            )

        # 处理每个参数
        result = {}
        for key, value in raw.items():
            # 跳过排除字段和私有字段
            if key in self.exclude or key.startswith("_"):
                continue

            # 跳过 None 值
            if filter_none and value is None:
                continue

            # 应用参数名映射
            mapped_key = self.mapping.get(key, key)
            result[mapped_key] = value

        return result


# ============================================================================
# 便捷函数
# ============================================================================

def load_all_sources(
        yaml_path: Optional[Union[str, Path]] = None,
        yaml_dir: Optional[Union[str, Path]] = None,
        cli_args: Optional[Union[Namespace, Dict[str, Any]]] = None,
        cli_exclude: Optional[list[str]] = None,
        cli_mapping: Optional[Dict[str, str]] = None
) -> Dict[str, Dict[str, Any]]:
    """
    一次性加载所有配置源

    Args:
        yaml_path: YAML 文件路径
        yaml_dir: YAML 文件目录
        cli_args: 命令行参数
        cli_exclude: CLI 额外排除字段
        cli_mapping: CLI 参数名映射

    Returns:
        {"yaml": {...}, "cli": {...}}

    示例：
        # >>> sources = load_all_sources(
        # ...     yaml_path="train.yaml",
        # ...     yaml_dir="configs",
        # ...     cli_args=args
        # ... )
        # >>> yaml_config = sources["yaml"]
        # >>> cli_config = sources["cli"]
    """
    # 加载 YAML
    yaml_config = {}
    if yaml_path:
        loader = YAMLLoader(config_dir=yaml_dir)
        yaml_config = loader.load(yaml_path)

    # 加载 CLI
    cli_loader = CLILoader(exclude=cli_exclude, mapping=cli_mapping)
    cli_config = cli_loader.load(cli_args)

    return {
        "yaml": yaml_config,
        "cli": cli_config
    }


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("Loaders 演示")
    print("=" * 80)

    # 1. YAMLLoader 演示
    print("\n1. YAMLLoader 演示：")
    print("\n  创建测试 YAML 文件...")

    # 使用跨平台临时目录
    temp_dir = Path(tempfile.gettempdir())
    test_yaml = temp_dir / "test_config.yaml"
    test_yaml.write_text("""
# 测试配置
model: yolo11n.pt
data: data.yaml
epochs: 100
batch: 16
lr0: 0.01
    """, encoding="utf-8")

    loader = YAMLLoader()
    config = loader.load(test_yaml)
    print(f"  ✓ 加载成功，包含 {len(config)} 个参数")
    print(f"  配置: {config}")

    # 2. 测试文件不存在
    print("\n  测试文件不存在:")
    config = loader.load(temp_dir / "not_exist.yaml")
    print(f"  ✓ 返回空字典: {config}")

    # 3. CLILoader 演示
    print("\n" + "=" * 80)
    print("2. CLILoader 演示")
    print("=" * 80)

    # 模拟命令行参数
    args = Namespace(
        model="yolo11n.pt",
        epochs=200,
        batch=32,
        config="train.yaml",  # 会被排除
        help=False,  # 会被排除
        lr0=None  # 会被过滤
    )

    loader = CLILoader()
    config = loader.load(args)
    print(f"\n  ✓ 加载成功，包含 {len(config)} 个参数")
    print(f"  配置: {config}")
    print(f"  已排除: config, help")
    print(f"  已过滤: lr0=None")

    # 4. 参数名映射
    print("\n" + "=" * 80)
    print("3. 参数名映射")
    print("=" * 80)

    args = Namespace(
        learning_rate=0.001,
        weight_decay=0.0005
    )

    loader = CLILoader(mapping={
        "learning_rate": "lr0",
        "weight_decay": "weight_decay"
    })
    config = loader.load(args)
    print(f"\n  原始参数: learning_rate, weight_decay")
    print(f"  ✓ 映射后: {config}")

    # 5. load_all_sources 演示
    print("\n" + "=" * 80)
    print("4. load_all_sources 综合演示")
    print("=" * 80)

    args = Namespace(
        epochs=200,
        batch=32,
        config="train.yaml"
    )

    sources = load_all_sources(
        yaml_path=test_yaml,
        cli_args=args
    )
    print(f"\n  ✓ 加载成功")
    print(f"  YAML 配置: {len(sources['yaml'])} 个参数")
    print(f"    {sources['yaml']}")
    print(f"  CLI 配置: {len(sources['cli'])} 个参数")
    print(f"    {sources['cli']}")

    # 清理测试文件
    test_yaml.unlink()

    print("\n" + "=" * 80)
    print("✅ 演示完成！")
    print("=" * 80)