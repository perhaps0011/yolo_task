# utils/config/merger.py
"""
配置合并器：合并多个配置源，支持优先级管理和配置溯源
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError


# ============================================================================
# 配置来源枚举
# ============================================================================

class ConfigSource(str, Enum):
    """配置来源（按优先级从低到高）"""
    DEFAULT = "DEFAULT"
    YAML = "YAML"
    CLI = "CLI"


# ============================================================================
# 配置元数据
# ============================================================================

@dataclass
class ConfigMetadata:
    """
    配置项溯源信息

    Attributes:
        key: 字段名
        value: 当前值
        source: 配置来源
        timestamp: 记录时间
        overridden_from: 被覆盖的上一个配置（形成链表）
    """
    key: str
    value: Any
    source: ConfigSource
    timestamp: datetime
    overridden_from: Optional[ConfigMetadata] = None

    def chain(self) -> List[ConfigMetadata]:
        """获取完整的覆盖链"""
        result = [self]
        current = self.overridden_from
        while current:
            result.append(current)
            current = current.overridden_from
        return result

    def chain_str(self) -> str:
        """格式化覆盖链：50(CLI) ← 100(YAML) ← 100(DEFAULT)"""
        parts = [f"{m.value}({m.source.value})" for m in self.chain()]
        return " ← ".join(parts)


# ============================================================================
# 配置合并器
# ============================================================================

T = TypeVar("T", bound=BaseModel)


class ConfigMerger:
    """
    配置合并器：按优先级合并多个配置源

    优先级：CLI > YAML > DEFAULT

    功能：
    - 多源配置合并
    - 配置溯源追踪
    - 生成溯源报告
    """

    def __init__(self, track_sources: bool = True):
        """
        Args:
            track_sources: 是否追踪配置来源（生成溯源报告）
        """
        self.track_sources = track_sources
        self._metadata: Dict[str, ConfigMetadata] = {}
        self._overridden_keys: List[str] = []

    def merge(
            self,
            config_class: Type[T],
            *,
            yaml_config: Optional[Mapping[str, Any]] = None,
            cli_config: Optional[Mapping[str, Any]] = None
    ) -> T:
        """
        合并配置并返回 Pydantic 实例

        Args:
            config_class: Pydantic 配置类
            yaml_config: YAML 配置字典
            cli_config: CLI 配置字典

        Returns:
            验证后的配置实例

        Raises:
            ValidationError: 配置验证失败
        """
        # 重置状态
        self._metadata.clear()
        self._overridden_keys.clear()

        # 转换为字典
        yaml_config = dict(yaml_config or {})
        cli_config = dict(cli_config or {})

        # 提取默认值
        default_config = self._extract_defaults(config_class)

        # 合并配置（按优先级从低到高）
        merged = {}
        self._apply_source(merged, default_config, ConfigSource.DEFAULT)
        self._apply_source(merged, yaml_config, ConfigSource.YAML)
        self._apply_source(merged, cli_config, ConfigSource.CLI)

        # Pydantic 验证
        try:
            return config_class(**merged)
        except ValidationError as e:
            # 增强错误信息（添加配置来源）
            if self.track_sources:
                self._enhance_validation_error(e)
            raise

    def get_metadata(self, key: str) -> Optional[ConfigMetadata]:
        """获取字段的溯源信息"""
        return self._metadata.get(key)

    def get_source_report(self) -> str:
        """
        生成配置来源报告

        按配置来源分组显示最终生效的配置
        """
        if not self.track_sources:
            return "配置溯源未启用"

        lines = []
        lines.append("=" * 70)
        lines.append("配置来源报告".center(70))
        lines.append("=" * 70)

        # 按来源分组
        by_source = {
            ConfigSource.CLI: [],
            ConfigSource.YAML: [],
            ConfigSource.DEFAULT: []
        }

        for key, meta in self._metadata.items():
            by_source[meta.source].append(key)

        # 输出每个来源的配置
        for source in [ConfigSource.CLI, ConfigSource.YAML, ConfigSource.DEFAULT]:
            keys = sorted(by_source[source])
            lines.append(f"\n{source.value} ({len(keys)} 项)")
            lines.append("-" * 70)

            if not keys:
                lines.append("  (无)")
            else:
                for key in keys:
                    value = self._metadata[key].value
                    lines.append(f"  {key} = {value}")

        return "\n".join(lines)

    def get_conflict_report(self) -> str:
        """
        生成配置覆盖报告

        显示哪些配置被更高优先级覆盖
        """
        if not self.track_sources:
            return "配置溯源未启用"

        # 去重
        overridden = []
        seen = set()
        for key in self._overridden_keys:
            if key not in seen:
                overridden.append(key)
                seen.add(key)

        lines = []
        lines.append("=" * 70)
        lines.append("配置覆盖报告".center(70))
        lines.append("=" * 70)
        lines.append(f"\n共 {len(overridden)} 项配置被覆盖\n")

        if not overridden:
            lines.append("  (无)")
            return "\n".join(lines)

        # 显示覆盖链
        for key in sorted(overridden):
            meta = self._metadata.get(key)
            if not meta:
                continue

            chain = meta.chain()
            if len(chain) <= 1:
                continue

            # 显示最近一次覆盖
            newest = chain[0]
            previous = chain[1]
            lines.append(
                f"  {key}: {previous.value} ({previous.source.value}) "
                f"→ {newest.value} ({newest.source.value})"
            )

        return "\n".join(lines)

    # ========================================================================
    # 内部方法
    # ========================================================================

    def _apply_source(
            self,
            merged: Dict[str, Any],
            config: Mapping[str, Any],
            source: ConfigSource
    ) -> None:
        """应用配置源到合并结果"""
        for key, value in config.items():
            # None 表示未提供，不覆盖
            if value is None:
                continue

            # 记录覆盖
            if key in merged and self.track_sources:
                self._overridden_keys.append(key)

            # 更新值
            merged[key] = value

            # 记录溯源
            if self.track_sources:
                prev_meta = self._metadata.get(key)
                self._metadata[key] = ConfigMetadata(
                    key=key,
                    value=value,
                    source=source,
                    timestamp=datetime.now(),
                    overridden_from=prev_meta
                )

    @staticmethod
    def _extract_defaults(config_class: Type[BaseModel]) -> Dict[str, Any]:
        """从 Pydantic 模型提取默认值"""
        defaults = {}
        for name, field in config_class.model_fields.items():
            if field.default is not None:
                defaults[name] = field.default
        return defaults

    def _enhance_validation_error(self, error: ValidationError) -> None:
        """增强验证错误信息（添加配置来源）"""
        for err in error.errors():
            loc = err.get("loc", ())
            if not loc:
                continue

            key = loc[0]
            if not isinstance(key, str):
                continue

            meta = self._metadata.get(key)
            if not meta:
                continue

            # 在错误信息中添加来源链
            msg = err.get("msg", "")
            err["msg"] = f"{msg} [来源: {meta.chain_str()}]"


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    from utils.config.train_model import YOLOTrainConfig

    print("=" * 80)
    print("ConfigMerger 演示")
    print("=" * 80)

    # 1. 准备配置
    yaml_config = {
        "model": "yolo11n.pt",
        "data": "data.yaml",
        "epochs": 100,
        "batch": 16,
        "lr0": 0.01,
        "device": "cpu"
    }

    cli_config = {
        "epochs": 200,
        "batch": 32,
        "lr0": 0.001
    }

    # 2. 合并配置
    print("\n1. 合并配置：")
    merger = ConfigMerger(track_sources=True)
    config = merger.merge(
        YOLOTrainConfig,
        yaml_config=yaml_config,
        cli_config=cli_config
    )

    print(f"\n  最终配置：")
    print(f"    epochs: {config.epochs}")
    print(f"    batch: {config.batch}")
    print(f"    lr0: {config.lr0}")
    print(f"    device: {config.device}")

    # 3. 配置来源报告
    print("\n" + "=" * 80)
    print("2. 配置来源报告：")
    print("=" * 80)
    print(merger.get_source_report())

    # 4. 配置覆盖报告
    print("\n" + "=" * 80)
    print("3. 配置覆盖报告：")
    print("=" * 80)
    print(merger.get_conflict_report())

    # 5. 查看单个字段溯源
    print("\n" + "=" * 80)
    print("4. 单个字段溯源：")
    print("=" * 80)

    meta = merger.get_metadata("epochs")
    if meta:
        print(f"\n  epochs 的覆盖链:")
        print(f"    {meta.chain_str()}")

    meta = merger.get_metadata("device")
    if meta:
        print(f"\n  device 的覆盖链:")
        print(f"    {meta.chain_str()}")

    # 6. 验证错误演示
    print("\n" + "=" * 80)
    print("5. 验证错误演示（batch=0）：")
    print("=" * 80)

    try:
        bad_config = dict(yaml_config)
        bad_config["batch"] = 0
        merger.merge(
            YOLOTrainConfig,
            yaml_config=bad_config,
            cli_config=cli_config
        )
    except ValidationError as e:
        print(f"\n  ✓ 捕获验证错误：")
        for err in e.errors():
            print(f"    字段: {err['loc']}")
            print(f"    错误: {err['msg']}")

    print("\n" + "=" * 80)
    print("✅ 演示完成！")
    print("=" * 80)