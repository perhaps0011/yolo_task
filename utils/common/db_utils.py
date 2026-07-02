# utils/common/db_utils.py
"""
实验数据库工具：使用 SQLite 持久化记录训练实验

设计原则：
- 零配置（Python 内置 sqlite3，无需安装）
- 单一职责（只负责存取，不负责训练逻辑）
- 可选集成（TrainService 不依赖它也能正常运行）

表结构设计：
- experiments 表：每次训练一条记录
- 字段涵盖：配置参数 + 训练结果 + 元信息
"""

from __future__ import annotations

import sqlite3
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ============================================================================
# 数据库管理器
# ============================================================================

class ExperimentDB:
    """
    实验数据库：记录每次训练的配置和结果

    使用场景：
    - 对比不同超参数组合的效果
    - 查询历史最佳实验
    - 统计训练耗时分布

    示例:
        db = ExperimentDB("experiments.db")
        db.save_experiment(config, result)
        best = db.get_best_experiment()
        history = db.get_all_experiments()
    """

    # 建表 SQL（首次运行时自动执行）
    _CREATE_TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS experiments (
        -- 主键：时间戳 + 模型名，全局唯一
        id              TEXT PRIMARY KEY,

        -- 实验元信息
        created_at      TEXT NOT NULL,
        success         INTEGER NOT NULL DEFAULT 0,
        train_time_sec  REAL,
        output_dir      TEXT,
        best_weight     TEXT,
        error_msg       TEXT,

        -- 核心配置参数（最常用于对比）
        model           TEXT,
        data            TEXT,
        epochs          INTEGER,
        batch           TEXT,
        imgsz           INTEGER,
        device          TEXT,
        optimizer       TEXT,
        lr0             REAL,
        lrf             REAL,
        momentum        REAL,
        weight_decay    REAL,
        cos_lr          INTEGER,
        warmup_epochs   REAL,
        patience        INTEGER,
        task            TEXT,
        resume          INTEGER,
        amp             INTEGER,
        fraction        REAL,
        seed            INTEGER,

        -- 训练结果指标（从 TrainResult.metrics 提取）
        fitness         REAL,
        precision       REAL,
        recall          REAL,
        map50           REAL,
        map50_95        REAL,

        -- 推理速度（ms/image）
        speed_preprocess    REAL,
        speed_inference     REAL,
        speed_postprocess   REAL
    )
    """

    def __init__(self, db_path: str | Path):
        """
        Args:
            db_path: SQLite 数据库文件路径，不存在则自动创建
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # ========================================================================
    # 公开接口
    # ========================================================================

    def save_experiment(
            self,
            config,
            result,
            experiment_id: Optional[str] = None
    ) -> str:
        """
        保存一次训练实验记录

        Args:
            config: YOLOTrainConfig 实例（训练配置）
            result: TrainResult 实例（训练结果）
            experiment_id: 自定义实验 ID（默认自动生成）

        Returns:
            实验 ID（字符串）
        """
        # 生成实验 ID
        if experiment_id is None:
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            model_stem = Path(config.model).stem if config.model else "unknown"
            experiment_id = f"{ts}_{model_stem}"

        # 从 metrics 里提取指标（TrainResult.metrics 是个 dict）
        metrics = result.metrics or {}

        # 提取速度信息（metrics 里可能有，也可能没有）
        speed = metrics.get("speed_ms_per_image", {})

        # 构建记录字典
        record = {
            "id": experiment_id,
            "created_at": datetime.now().isoformat(),
            "success": int(result.success),
            "train_time_sec": result.train_time,
            "output_dir": str(result.output_dir) if result.output_dir else None,
            "best_weight": str(result.best_weight) if result.best_weight else None,
            "error_msg": result.error,

            # 配置参数
            "model": config.model,
            "data": config.data,
            "epochs": config.epochs,
            "batch": str(config.batch),
            "imgsz": config.imgsz,
            "device": str(config.device) if config.device is not None else None,
            "optimizer": config.optimizer,
            "lr0": config.lr0,
            "lrf": config.lrf,
            "momentum": config.momentum,
            "weight_decay": config.weight_decay,
            "cos_lr": int(config.cos_lr),
            "warmup_epochs": config.warmup_epochs,
            "patience": config.patience,
            "task": config.task,
            "resume": int(config.resume),
            "amp": int(config.amp),
            "fraction": config.fraction,
            "seed": config.seed,

            # 结果指标（从 overall_metrics 提取）
            "fitness": self._safe_get(metrics, "overall_metrics", "fitness"),
            "precision": self._safe_get(metrics, "overall_metrics", "metrics/precision(B)"),
            "recall": self._safe_get(metrics, "overall_metrics", "metrics/recall(B)"),
            "map50": self._safe_get(metrics, "overall_metrics", "metrics/mAP50(B)"),
            "map50_95": self._safe_get(metrics, "overall_metrics", "metrics/mAP50-95(B)"),

            # 推理速度
            "speed_preprocess": speed.get("preprocess"),
            "speed_inference": speed.get("inference"),
            "speed_postprocess": speed.get("postprocess"),
        }

        try:
            with sqlite3.connect(self.db_path) as conn:
                columns = ", ".join(record.keys())
                placeholders = ", ".join(["?"] * len(record))
                sql = f"INSERT OR REPLACE INTO experiments ({columns}) VALUES ({placeholders})"
                conn.execute(sql, list(record.values()))
                conn.commit()

            logger.info(f"实验已保存到数据库: {experiment_id}")
            return experiment_id

        except sqlite3.Error as e:
            logger.error(f"保存实验记录失败: {e}")
            return experiment_id

    def get_experiment(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """
        查询单条实验记录

        Args:
            experiment_id: 实验 ID

        Returns:
            实验记录字典，不存在则返回 None
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(
                    "SELECT * FROM experiments WHERE id = ?",
                    (experiment_id,)
                )
                row = cursor.fetchone()
                return dict(row) if row else None
        except sqlite3.Error as e:
            logger.error(f"查询实验失败: {e}")
            return None

    def get_all_experiments(
            self,
            success_only: bool = False,
            limit: Optional[int] = None,
            order_by: str = "created_at DESC"
    ) -> List[Dict[str, Any]]:
        """
        查询所有实验记录

        Args:
            success_only: 是否只返回成功的实验
            limit: 最多返回多少条
            order_by: 排序字段，如 "map50_95 DESC", "created_at DESC"

        Returns:
            实验记录列表（最新的在前）
        """
        where = "WHERE success = 1" if success_only else ""
        limit_sql = f"LIMIT {limit}" if limit else ""

        sql = f"SELECT * FROM experiments {where} ORDER BY {order_by} {limit_sql}"

        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(sql)
                return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            logger.error(f"查询实验列表失败: {e}")
            return []

    def get_best_experiment(self, metric: str = "map50_95") -> Optional[Dict[str, Any]]:
        """
        查询指定指标最优的实验

        Args:
            metric: 指标字段名，如 "map50_95", "map50", "fitness"

        Returns:
            最优实验记录字典
        """
        # 防止 SQL 注入（字段名白名单）
        allowed_metrics = {"map50_95", "map50", "fitness", "precision", "recall"}
        if metric not in allowed_metrics:
            logger.warning(f"不支持的指标: {metric}，使用默认 map50_95")
            metric = "map50_95"

        sql = f"""
            SELECT * FROM experiments
            WHERE success = 1 AND {metric} IS NOT NULL
            ORDER BY {metric} DESC
            LIMIT 1
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(sql)
                row = cursor.fetchone()
                return dict(row) if row else None
        except sqlite3.Error as e:
            logger.error(f"查询最优实验失败: {e}")
            return None

    def get_experiments_by_model(self, model_name: str) -> List[Dict[str, Any]]:
        """
        查询指定模型的所有实验

        Args:
            model_name: 模型名称，如 "yolo11n.pt" 或 "yolo11n"（模糊匹配）

        Returns:
            实验记录列表
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(
                    "SELECT * FROM experiments WHERE model LIKE ? ORDER BY created_at DESC",
                    (f"%{model_name}%",)
                )
                return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            logger.error(f"查询模型实验失败: {e}")
            return []

    def compare_experiments(
            self,
            experiment_ids: List[str],
            fields: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        对比多个实验的关键指标

        Args:
            experiment_ids: 实验 ID 列表
            fields: 要对比的字段列表（默认使用核心指标）

        Returns:
            对比结果列表
        """
        if fields is None:
            fields = [
                "id", "created_at", "model", "epochs", "batch",
                "lr0", "optimizer", "map50_95", "map50",
                "precision", "recall", "fitness", "train_time_sec"
            ]

        placeholders = ", ".join(["?"] * len(experiment_ids))
        sql = f"SELECT * FROM experiments WHERE id IN ({placeholders})"

        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(sql, experiment_ids)
                rows = [dict(row) for row in cursor.fetchall()]
                # 只返回指定字段
                return [{k: r.get(k) for k in fields} for r in rows]
        except sqlite3.Error as e:
            logger.error(f"对比实验失败: {e}")
            return []

    def delete_experiment(self, experiment_id: str) -> bool:
        """删除指定实验记录"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "DELETE FROM experiments WHERE id = ?",
                    (experiment_id,)
                )
                conn.commit()
            logger.info(f"实验已删除: {experiment_id}")
            return True
        except sqlite3.Error as e:
            logger.error(f"删除实验失败: {e}")
            return False

    def get_summary(self) -> Dict[str, Any]:
        """
        获取数据库统计摘要

        Returns:
            统计信息字典
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                total = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
                success = conn.execute(
                    "SELECT COUNT(*) FROM experiments WHERE success = 1"
                ).fetchone()[0]
                best_map = conn.execute(
                    "SELECT MAX(map50_95) FROM experiments WHERE success = 1"
                ).fetchone()[0]
                avg_time = conn.execute(
                    "SELECT AVG(train_time_sec) FROM experiments WHERE success = 1"
                ).fetchone()[0]

                return {
                    "total_experiments": total,
                    "successful": success,
                    "failed": total - success,
                    "best_map50_95": round(best_map, 4) if best_map else None,
                    "avg_train_time_sec": round(avg_time, 1) if avg_time else None,
                    "db_path": str(self.db_path),
                }
        except sqlite3.Error as e:
            logger.error(f"获取统计摘要失败: {e}")
            return {}

    def print_summary(self, logger_instance: Optional[logging.Logger] = None) -> None:
        """
        打印数据库摘要到日志

        Args:
            logger_instance: 日志记录器（None 则使用模块级 logger）
        """
        log = logger_instance or logger
        summary = self.get_summary()

        log.info("实验数据库摘要".center(60))
        log.info("=" * 60)
        log.info(f"  数据库路径  : {summary.get('db_path')}")
        log.info(f"  总实验数    : {summary.get('total_experiments')}")
        log.info(f"  成功        : {summary.get('successful')}")
        log.info(f"  失败        : {summary.get('failed')}")
        log.info(f"  最佳 mAP@50-95 : {summary.get('best_map50_95', 'N/A')}")
        log.info(f"  平均训练耗时: {summary.get('avg_train_time_sec', 'N/A')} 秒")
        log.info("=" * 60)

    # ========================================================================
    # 内部方法
    # ========================================================================

    def _init_db(self) -> None:
        """初始化数据库，创建表（如果不存在）"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(self._CREATE_TABLE_SQL)
                conn.commit()
            logger.debug(f"数据库已初始化: {self.db_path}")
        except sqlite3.Error as e:
            logger.error(f"数据库初始化失败: {e}")
            raise

    @staticmethod
    def _safe_get(d: dict, *keys) -> Optional[float]:
        """安全地从嵌套 dict 中获取浮点值"""
        try:
            val = d
            for k in keys:
                val = val[k]
            return float(val) if val is not None else None
        except (KeyError, TypeError, ValueError):
            return None


# ============================================================================
# 演示代码
# ============================================================================

if __name__ == "__main__":
    import tempfile
    import json
    from dataclasses import dataclass
    from pathlib import Path

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("=" * 80)
    print("ExperimentDB 演示")
    print("=" * 80)

    # ---- 用数据类模拟 TrainResult 和 YOLOTrainConfig ----
    @dataclass
    class MockConfig:
        model: str = "yolo11n.pt"
        data: str = "data.yaml"
        epochs: int = 100
        batch: int = 16
        imgsz: int = 640
        device: str = "0"
        optimizer: str = "AdamW"
        lr0: float = 0.001
        lrf: float = 0.01
        momentum: float = 0.937
        weight_decay: float = 0.0005
        cos_lr: bool = False
        warmup_epochs: float = 3.0
        patience: int = 100
        task: str = "detect"
        resume: bool = False
        amp: bool = True
        fraction: float = 1.0
        seed: int = 0

    @dataclass
    class MockResult:
        success: bool = True
        output_dir: Path = Path("runs/detect/train1")
        best_weight: Path = Path("runs/detect/train1/weights/best.pt")
        last_weight: Path = None
        train_time: float = 3600.5
        error: str = None
        metrics: dict = None

        def __post_init__(self):
            if self.metrics is None:
                self.metrics = {
                    "overall_metrics": {
                        "fitness": 0.4521,
                        "metrics/precision(B)": 0.8910,
                        "metrics/recall(B)": 0.8120,
                        "metrics/mAP50(B)": 0.8560,
                        "metrics/mAP50-95(B)": 0.6230,
                    },
                    "speed_ms_per_image": {
                        "preprocess": 1.20,
                        "inference": 8.50,
                        "postprocess": 2.30,
                    }
                }

    # ---- 使用临时数据库文件 ----
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "experiments.db"
        db = ExperimentDB(db_path)

        # 1. 保存多个实验（模拟不同超参数）
        print("\n1. 保存 3 个实验记录：")
        configs_and_results = [
            (MockConfig(lr0=0.001, optimizer="AdamW", epochs=100),
             MockResult(metrics={"overall_metrics": {"fitness": 0.45, "metrics/precision(B)": 0.89,
                                                     "metrics/recall(B)": 0.81,
                                                     "metrics/mAP50(B)": 0.856, "metrics/mAP50-95(B)": 0.623},
                                 "speed_ms_per_image": {"preprocess": 1.2, "inference": 8.5, "postprocess": 2.3}})),
            (MockConfig(lr0=0.01, optimizer="SGD", epochs=200),
             MockResult(metrics={"overall_metrics": {"fitness": 0.51, "metrics/precision(B)": 0.92,
                                                     "metrics/recall(B)": 0.85,
                                                     "metrics/mAP50(B)": 0.901, "metrics/mAP50-95(B)": 0.712},
                                 "speed_ms_per_image": {"preprocess": 1.1, "inference": 8.2, "postprocess": 2.1}})),
            (MockConfig(lr0=0.005, optimizer="Adam", epochs=150),
             MockResult(success=False, error="CUDA out of memory", metrics={})),
        ]

        ids = []
        for i, (cfg, res) in enumerate(configs_and_results):
            exp_id = db.save_experiment(cfg, res, f"demo_exp_{i+1:03d}")
            ids.append(exp_id)
            print(f"  ✓ 已保存: {exp_id}")

        # 2. 查询最优实验
        print("\n2. 查询 mAP50-95 最优实验：")
        best = db.get_best_experiment(metric="map50_95")
        if best:
            print(f"  最优实验  : {best['id']}")
            print(f"  mAP50-95  : {best['map50_95']}")
            print(f"  optimizer : {best['optimizer']}")
            print(f"  lr0       : {best['lr0']}")

        # 3. 对比实验
        print("\n3. 对比前两个实验的关键指标：")
        comparison = db.compare_experiments(
            [ids[0], ids[1]],
            fields=["id", "optimizer", "lr0", "epochs", "map50_95", "map50", "train_time_sec"]
        )
        for exp in comparison:
            print(f"  {exp}")

        # 4. 查询所有成功实验
        print("\n4. 查询所有成功实验（按 mAP50-95 排序）：")
        successes = db.get_all_experiments(success_only=True, order_by="map50_95 DESC")
        for exp in successes:
            print(f"  {exp['id']} | mAP50-95: {exp['map50_95']} | optimizer: {exp['optimizer']}")

        # 5. 数据库摘要
        print("\n5. 数据库摘要：")
        db.print_summary()

    print("\n✅ 演示完成！")
