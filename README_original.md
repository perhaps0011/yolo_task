# YOLO Safety Detection Lab

Python 程序设计实验课 —— 三个模块任选其一。

## 环境准备

```bash
pip install -r requirements.txt
```

## 三个可选模块

| 模块 | 入口 | 做什么 |
|------|------|--------|
| **data_validation** | `python scripts/yolo_validate.py --data data/safety_helmet` | 验证数据集质量，生成 JSON 报告和统计图表 |
| **frame_source** | 阅读 `utils/frame_source/` 代码 | 工厂模式 + ABC 抽象基类，统一摄像头/视频/图片输入 |
| **visualization** | 阅读 `utils/visualization/` 代码 | cv2 + Pillow 混合渲染，圆角框 + 中文标签 |

## 自学文档（docs/ 目录）

| 文档 | 对应模块 |
|------|----------|
| `YOLO Safety Detection 架构设计文档.md` | 全局架构，建议先读 |
| `05_ODPlatform数据验证模块_需求规格说明书_V1.0.md` | data_validation |
| `输入源捕获规格说明书.md` | frame_source |
| `teaching/VISUALIZER_DESIGN.md` + `VISUALIZER_USAGE.md` | visualization |
| `teaching/` | 各模块教学讲义（.md + .pdf），共 30+ 份 |

## 实验步骤

1. 读全局架构文档，了解项目全貌
2. 选一个模块，读对应的需求/设计文档
3. 跑通入口脚本，观察输出
4. 修改参数，对比结果
5. 读核心代码，配合 AI 辅助理解
6. 按 `docs/实验报告模板.md` 写报告

## FAQ

### ImportError: No module named 'utils'
确保在项目根目录（yolo_lab/）下执行命令，不是 scripts/ 子目录。

### cv2 装不上
```bash
pip install opencv-python-headless
```

### 中文字体显示方块
确保 `fonts/LXGWWenKaiMono-Bold.ttf` 存在。

### data_validation 提示缺少 data.yaml
数据集 `data/safety_helmet/` 目录下需要有 `data.yaml` 配置文件。如果没有，先用 `scripts/yolo_trans.py` 生成。
