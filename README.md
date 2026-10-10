> 2026-10-10：默认主管线已更新为新视觉模型＋Top16姿态解算与可靠帧门控，当前Module D保留。流程、环境及600帧验收见 [更新说明](doc/top16_mainline_update.md)。

# Rubik's Cube Perception System

工业级、抗遮挡的魔方视觉识别系统。

## 架构概述

本项目采用 **AI 感知 + CV 几何推理** 的异构管线架构，四模块按固定顺序串联：

| 模块 | 技术栈 | 职责 |
|------|--------|------|
| Detector (A) | YOLOv8 `keydetection.pt` | 魔方检测 + 中心/角点关键点 |
| Segmenter (B) | YOLOv8-seg `seg_best.pt` | 魔方表面掩码提取（反推手部遮挡） |
| Geometry Solver (C) | Halton-Shoemake + RANSAC + LM | PnP 姿态解算，输出 rvec/tvec/thetas |
| Bitboard Synthesizer (D) | 两阶段自适应聚色 + Hungarian | 54 色提取与三份 uint64 位板合成 |

**当前状态：** 单帧颜色识别正确率约 70%，可作为 v1 benchmark 基线。

## 目录结构

```
rubiks-cube-perception/
├── core/                    # 后端核心算法库
│   ├── types.py             # 统一数据总线 FrameObservation
│   ├── interfaces.py        # 模块抽象基类 ABCs
│   ├── pipeline.py          # PerceptionPipeline 主循环编排
│   ├── modules/
│   │   ├── detector_yolo.py         # A: YOLO 检测
│   │   ├── segmenter_hand.py        # B: YOLO-seg 分割
│   │   ├── geometry_pnp.py          # C: PnP 求解器核心
│   │   ├── geometry_solver.py       # C: PnPGeometrySolver 包装
│   │   └── bitboard_synthesizer.py  # D: 颜色提取与位板合成
│   └── utils/               # 共享几何/图像工具
├── test/                    # 测试与 benchmark 脚本
│   ├── test_e2e_bitboard.py          # 端到端颜色提取测试
│   ├── test_pipeline_benchmark.py    # Pipeline 集成复现测试
│   ├── test_pose_refinement.py       # 姿态精化诊断
│   └── ...
├── data/                    # 辅助数据 (.gitignored)
└── models/                  # 模型权重 (.gitignored)
```

## 数据流

```
image_bgr/gray
    │
    ▼
┌─────────────┐
│  Detector   │ → cube_bbox, centers_2d, corners_2d
└─────────────┘
    │
    ▼
┌─────────────┐
│  Segmenter  │ → cube_mask
└─────────────┘
    │
    ▼
┌─────────────┐
│ GeoSolver   │ → refined cube_mask, rvec, tvec, theta1, theta2
└─────────────┘
    │
    ▼
┌─────────────┐
│ Synthesizer │ → colors_array, cube_state {state_1, state_2, state_3, thetas}
└─────────────┘
```

## 环境准备

```bash
conda create -n cube_visualization python=3.11
conda activate cube_visualization
pip install -r requirements.txt
```

依赖：`numpy`, `opencv-python`, `scipy`, `ultralytics`

## 模型权重

需要预先放置在 `models/` 目录下（被 `.gitignore` 排除）：

| 文件 | 任务 | 类 |
|------|------|-----|
| `models/keypoint_detection/keydetection.pt` | detect | cube, center, vertex |
| `models/segmentation/seg_best.pt` | segment | cube |

权重文件不随仓库分发，由训练管线 `Rubiks_RealDatalabel_Pipeline/` 产出。

## 运行 Benchmark

### 1. 端到端颜色提取（手动串联 A→B→C→D）

```bash
conda activate cube_visualization
python test/test_e2e_bitboard.py
```

处理 `test/label_color.MOV` 的 600 / 1500 / 2400 帧，输出诊断图到 `test/e2e_bitboard_frame*.jpg`。

### 2. Pipeline 集成复现（通过 PerceptionPipeline）

```bash
conda activate cube_visualization
python test/test_pipeline_benchmark.py
```

组装 `YOLODetector` → `YOLCubeSegmenter` → `PnPGeometrySolver` → `BitboardSynthesizer`，
输出诊断图到 `test/pipeline_benchmark_frame*.jpg`。

**验证：** 两套脚本对同一帧输出的 bitboard 值完全一致，证明管线集成无损。

### 3. 姿态精化诊断

```bash
conda activate cube_visualization
python test/test_pose_refinement.py
```

输出 YOLO 检测 → mask → Hough 线段 → 模型边投影的 4 面板诊断图。

## 核心设计取舍

- **Mask 修正：** `core.utils.refine_cube_mask` 在 YOLO-seg 原始 mask 上做维纳降噪 + 局部方差膨胀，角点自适应 ring_radius（当角点全在 mask 内时不膨胀），平衡包全与防手指污染。
- **PnP 精化：** 先用 Halton-Shoemake 采样 200 组候选姿态，RANSAC 筛选 top-12，再对每组做 LM 硬对应精化（Hungarian 1-to-1 匹配替代 NN soft-matching）。
- **颜色自适应：** Stage 1 单 facelet k-means k=2 无 palette 预过滤；Stage 2 跨 facelet k=6 聚类 + 6×9 Hungarian 全局分配，适应色温偏移。
- **24 重对称：** PnP 纯几何解存在 24-fold 歧义，通过可见中心颜色匹配标准布局推断 body-frame → physical-face 映射，**不旋转姿态**，只做颜色重排列。

## 开发规范

- 所有模块必须继承 `core/interfaces.py` 中定义的抽象基类。
- 模块间数据通过 `FrameObservation` 总线传递，使用副作用模式直接修改对象字段。
- 类型注解遵循 PEP 8，关键逻辑附中文 Docstring。
