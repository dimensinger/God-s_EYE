# Rubik's Cube Perception System

工业级、抗遮挡的魔方视觉识别系统。

## 架构概述

本项目采用 **AI 感知 + CV 几何推理** 的异构管线架构：

| 模块 | 技术栈 | 职责 |
|------|--------|------|
| Detector (A) | YOLO | 魔方几何检测，输出边界框与关键点 |
| Hand Segmenter (B) | MediaPipe | 手部遮罩提取，用于遮挡分析 |
| Geometry Solver (C) | OpenCV PnP | 亚像素角点精修与 6DOF 姿态解算 |
| Bitboard Synthesizer (D) | 颜色采样 + 匈牙利分配 | 54 色提取与三份 uint64 位板合成 |

## 目录结构

```
rubiks-cube-perception/
├── core/               # 后端核心算法库
│   ├── types.py        # 统一数据结构 (FrameObservation)
│   ├── interfaces.py   # 模块抽象基类 (ABCs)
│   ├── pipeline.py     # 主循环编排
│   └── modules/        # 各算法模块实现
├── api/                # API 接口层
├── ui/                 # 前端展示/调试界面
├── scripts/            # 实用脚本
├── data/               # 辅助数据 (被 Git 忽略)
└── models/             # 模型权重 (被 Git 忽略)
```

## 数据流

```
Image BGR/GRAY
    │
    ▼
┌─────────────┐
│  Detector   │ → cube_bbox, centers_2d, corners_2d
└─────────────┘
    │
    ▼
┌─────────────┐
│ HandSegment │ → hand_mask
└─────────────┘
    │
    ▼
┌─────────────┐
│ GeoSolver   │ → refined_corners, rvec, tvec
└─────────────┘
    │
    ▼
┌─────────────┐
│ Synthesizer │ → colors_array, cube_state
└─────────────┘
```

## 快速开始

```bash
pip install -r requirements.txt
```

## 开发规范

- 所有模块必须继承 `core/interfaces.py` 中定义的抽象基类。
- 模块间数据通过 `FrameObservation` 总线传递，使用副作用模式直接修改对象字段。
- 类型注解遵循 PEP 8，关键逻辑需附中文 Docstring。
