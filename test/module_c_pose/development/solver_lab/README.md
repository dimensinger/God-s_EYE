# Color-Aware Pose Solver

先采色破对称性 → 有色中心 PnP → 三轴轮询 LM 的位姿解算方案。

## 核心思路

当前 `solve_pose_v1` 用**白模**（无色3D模型）做 SO(3) 全局搜索，受困于魔方90°对称性导致的假解。本方案改为：

1. YOLO 检测中心点 → 5×5 patch 采色 → Mahalanobis 椭球判定面身份
2. 至少2个有色中心即破对称性 → PnP 直接出初始位姿（无需200个rvec粗搜）
3. 三轴轮询：分别假设 x/y/z 轴旋转，各优化 2 个 θ，选 cost 最小者
4. 非活动轴 θ 严格为 0

## 运行测试

```bash
conda activate cube_visualization
cd /path/to/rubiks-cube-perception
python test/positionSolve/test_color_aware_solver.py
```

输出：`test/positionSolve/output/color_aware_f0000.jpg` 和 `color_aware_f0013.jpg`

## 诊断图内容

每张综合诊断图包含：

| 区域 | 内容 |
|------|------|
| 左半 | 原始图 + YOLO 关键点（centers绿圈/corners蓝圈）+ 中心点色标 + 3D wireframe 投影 + bbox |
| 右上半 | Segmentation mask 半透明叠加 |
| 下半 | 54面片采色展开图（WCA标准布局），每面片标注 ID (0-53) |
| HUD | frame序号、选中的轴、θ值、三轴cost对比 |

## 文件

| 文件 | 说明 |
|------|------|
| `core/modules/geometry_pnp_color.py` | solver 主模块（4个函数 + 主入口） |
| `core/modules/geometry_solver.py` | `process()` 中 >=2 中心点时路由到新 solver |
| `test/positionSolve/test_color_aware_solver.py` | 诊断测试脚本 |

## 关键设计决策

- **2 中心点**：bbox 中心作为 cube center (0,0,0) 近似投影，扩为 3 点做 P3P，剩余自由度由 Hough 边 loss + 角点约束消除
- **3+ 中心点**：P3P + 法线可见性仲裁（与旧代码 `vision/geometry.py:coarse_pose_p3p` 一致）
- **每轴 θ 初值**：3 组 warm start（(0,0), (15,0), (0,15)），选 cost 最小
- **中心残差**：改为 1-to-1 向量差（已知面 ID，不做 Hungarian/chamfer），权重 2.0
