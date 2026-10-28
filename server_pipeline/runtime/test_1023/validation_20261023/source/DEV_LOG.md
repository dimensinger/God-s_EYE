# 开发日志

> 日期: 2026-05-13
> 最近提交: `21fd6d3` — Implement Module A/B/C and shared utils with end-to-end test suite

---

## 当前进度总览

| 模块 | 状态 | 说明 |
|------|------|------|
| A. YOLODetector | **已完成** | 三类检测器 (cube/center/vertex)，Ultralytics YOLOv8 |
| B. YOLOCubeSegmenter | **已完成** | 分割 mask 提取 + `refine_cube_mask` 精修 |
| C. PnPGeometrySolver | **已完成** | 8-DOF 位姿解算 (rvec+tvec+θ₁+θ₂)，仿真通过率 23/24 |
| D. BitboardSynthesizer | 待实现 | 颜色采样 + 匈牙利分配 → 54 色 + 3×uint64 位板 |

---

## Module A: YOLODetector (`core/modules/detector_yolo.py`)

**实现要点:**
- 基于 `Ultralytics YOLOv8` 三类检测模型 (`keydetection.pt`)
- 类别约定: `0=cube`, `1=center`, `2=vertex`
- `center`/`vertex` 以小尺寸 bbox 返回，模块取其中心坐标作为关键点
- 推理分辨率固定 `imgsz=640`（实测 960/1280 不改善召回但显著增加延迟）
- 支持 `device="mps"` / `"cuda:0"` / `"cpu"`

**观测性能 (batch/015, 1080p, conf=0.25):**
- cube bbox: 1/1 每帧, conf ≈ 0.95
- centers: 0–3 / 3 可见面 (mean ≈ 2)
- vertices: 2–6 / ~7 可见角 (mean ≈ 4.5)，指尖遮挡处最易漏检

---

## Module B: YOLOCubeSegmenter (`core/modules/segmenter_hand.py`)

**实现要点:**
- 基于 `Ultralytics YOLOv8-seg` (`seg_best.pt`)
- 输出 `cube_mask` 为低-res 张量 `(1,384,640)`，经 `cv2.INTER_NEAREST` 上采样到原图尺寸
- 同时填充 `cube_bbox` 作为备用

**Mask 精修工具 (`core/utils/mask_refiner.py`):**
- `refine_cube_mask(image_bgr, cube_mask, cube_bbox)`
- 流程: bbox 内维纳降噪 → 局部 BGR 方差膨胀 → 条件合并
- batch/015 测试: YOLO 角点 mask 命中率从 7/18 (38.9%) → 17/18 (94.4%)
- **未启用能力 (有意弃用)**: LAB 保颜色膨胀（手指像素会自毒化最近邻表）

---

## Module C: PnPGeometrySolver (`core/modules/geometry_pnp.py`)

**参数空间:** 8 维 `[rvec₃, tvec₃, θ₁_rad, θ₂_rad]`，axis 固定为 `'z'`

**求解流程:**
1. **粗扫**: 21 个锚点视角 + Halton-Shoemake 均匀采样 `n_candidates=200` 个 `rvec₀`
2. **tvec 精修**: 每候选 rvec 用 NN 配对 + 闭式 Gauss-Newton 修正 `tvec₀`
3. **Top-k LM**: 对 top_k=12 个候选，各跑 `least_squares` (soft_l1, f_scale=20)
4. **θ warm-start**: 默认 `(0°,0°)`，可多组初值避免 θ 平面局部极小

**四项残差:**
| 残差 | 方向 | 权重 | 说明 |
|------|------|------|------|
| center | obs→model chamfer | 0.5 | 6 个面中心，静态不随 θ 旋转 |
| corner | obs→model chamfer | 1.0 | 8 个角点，随 θ 动态旋转 |
| edge | hough→model 8-bucket 方向 chamfer | 1.0 (自适应 1/√n) | 216 条 facelet 边，可见性裁剪 |
| bbox | proj extent vs obs bbox | 0.5 | 防止 center/corner 极少时的退化 |

**关键发现:**
- `w_center` 必须从 2.0 降到 **0.5**。center 残差不携带 θ 信息， overweight 会压垮 corner 信号，导致错误 θ basin。
- Hough 端点噪声各向异性: 沿线方向 σ=8.0 px，垂直方向 σ=1.5 px。
- 自适应 edge weight: `w_edge_eff = w_edge / √n_hough`，使 edge cost 与线段数量解耦。

**仿真测试结果 (24 场景 × 3 seeds = 72 例):**
- 通过率: **23/24 = 95.8%**（目标 ≥90%）
- 唯一失败: `06_close_skew seed=2` — 仅 1 center + 3 corners 可见，严重 under-constrained
- 推断速度: ~30 秒/帧（LM 精化阶段是瓶颈，future: 降采样 + CoreML/ONNX）

**端到端测试 (iPhone 15 Pro 超广角 13mm, 1440×1920):**
- 旋转中魔方 (`IMG_1085.MOV`): 检测干净，投影视觉可信，但存在 ~50px 级系统偏差
- 标称魔方 (`IMG_1089.MOV`): 3 centers + 7 corners，检测质量极佳
- 标准魔方 (`IMG_标准魔方.MOV`): 检测灾难（11 corners 中仅 4 个 true corner，其余为内部 facelet 交点）。**结论：YOLO 在已还原魔方上假阳性极高，不适合作为 solver 输入。**

---

## 相机内参标定尝试

**结论: theta=0 标准魔方视频无法用于标定焦距。**

原因不是检测噪声（新视频 `IMG_1089.MOV` 检测极干净），而是 **焦距–距离退化**：
- 针孔投影 `x = f·X/Z`
- 单一姿态 + theta=0 时，增大 `f` 同时线性增大 `|t|`（推远 cube），投影近似不变
- cost 曲线单调递减（8mm→24mm 从 9.2k→6.5k），无最小值
- **theta ≠ 0 是唯一能打破此退化的自由度**（形态学旋转改变了 3D 点相对深度）

**决策:** 信任 iPhone 15 Pro 超广角标称焦距 **13mm**，继续端到端开发。

---

## 已知问题

1. **theta=0 检测灾难**: 已还原魔方的 3×3 网格使 YOLO 将内部 facelet 交点大量误检为 vertex。旋转态无此问题。当前 pipeline 不处理已还原态（D 模块未来需要处理，但 C 模块先需要正确 pose）。
2. **推断速度**: ~30s/帧，主要来自 200 候选 × LM 精化。未来可通过: (a) 降采样 coarse search 至 60 候选, (b) ONNX/CoreML 导出, (c) 帧间 prior 剪枝。
3. **系统偏差**: 端到端存在 ~50px 级 reprojection 偏差，来源不明。可能: (a) 焦距不完全等于 13mm, (b) principal point 偏离图像中心, (c) 径向畸变（超广角畸变显著）。
4. **Hough 线段不稳定**: 真实场景通常仅 10–15 条，远低于仿真中的 50–100 条。edge 残差权重已自适应，但信息量仍有限。

---

## 下一步计划

| 优先级 | 任务 | 说明 |
|--------|------|------|
| P0 | **Module D: BitboardSynthesizer** | 颜色采样（ gated by refined mask ）→ 54 贴纸色 → 匈牙利分配 → 3×uint64 位板 + θ 输出 |
| P1 | **帧间时序平滑** | EMA / Kalman 对 rvec/tvec/θ 做跨帧平滑，消除单帧抖动 |
| P2 | **速度优化** | coarse search 降至 60 候选; 评估 ONNX/MPSGraph 导出可行性 |
| P3 | **畸变模型** | 加入 `dist_coeffs`（超广角径向畸变不可忽略） |
| P4 | **theta=0 特例处理** | 已还原态检测优化（可能需重新训练 YOLO，或后过滤内部点） |

---

## 测试脚本索引

| 脚本 | 路径 | 用途 |
|------|------|------|
| 端到端诊断 | `test/RealVedio/end_to_end.py` | 视频帧 → YOLO → Seg → Hough → Pose → 4-panel 可视化 |
| 仿真测试 | `test/positionSolve/test_pose_simulation.py` | 24 场景仿真，统计通过率与 theta 误差 |
| 投影验证 | `test/positionSolve/test_forward_projection.py` | 前向投影正确性验证 |
| Mask 精修 | `test/positionSolve/test_mask_refine_tool.py` | refine_cube_mask 4-panel 诊断 |
| 模块 A+B 冒烟 | `test/seg_detect/test_module_ab.py` | detector + segmenter 基础功能验证 |

