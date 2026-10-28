# 帧 36 姿态解算问题分析

**视频**: `Vedio/test_Vedio/单手.MOV`, 3840×2160, 4K 单手解魔方

## 现象

无 Hough 线段时，帧 36 姿态解算收敛到错误位姿：

| 配置 | Hough | centers | 结果 |
|------|-------|---------|------|
| 有 Hough (原脚本) | ✓ | 2 | **axis=z, theta=(-1.1°, -2.3°)** ← 用户认为正确 |
| 无 Hough (管线/所有尝试) | ✗ | 2 | axis=x, theta=(-37.8°, +4.7°) ← 错误 |

**37.6° 的 theta 在物理上不合理** — 魔方层旋转角不可能这么大。

## 根因链条

### 1. 中心点太少

帧 36 只有 **2 个可见中心点** (`R, U`)，YOLO 只检测到这两个面的中心 keypoint。

```
[solve_pose] centers=2 corners=5 hough=0
Visible center colors: {4: 0, 13: 4}  (即 R / White-U)
```

### 2. 2 中心时的粗 PnP 极不可靠

`coarse_pose_from_colored_centers` 对 n=2 的处理：
- 用 bbox 中心作为 cube origin `(0,0,0)` 的投影，伪造第三点
- `cv2.solveP3P(3点)`) → 最多 4 个解
- 帧 36 实际只返回 **2 个**解，仅 1 个通过面朝向检查

```text
P3P 返回 2 个解
  sol[0]: rvec=[-1.96, -2.30, 0.48] ✓
  sol[1]: rvec=[0.47, -0.41, -1.32] ✗ (面朝后)
```

bbox 中心 ≠ 魔方几何中心，这个近似本身就是错的。

### 3. 单一起点，LM 逃不出来

唯一的 P3P 解作为 rvec/tvec 初始值，25 个 theta warm-start (5×5 grid) 全部收敛到同一错误盆地：
```
LM axis=x: 25 warm-starts → cost=443.2 (c=31.4 v=295.1 b=116.7)
LM axis=y: 25 warm-starts
LM axis=z: 25 warm-starts
→ 选中 axis=x θ=(-37.8,+4.7)
```

**cost 拆解**：center=31.4 (低), corner=295.1 (极高), bbox=116.7 (高)

角点和 bbox 残差都很大，说明这个位姿本质上不对，但 LM 在其局部盆地内找不到更好的解。

### 4. 为什么 Hough 能救回来

Hough 线段给 LM 提供了额外的 edge 约束项，在 2 中心时恰好打破了对称性/局部极小的陷阱，把 LM 引向正确解。

但 Hough 线段质量不稳定（遮挡、光照、mask 边界都会干扰），长期不能依赖。

## 已尝试的修复（均无效）

| 尝试 | 效果 |
|------|------|
| 提高 θ warm-start 密度 (3 → 25) | 没用 — 所有 θ 起点都在同一 rvec 盆地内 |
| 多 P3P 解候选 | 没用 — 2 中心时 P3P 只返回 1 个有效解 |
| 随机扰动 rvec 候选 | (被打断) |

## 可能的解决方向

1. **当 n_centers ≤ 2 时，退回到经典 SO(3) 粗搜索** (类似 `solve_pose_v1` 的 `coarse_search`) — 从 200 个 SO(3) 候选出发跑 LM，不依赖不可靠的 P3P 初始化
2. **改进 2 中心 PnP**：不用 bbox 中心，改用角点或其他几何约束
3. **保留 Hough 但用低权重**：w_edge=0.1~0.3，只起对称性破缺作用，不让不可靠的 edge 主导
4. **角点暴力匹配**：用匈牙利匹配所有角点-模型对应，PnP 求解候选位姿
